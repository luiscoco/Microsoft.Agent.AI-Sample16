// Program.cs
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Azure.AI.OpenAI;
using Azure.Identity;
using Microsoft.Agents.AI;
using Microsoft.Extensions.AI;
using Microsoft.Extensions.VectorData;
using Microsoft.SemanticKernel.Connectors.InMemory;
using OpenAI;

namespace CustomChatMessageStoreDemo
{
    internal class Program
    {
        private static async Task Main()
        {
            // Agente usando un ChatMessageStore personalizado
            AIAgent agent = new AzureOpenAIClient(
                    new Uri("https://myaiserviceluiscoco.openai.azure.com"),
                    new AzureCliCredential())
                .GetChatClient("gpt-4o-mini")
                .CreateAIAgent(new ChatClientAgentOptions
                {
                    Name = "Joker",
                    Instructions = "You are good at telling jokes.",
                    ChatMessageStoreFactory = ctx =>
                        new VectorChatMessageStore(
                            new InMemoryVectorStore(),
                            ctx.SerializedState,
                            ctx.JsonSerializerOptions)
                });

            AgentThread thread = agent.GetNewThread();
            Console.WriteLine(await agent.RunAsync("Tell me a short pirate joke.", thread));
            Console.WriteLine(await agent.RunAsync("Now tell it as a haiku.", thread));
        }
    }

    internal sealed class VectorChatMessageStore : ChatMessageStore
    {
        private readonly VectorStore _vectorStore;
        public string? ThreadDbKey { get; private set; }

        public VectorChatMessageStore(
            VectorStore vectorStore,
            JsonElement serializedStoreState,
            JsonSerializerOptions? jsonSerializerOptions = null)
        {
            _vectorStore = vectorStore ?? throw new ArgumentNullException(nameof(vectorStore));
            if (serializedStoreState.ValueKind == JsonValueKind.String)
                ThreadDbKey = serializedStoreState.Deserialize<string>(jsonSerializerOptions);
        }

        public override async Task AddMessagesAsync(
            IEnumerable<ChatMessage> messages,
            CancellationToken cancellationToken)
        {
            ThreadDbKey ??= Guid.NewGuid().ToString("N");

            var collection = _vectorStore.GetCollection<string, ChatHistoryItem>("ChatHistory");
            await collection.EnsureCollectionExistsAsync(cancellationToken);

            var batch = new List<ChatHistoryItem>();
            foreach (var x in messages)
            {
                batch.Add(new ChatHistoryItem
                {
                    Key = ThreadDbKey + x.MessageId,
                    Timestamp = DateTimeOffset.UtcNow,
                    ThreadId = ThreadDbKey,
                    SerializedMessage = JsonSerializer.Serialize(x),
                    MessageText = x.Text
                });
            }

            await collection.UpsertAsync(batch, cancellationToken);
        }

        public override async Task<IEnumerable<ChatMessage>> GetMessagesAsync(
            CancellationToken cancellationToken)
        {
            var collection = _vectorStore.GetCollection<string, ChatHistoryItem>("ChatHistory");
            await collection.EnsureCollectionExistsAsync(cancellationToken);

            // ✅ Sin pasar opciones: materializamos y ordenamos en memoria (ascendente por Timestamp)
            var records = new List<ChatHistoryItem>();
            await foreach (var item in collection.GetAsync(
                x => x.ThreadId == ThreadDbKey,   // filtro
                100,                              // límite (ajústalo a tu modelo)
                null,                             // sin opciones
                cancellationToken))
            {
                records.Add(item);
            }

            var ordered = records
                .OrderBy(r => r.Timestamp ?? DateTimeOffset.MinValue)
                .ToList();

            var messages = new List<ChatMessage>(ordered.Count);
            foreach (var r in ordered)
                messages.Add(JsonSerializer.Deserialize<ChatMessage>(r.SerializedMessage!)!);

            return messages;
        }

        public override JsonElement Serialize(JsonSerializerOptions? jsonSerializerOptions = null) =>
            JsonSerializer.SerializeToElement(ThreadDbKey, jsonSerializerOptions);

        private sealed class ChatHistoryItem
        {
            [VectorStoreKey] public string? Key { get; set; }
            [VectorStoreData] public string? ThreadId { get; set; }
            [VectorStoreData] public DateTimeOffset? Timestamp { get; set; }
            [VectorStoreData] public string? SerializedMessage { get; set; }
            [VectorStoreData] public string? MessageText { get; set; }
        }
    }
}
