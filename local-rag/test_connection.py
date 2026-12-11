import ollama
from common import CHAT_MODEL, EMBED_MODEL, OLLAMA_HOST, NUM_CTX
client = ollama.Client(host=OLLAMA_HOST)
print("Testing Ollama connection...")
print("\n1. Testing embedding model...")
embedding_result = client.embed(
    model=EMBED_MODEL,
    input="This is my first local RAG project."
)
print("Embedding successful!")
print("Embedding dimensions:", len(embedding_result.embeddings[0]))
print("\n2. Testing chat model...")
response = client.chat(
    model=CHAT_MODEL,
    messages=[
        {
            "role": "user",
            "content": "Reply with: My local RAG setup is working!"
        }
    ],
    options={"num_ctx": NUM_CTX}
)
print("Chat model response:")
print(response.message.content)
print("\nAll Ollama tests completed!")
