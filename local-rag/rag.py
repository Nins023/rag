import chromadb
import ollama
from common import (
    DB_DIR,
    COLLECTION_NAME,
    CHAT_MODEL,
    EMBED_MODEL,
    OLLAMA_HOST,
    TOP_K,
    NUM_CTX,
)
# Connect to Ollama
ollama_client = ollama.Client(host=OLLAMA_HOST)
# Connect to ChromaDB
chroma_client = chromadb.PersistentClient(path=str(DB_DIR))
collection = chroma_client.get_or_create_collection(
    name=COLLECTION_NAME
)
def retrieve_documents(question):
    """Find the most relevant document chunks."""
    # Convert question into an embedding
    result = ollama_client.embed(
        model=EMBED_MODEL,
        input=question
    )
    query_embedding = result.embeddings[0]
    # Search ChromaDB
    search_results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(TOP_K, collection.count())
    )
    documents = search_results["documents"][0]
    metadatas = search_results["metadatas"][0]
    return documents, metadatas
def ask_question(question):
    """Retrieve relevant information and generate an answer."""
    print("\nSearching your documents...")
    documents, metadatas = retrieve_documents(question)
    if not documents:
        return "I could not find relevant information in your documents."
    # Prepare context
    context_parts = []
    for document, metadata in zip(documents, metadatas):
        source = metadata.get("source", "Unknown")
        chunk = metadata.get("chunk", 0)
        context_parts.append(
            f"[Source: {source}, Chunk: {chunk}]\n{document}"
        )
    context = "\n\n".join(context_parts)
    # Prepare prompt
    prompt = f"""
You are a document question-answering assistant.
Answer the question using ONLY the information in the context below.
If the answer is not available in the context, say:
"I could not find that information in your documents."
Do not invent facts.
CONTEXT:
{context}
QUESTION:
{question}
ANSWER:
"""
    # Generate answer
    response = ollama_client.chat(
        model=CHAT_MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        options={
            "temperature": 0.2,
            "num_ctx": NUM_CTX
        }
    )
    return response.message.content
if __name__ == "__main__":
    print("Local RAG Assistant")
    print("Type 'exit' to quit.")
    while True:
        question = input("\nAsk a question: ").strip()
        if question.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break
        if not question:
            continue
        answer = ask_question(question)
        print("\nAnswer:")
        print(answer)
