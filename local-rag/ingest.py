from pathlib import Path
import chromadb
import ollama
from common import (
    DOCS_DIR,
    DB_DIR,
    COLLECTION_NAME,
    EMBED_MODEL,
    OLLAMA_HOST,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)
# Connect to Ollama
ollama_client = ollama.Client(host=OLLAMA_HOST)
# Connect to ChromaDB
chroma_client = chromadb.PersistentClient(path=str(DB_DIR))
collection = chroma_client.get_or_create_collection(
    name=COLLECTION_NAME
)
def read_document(file_path):
    """Read supported document formats."""
    extension = file_path.suffix.lower()
    if extension == ".txt" or extension == ".md":
        return file_path.read_text(encoding="utf-8-sig")
    elif extension == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(str(file_path))
        return "\n".join(
            page.extract_text() or ""
            for page in reader.pages
        )
    elif extension == ".docx":
        from docx import Document
        document = Document(str(file_path))
        return "\n".join(
            paragraph.text
            for paragraph in document.paragraphs
        )
    else:
        print(f"Skipping unsupported file: {file_path.name}")
        return ""
def split_text(text):
    """Split text into overlapping chunks."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks
def ingest_documents():
    """Read, embed, and store documents."""
    files = [
        file_path
        for file_path in DOCS_DIR.rglob("*")
        if file_path.is_file()
        and file_path.suffix.lower() in [".txt", ".md", ".pdf", ".docx"]
    ]
    if not files:
        print("No supported documents found.")
        return
    for file_path in files:
        print(f"\nReading: {file_path.name}")
        text = read_document(file_path)
        if not text.strip():
            print("No readable text found. Skipping.")
            continue
        chunks = split_text(text)
        print(f"Created {len(chunks)} chunk(s).")
        for index, chunk in enumerate(chunks):
            embedding_result = ollama_client.embed(
                model=EMBED_MODEL,
                input=chunk
            )
            embedding = embedding_result.embeddings[0]
            collection.upsert(
                ids=[f"{file_path.name}_{index}"],
                documents=[chunk],
                embeddings=[embedding],
                metadatas=[{
                    "source": file_path.name,
                    "chunk": index
                }]
            )
        print(f"Successfully stored: {file_path.name}")
    print("\nDocument ingestion completed!")
if __name__ == "__main__":
    ingest_documents()
