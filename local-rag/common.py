from pathlib import Path
# Project directories
BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "docs"
DB_DIR = BASE_DIR / "chroma_db"
# Ollama models
CHAT_MODEL = "llama3.2:1b"
EMBED_MODEL = "nomic-embed-text"
# Ollama connection
OLLAMA_HOST = "http://localhost:11434"
# ChromaDB collection
COLLECTION_NAME = "local_documents"
# Text processing
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
# Retrieval settings
TOP_K = 2
# Low-memory settings
NUM_CTX = 2048
# Create required directories
DOCS_DIR.mkdir(exist_ok=True)
DB_DIR.mkdir(exist_ok=True)
