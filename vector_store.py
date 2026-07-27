import chromadb
from chromadb.utils import embedding_functions

# Use lightweight local SentenceTransformer embeddings
embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(
    name="codebase_ast",
    embedding_function=embedding_fn
)

def index_code_chunks(chunks: list[dict]):
    """Stores code AST chunks and metadata in ChromaDB."""
    if not chunks:
        return 0

    ids = [item["id"] for item in chunks]
    documents = [item["code"] for item in chunks]
    metadatas = [
        {
            "name": item["name"],
            "type": item["type"],
            "file_path": item["file_path"],
            "start_line": item["start_line"],
            "end_line": item["end_line"]
        }
        for item in chunks
    ]

    collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
    return len(chunks)

def query_relevant_code(query: str, top_k: int = 3) -> list[dict]:
    """Queries ChromaDB for code snippets semantically matching the query."""
    results = collection.query(query_texts=[query], n_results=top_k)
    
    retrieved = []
    if results and results["documents"]:
        for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
            retrieved.append({
                "code": doc,
                "metadata": meta
            })
    return retrieved