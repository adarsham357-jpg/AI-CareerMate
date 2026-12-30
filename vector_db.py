import os
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "chroma_db")

_collection = None


def _get_collection():
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(path=DB_PATH)
        embedding_function = SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
        _collection = client.get_or_create_collection(
            name="career_resumes",
            embedding_function=embedding_function,
        )
    return _collection


def split_text(text, chunk_size=500, overlap=80):
    words = text.split()
    chunks = []

    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])

        if chunk.strip():
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


def store_resume(resume_text):
    collection = _get_collection()
    chunks = split_text(resume_text)

    if collection.count() > 0:
        collection.delete(where={"profile": "current_resume"})

    if not chunks:
        return 0

    ids = [f"resume_chunk_{i}" for i in range(len(chunks))]
    metadatas = [
        {"profile": "current_resume", "chunk": i}
        for i in range(len(chunks))
    ]

    collection.add(
        ids=ids,
        documents=chunks,
        metadatas=metadatas,
    )

    return len(chunks)


def search_resume_context(query, top_k=3):
    collection = _get_collection()
    count = collection.count()

    if count == 0:
        return "No resume has been stored in the vector database."

    results = collection.query(
        query_texts=[query],
        n_results=min(top_k, count),
        where={"profile": "current_resume"},
    )

    documents = results.get("documents", [])
    if not documents or not documents[0]:
        return "No relevant resume information found."

    return "\n\n".join(documents[0])