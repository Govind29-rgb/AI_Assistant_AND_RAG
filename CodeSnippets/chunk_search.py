import json
import os
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

VECTOR_STORE_FILE = os.getenv("VECTOR_STORE_FILE", os.path.join("CodeSnippets", "vector_store.json"))
EMBED_MODEL = os.getenv("EMBED_MODEL")
KB_FOLDER = os.getenv("KB_FOLDER")
MIN_SIMILARITY = float(os.getenv("MIN_SIMILARITY", "0.3"))

# Initialize OpenAI client pointed to Ollama / OpenAI
client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY"),
)


def get_embedding(text):
    response = client.embeddings.create(
        model=EMBED_MODEL,
        input=text,
    )
    return response.data[0].embedding


def cosine_similarity(vec1, vec2):
    a = np.array(vec1)
    b = np.array(vec2)
    dot = np.dot(a, b)
    norm_a = np.sqrt(np.sum(a ** 2))
    norm_b = np.sqrt(np.sum(b ** 2))
    return float(dot / (norm_a * norm_b))


# Load the documents in an array from the KB folder
def load_documents_from_folder(folder=KB_FOLDER):
    if not folder or not os.path.isdir(folder):
        raise FileNotFoundError(f"KB_FOLDER not found or not set: {folder!r}")

    documents = []
    for filename in sorted(os.listdir(folder)):
        if filename.endswith(".txt"):
            filepath = os.path.join(folder, filename)
            with open(filepath, "r", encoding="utf-8") as file:
                documents.append({
                    "source": filename,
                    "text": file.read(),
                })
    return documents


def chunk_document(document):
    chunks = []
    chunk_id = 0
    for part in document["text"].split("\n\n"):
        part = part.strip()
        if part:
            chunks.append({
                "source": document["source"],
                "chunk_id": chunk_id,
                "text": part,
            })
            chunk_id += 1
    return chunks


def build_chunks_from_documents(documents):
    all_chunks = []
    for doc in documents:
        all_chunks.extend(chunk_document(doc))
    return all_chunks


# Add embedding to each chunk
def add_embedding_to_chunks(chunks):
    for chunk in chunks:
        vector = get_embedding(chunk["text"])
        chunk["vector"] = vector
    return chunks


def save_vector_store(chunks, path=VECTOR_STORE_FILE):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=4)


def load_vector_store(path=VECTOR_STORE_FILE):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_or_build_vector_store():
    if os.path.exists(VECTOR_STORE_FILE):
        chunks = load_vector_store(VECTOR_STORE_FILE)
        print(f"Loaded {len(chunks)} chunks from the vector store {VECTOR_STORE_FILE}")
        return chunks

    documents = load_documents_from_folder(KB_FOLDER)
    chunks = build_chunks_from_documents(documents)
    chunks = add_embedding_to_chunks(chunks)
    save_vector_store(chunks, VECTOR_STORE_FILE)
    print(f"Built and saved {len(chunks)} chunks to {VECTOR_STORE_FILE}")
    return chunks


# Search for top k chunks from the chunk vector store based on the query
def search_top_k_chunks(query, chunks, k=3, min_similarity=MIN_SIMILARITY):
    query_vector = get_embedding(query)

    results = []
    for chunk in chunks:
        similarity = cosine_similarity(query_vector, chunk["vector"])
        results.append({
            "similarity": similarity,
            "source": chunk["source"],
            "chunk_id": chunk["chunk_id"],
            "text": chunk["text"],
            "size": len(chunk["text"]),
        })

    results.sort(key=lambda x: x["similarity"], reverse=True)

    top_results = []
    for r in results[:k]:
        if r["similarity"] >= min_similarity:
            top_results.append(r)

    return top_results


def test_search(chunks):
    query = "What are the benifits of materinity leave?"
    top_k_results = search_top_k_chunks(query, chunks, k=3)

    if not top_k_results:
        print("No relevant chunks found.")
        return

    for result in top_k_results:
        print(
            f"Source: {result['source']}, Chunk ID: {result['chunk_id']}, "
            f"Similarity: {result['similarity']:.4f}, Size: {result['size']}"
        )
        print(f"Text: {result['text']}")
        print("-" * 50)


if __name__ == "__main__":
    chunks = get_or_build_vector_store()
    test_search(chunks)