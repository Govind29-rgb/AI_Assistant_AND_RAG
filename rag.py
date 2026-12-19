import json
import os
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

VECTOR_STORE_FILE = os.getenv("VECTOR_STORE_FILE", "vector_store.json")
EMBED_MODEL = os.getenv("EMBED_MODEL")
KB_FOLDER = os.getenv("KB_FOLDER")
MIN_SIMILARITY = float(os.getenv("MIN_SIMILARITY", "0.3"))

client = OpenAI(base_url=os.getenv("BASE_URL"), api_key=os.getenv("API_KEY"))


def get_embedding(text):
    res = client.embeddings.create(model=EMBED_MODEL, input=text)
    return res.data[0].embedding


def cosine_similarity(a, b):
    a, b = np.array(a), np.array(b)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom else 0.0


def build_vector_store():
    chunks = []
    for name in sorted(os.listdir(KB_FOLDER)):
        if not name.endswith(".txt"):
            continue
        text = open(os.path.join(KB_FOLDER, name), encoding="utf-8").read()
        for i, part in enumerate(text.split("\n\n")):
            part = part.strip()
            if part:
                chunks.append({
                    "source": name,
                    "chunk_id": i,
                    "text": part,
                    "vector": get_embedding(part),
                })

    os.makedirs(os.path.dirname(VECTOR_STORE_FILE) or ".", exist_ok=True)
    with open(VECTOR_STORE_FILE, "w", encoding="utf-8") as f:
        json.dump(chunks, f)
    return chunks


def get_vector_store():
    if os.path.exists(VECTOR_STORE_FILE):
        with open(VECTOR_STORE_FILE, encoding="utf-8") as f:
            return json.load(f)
    return build_vector_store()


CHUNKS = get_vector_store()


def search_top_k_chunks(query, k=5):
    q_vec = get_embedding(query)
    scored = [
        {**c, "similarity": cosine_similarity(q_vec, c["vector"])}
        for c in CHUNKS
    ]
    scored.sort(key=lambda x: x["similarity"], reverse=True)
    return [r for r in scored[:k] if r["similarity"] >= MIN_SIMILARITY]