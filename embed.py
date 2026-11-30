import os
from pathlib import Path
from uuid import uuid5, NAMESPACE_URL

from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client import QdrantClient, models

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise SystemExit("No OPENAI_API_KEY found. Check your .env file.")

client = OpenAI(api_key=api_key)

qdrant = QdrantClient(
    url=os.getenv("QDRANT_URL", "http://localhost:6333")
)

DOCS_DIR = Path("/docs")
EMBED_MODEL = "text-embedding-3-small"
COLLECTION_NAME = "documents"
CHUNK_SIZE = 500
OVERLAP = 100
BATCH_SIZE = 50


def chunk_text(text, size=CHUNK_SIZE, overlap=OVERLAP):
    chunks = []
    current = []

    for word in text.split():
        if current and len(" ".join(current)) + len(word) + 1 > size:
            chunks.append(" ".join(current))

            tail = []
            for w in reversed(current):
                if len(" ".join(tail)) + len(w) + 1 > overlap:
                    break
                tail.insert(0, w)
            current = tail

        current.append(word)

    if current:
        chunks.append(" ".join(current))

    return chunks


def read_files():
    all_chunks = []

    for file in sorted(DOCS_DIR.glob("*.txt")):
        with open(file, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()

        text_chunks = chunk_text(text)
        print(f"{file.name}: {len(text_chunks)} chunks")

        for i, chunk in enumerate(text_chunks):
            all_chunks.append({"source": file.name, "index": i, "text": chunk})

    return all_chunks


def save_to_qdrant(response, current_batch):
    vector_size = len(response.data[0].embedding)

    if not qdrant.collection_exists(COLLECTION_NAME):
        qdrant.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=vector_size,
                distance=models.Distance.COSINE
            )
        )

    points = []

    for data in response.data:
        chunk = current_batch[data.index]

        point_id = str(uuid5(
            NAMESPACE_URL,
            f"{chunk['source']}-{chunk['index']}"
        ))

        points.append(
            models.PointStruct(
                id=point_id,
                vector=data.embedding,
                payload={
                    "text": chunk["text"],
                    "source": chunk["source"],
                    "chunk": chunk["index"],
                }
            )
        )

    qdrant.upsert(
        collection_name=COLLECTION_NAME,
        points=points,
        wait=True
    )


def create_embeddings():
    batch = read_files()
    if not batch:
        raise SystemExit(f"No .txt files found in {DOCS_DIR}")

    if qdrant.collection_exists(COLLECTION_NAME):
        qdrant.delete_collection(COLLECTION_NAME)

    for batch_start in range(0, len(batch), BATCH_SIZE):
        batch_end = batch_start + BATCH_SIZE
        current_batch = batch[batch_start:batch_end]

        response = client.embeddings.create(
            model=EMBED_MODEL,
            input=[chunk["text"] for chunk in current_batch]
        )
        save_to_qdrant(response, current_batch)
        print(f"Saved {min(batch_end, len(batch))}/{len(batch)}")

    print(f"Done! {len(batch)} chunks stored in Qdrant collection '{COLLECTION_NAME}'.")


if __name__ == "__main__":
    create_embeddings()