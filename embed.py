import json
import os
from pathlib import Path
from uuid import uuid5, NAMESPACE_URL

from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client import QdrantClient, models

load_dotenv()

client = OpenAI()
qdrant = QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))

DOCS_DIR = Path("/docs")
EMBED_MODEL = "text-embedding-3-small"
COLLECTION = "documents"
BATCH_SIZE = 50


def load_chunks():
    chunks = []
    for file in sorted(DOCS_DIR.glob("*_hybrid_chunks.json")):
        chunks += json.loads(file.read_text(encoding="utf-8"))["chunks"]
    return chunks


def main():
    chunks = load_chunks()
    if not chunks:
        raise SystemExit(f"No *_hybrid_chunks.json found in {DOCS_DIR}")

    if qdrant.collection_exists(COLLECTION):
        qdrant.delete_collection(COLLECTION)
    qdrant.create_collection(
        COLLECTION,
        vectors_config=models.VectorParams(size=1536, distance=models.Distance.COSINE),
    )

    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start:start + BATCH_SIZE]
        response = client.embeddings.create(model=EMBED_MODEL, input=[c["text"] for c in batch])
        points = [
            models.PointStruct(
                id=str(uuid5(NAMESPACE_URL, c["id"])),
                vector=d.embedding,
                payload={"id": c["id"], "text": c["text"], "pages": c["metadata"]["pages"],
                         "document": c["metadata"]["document"]},
            )
            for c, d in zip(batch, response.data)
        ]
        qdrant.upsert(COLLECTION, points=points, wait=True)
        print(f"Saved {start + len(batch)}/{len(chunks)}")


if __name__ == "__main__":
    main()
