from embed import COLLECTION_NAME, EMBED_MODEL, client, qdrant


def search_documents(question, limit=5):
    response = client.embeddings.create(
        model=EMBED_MODEL,
        input=question
    )

    question_vector = response.data[0].embedding

    results = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=question_vector,
        limit=limit,
        with_payload=True
    )

    return [
        {
            "text": result.payload["text"],
            "source": result.payload.get("source", "unknown"),
            "score": result.score,
        }
        for result in results.points
    ]
