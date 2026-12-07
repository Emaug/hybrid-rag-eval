"""
filter.py - the answer chain of the RAG system.

    question -> search (semantic + BM25) -> Cross-Encoder rerank + threshold filter -> GPT-5 nano answer

Nothing here knows the facit. Scoring and reports are in eval.py.
"""
import hashlib
import json
import os
import re
import time
from functools import lru_cache

from fastembed.rerank.cross_encoder import TextCrossEncoder
from rank_bm25 import BM25Okapi

from embed import COLLECTION, EMBED_MODEL, client, load_chunks, qdrant


# =====================================================================
# Settings
# =====================================================================

LIMIT = 5  # how many chunks a search returns (top 5)
THRESHOLD = float(os.getenv("ANSWERABILITY_THRESHOLD", "-6"))  # Cross-Encoder filter threshold


# =====================================================================
# Search index: all chunks, a BM25 index and the Cross-Encoder model
# =====================================================================

def tokenize(text):
    """Split text into lower-case words, e.g. 'The ResNet-50' -> ['the', 'resnet', '50']."""
    return re.findall(r"\w+", text.lower())


chunks = [{"id": c["id"], "text": c["text"], **c["metadata"]} for c in load_chunks()]
bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
reranker = TextCrossEncoder("Xenova/ms-marco-MiniLM-L-6-v2")


# =====================================================================
# Search
# Every method takes a question and returns a list of chunks, best first.
# =====================================================================

@lru_cache(maxsize=None)
def embed_query(q):
    """Turn the question into an embedding vector (cached so each question costs one API call)."""
    return client.embeddings.create(model=EMBED_MODEL, input=q).data[0].embedding


def semantic(q, limit=LIMIT):
    """Semantic search in Qdrant: score = cosine similarity."""
    hits = qdrant.query_points(COLLECTION, query=embed_query(q), limit=limit).points
    return [{**h.payload, "score": h.score} for h in hits]


def bm25_search(q, limit=LIMIT):
    """Keyword search: score = BM25."""
    scores = bm25.get_scores(tokenize(q))
    best = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)[:limit]
    return [{**chunks[i], "score": scores[i]} for i in best]


def weighted(q, w_sem, limit=LIMIT):
    """Fixed mix: w_sem * cosine + (1 - w_sem) * BM25 scaled to 0..1 (bm / (bm + 10))."""
    hits = qdrant.query_points(COLLECTION, query=embed_query(q), limit=len(chunks)).points
    cosine = {h.payload["id"]: h.score for h in hits}
    bm = bm25.get_scores(tokenize(q))
    scored = []
    for i, c in enumerate(chunks):
        score = w_sem * cosine[c["id"]] + (1 - w_sem) * bm[i] / (bm[i] + 10)
        scored.append({**c, "score": score})
    return sorted(scored, key=lambda c: c["score"], reverse=True)[:limit]


def fuse(lists, limit=LIMIT, k=60):
    """Reciprocal Rank Fusion: a chunk gets 1 / (k + rank) from every list it is in."""
    scores, by_id = {}, {}
    for results in lists:
        for rank, c in enumerate(results):
            scores[c["id"]] = scores.get(c["id"], 0) + 1 / (k + rank + 1)
            by_id[c["id"]] = c
    best = sorted(scores, key=scores.get, reverse=True)[:limit]
    return [{**by_id[i], "score": scores[i]} for i in best]


def rrf(q, limit=LIMIT):
    """Hybrid search: semantic top 5 and BM25 top 5 merged with RRF."""
    return fuse([semantic(q), bm25_search(q)], limit)


def normalize(results):
    """Min-max scale the scores of one list to 0..1 (best = 1, worst = 0)."""
    scores = [c["score"] for c in results]
    lo, hi = min(scores), max(scores)
    return {c["id"]: (c["score"] - lo) / (hi - lo) if hi > lo else 1.0 for c in results}


def combined(q, limit=15):
    """All candidates from semantic, BM25 and RRF (max 15), ranked by average normalized score."""
    sem, bm = semantic(q), bm25_search(q)
    lists = [sem, bm, fuse([sem, bm])]
    norms = [normalize(results) for results in lists]

    by_id = {}  # every unique chunk (first position kept, last copy of the chunk kept)
    for results in lists:
        for c in results:
            by_id[c["id"]] = c

    # confidence = average of the three normalized scores (0 if the chunk is missing in a list)
    confidence = {}
    for i in by_id:
        confidence[i] = sum(n.get(i, 0) for n in norms) / len(norms)

    best = sorted(confidence, key=confidence.get, reverse=True)[:limit]
    return [{**by_id[i], "confidence": confidence[i]} for i in best]


# =====================================================================
# Cross-Encoder: rerank and threshold filter
# =====================================================================

def rerank(q, limit=LIMIT):
    """The Cross-Encoder reads the question together with each candidate and scores relevance."""
    candidates = combined(q)
    scores = reranker.rerank(q, [c["text"] for c in candidates])
    scored = [{**c, "confidence": s} for c, s in zip(candidates, scores)]
    return sorted(scored, key=lambda c: c["confidence"], reverse=True)[:limit]


def answerability(q, threshold=THRESHOLD):
    """Rerank, then use the best Cross-Encoder score as confidence.
    Returns (passes the filter, confidence, top 5 chunks)."""
    results = rerank(q)
    confidence = results[0]["confidence"]
    return confidence >= threshold, confidence, results


# =====================================================================
# GPT-5 nano: answer or abstain, with a cache
# =====================================================================

LLM_MODEL = "gpt-5-nano"  # uses OPENAI_API_KEY via the client in embed.py
LLM_FIELDS = ("answerable", "answer", "evidence", "document", "page", "chunk_id", "reason")

# NOTE: do not change a single character here, the cache key is built from this text
LLM_SYSTEM = """You are an evidence-grounded question answering system for scientific and technical documents.

Determine whether the question can be answered using ONLY the supplied passages.

Rules:
- Never use outside knowledge or assumptions.
- Read all passages before deciding.
- Answer only when the passages explicitly support the answer.
- Be careful with numbers, units, technical terms and similar examples.
- A related passage does not necessarily answer the question.
- Provide a concise answer and an exact supporting quotation.
- If evidence is insufficient, ambiguous or contradictory, abstain.
- Never invent evidence, page numbers or document names.

Return only valid JSON:

{
  'answerable': true,
  'answer': 'Concise answer',
  'evidence': 'Exact quotation',
  'document': 'Document name',
  'page': 'Page number or null',
  'chunk_id': 'Chunk ID or null',
  'reason': 'Short explanation'
}

If unanswerable, set answerable=false and all answer/evidence/document/page/chunk_id fields to null."""

PROMPT_VERSION = hashlib.sha256(LLM_SYSTEM.encode()).hexdigest()[:12]

llm_cache = {}  # cache key -> successful answer; saved to file so reruns do not call the API again


def load_cache(path):
    llm_cache.clear()
    if os.path.exists(path):
        llm_cache.update(json.load(open(path, encoding="utf-8")))


def save_cache(path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(llm_cache, f, ensure_ascii=False)


def validate_llm(data):
    """Raise ValueError if the model's JSON is not in the expected format."""
    if not isinstance(data, dict) or any(f not in data for f in LLM_FIELDS):
        raise ValueError("missing fields")
    if not isinstance(data["answerable"], bool):
        raise ValueError("'answerable' is not a boolean")
    if data["answerable"] and not (data["answer"] and data["evidence"]):
        raise ValueError("answerable=true without answer/evidence")


def llm_answer(q, results):
    """Ask GPT-5 nano the question with the chunks as passages.
    Returns a dict with "status": "ok", "invalid_json" or "api_error"."""
    passages = "\n\n".join(
        f"[Passage {i + 1}]\nchunk_id: {c['id']}\ndocument: {c.get('document')}\npages: {c.get('pages')}\n"
        f"text:\n{c['text']}" for i, c in enumerate(results))

    # same model + prompt + question + passages -> same key -> answer taken from the cache
    key = hashlib.sha256(json.dumps([LLM_MODEL, LLM_SYSTEM, q, passages]).encode()).hexdigest()
    if key in llm_cache:
        return {**llm_cache[key], "cached": True}

    try:
        r = client.chat.completions.create(
            model=LLM_MODEL,
            response_format={"type": "json_object"},
            messages=[{"role": "system", "content": LLM_SYSTEM},
                      {"role": "user", "content": f"Question: {q}\n\nPassages:\n\n{passages}"}],
        )
    except Exception as e:  # API errors are logged separately, never counted as abstentions
        return {"status": "api_error", "error": f"{type(e).__name__}: {e}", "cached": False}

    details = getattr(r.usage, "completion_tokens_details", None)
    out = {"model": r.model, "raw": r.choices[0].message.content, "cached": False,
           "usage": {"prompt_tokens": r.usage.prompt_tokens, "completion_tokens": r.usage.completion_tokens,
                     "reasoning_tokens": getattr(details, "reasoning_tokens", None)}}
    try:
        data = json.loads(out["raw"])
        validate_llm(data)
    except ValueError as e:  # json.JSONDecodeError is also a ValueError
        return {**out, "status": "invalid_json", "error": str(e)}

    out = {**out, "status": "ok", "data": data}
    llm_cache[key] = out  # only successful answers are cached
    return out


def timed_llm(q, results):
    """llm_answer + how long the API call took (not measured for cache hits)."""
    t0 = time.perf_counter()
    out = llm_answer(q, results)
    if not out["cached"] and out["status"] != "api_error":
        out["latency_s"] = time.perf_counter() - t0  # also kept in the cache entry
    return out
