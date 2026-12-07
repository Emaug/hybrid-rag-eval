# hybrid-rag-eval

RAG over scientific PDFs that answers only when the documents support the answer, and abstains otherwise.
Every step is measured against a facit with three question types:

- **in_doc**: the answer is in the documents
- **near**: on topic, but not answered by the documents
- **far**: off topic

```
question -> semantic search (Qdrant) + BM25 -> RRF -> GPT-5 nano (answer or abstain)
```

## Run

Needs Docker and an `OPENAI_API_KEY` in `.env`. The documents are not in the repo: put the chunk files
(`*_hybrid_chunks.json`) in `genomgangna_pdf/`.

```bash
docker compose up -d qdrant
docker compose run --rm app python embed.py                       # index the chunks
docker compose run --rm app python eval.py --compare-new-docs     # variants A, B, C
docker compose run --rm app python eval.py --repeat-comparison    # A vs B, 3 runs each
```

| File | What it does |
|---|---|
| `embed.py` | loads the chunks into Qdrant |
| `filter.py` | the answer chain: search, Cross-Encoder, GPT-5 nano |
| `eval.py` | scores the answers against the facit and writes reports |
| `question/` | questions with facit |

## Results

**What was tested.** Green is the final path, dotted orange paths were tested and dropped. Every box matches a panel in the charts below.

![Route map](images/route_map.png)

**Each dot is one question.** Lower score = easier to filter out. Far questions should end up below the line.

![Retrieval phases](images/phases_retrieval.png)
![Filter phases](images/phases_filter.png)
![Final variants](images/phases_variants.png)

**Latency and accuracy.**

![Latency](images/latency.png)
