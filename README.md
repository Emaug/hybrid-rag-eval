# hybrid-rag-eval

RAG over scientific PDFs that answers when the documents support it and abstains otherwise.

Nine papers (deep learning, physics, robotics, ML fairness, ML software engineering) were converted with Docling (Heron layout, TableFormer tables, CodeFormulaV2 formulas) and split with its HybridChunker (max 512 tokens). Each chunk was cleaned (LaTeX normalised, extra spaces and empty chunks removed) and contextualized with its section heading before embedding.

```
question -> semantic (Qdrant) + BM25 -> RRF -> GPT-5 nano (answer or abstain)
```

**Final choice:** semantic + BM25 + RRF → GPT-5 nano, with no rerank or filter step (94.8 % answerability accuracy, 97/120 correct answers, about 4.8 s per question). **Limitations:** only 9 papers and 450 test questions, GPT-5 nano varies between runs so the gaps between variants A, B and C are within that noise, and the GPT call makes up most of the latency.

## Run

Needs Docker, `OPENAI_API_KEY` in `.env`, and chunk files (`*_hybrid_chunks.json`) in `genomgangna_pdf/` (not included).

```bash
docker compose up -d qdrant
docker compose run --rm app python embed.py
docker compose run --rm app python eval.py --compare-new-docs
```

`filter.py` is the answer chain, `eval.py` scores it against the questions in `question/`.

## Results

What was tested (green = kept, dotted orange = dropped):

![Route map](images/route_map.png)

One dot per question. Blue = in_doc, orange = near, purple = far, × = abstains.

![Retrieval phases](images/phases_retrieval.png)
![Filter phases](images/phases_filter.png)
![Final variants](images/phases_variants.png)

Latency:

![Latency](images/latency.png)
