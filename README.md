# hybrid-rag-eval

RAG over scientific PDFs that answers when the documents support it and abstains otherwise.

This report was written and tested with help of Claude Code assistance. This report covers 9 scientific PDFs written about ML or other scientific areas. This bias might have affected the end result since selecting threshold could be affected. 

```
question -> semantic (Qdrant) + BM25 -> RRF -> GPT-5 nano (answer or abstain)
```

**Final choice:** semantic + BM25 + RRF → GPT-5 nano, with no rerank or filter step. This method had 94.8 % answerability accuracy, 97/120 correct answers, about 4.8 s per question.  **Limitations:** As mentioned only 9 papers and 450 test questions, GPT-5 nano varies between runs so the gaps between variants A, B and C are within that noise, and the API call is covering most of the latency. Future work might be to test using Kev or Jev, for lower cost since the GPT-5 nano formulates an answer rather than giving the probability of the question.

## Run

Needs Docker, `OPENAI_API_KEY` in `.env`, and chunk files (`*_hybrid_chunks.json`) in `genomgangna_pdf/`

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
