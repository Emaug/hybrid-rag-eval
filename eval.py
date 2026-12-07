"""
eval.py - measures how well the RAG system works. Compares the answers against the facit
and writes reports. The answer chain itself (search, filter, GPT-5 nano) is in filter.py.

How to run (inside Docker):
    python eval.py [questions.json]     1. retrieval tests (default file: /question/test.json)
    python eval.py --llm [files...]     2. GPT-5 nano on the five first papers
    python eval.py --compare-new-docs   3. variants A, B and C on the four new documents
    python eval.py --repeat-comparison  4. A vs B, three runs each, with statistics

The file is split into sections in the same order as above.
"""
import json
import math
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

from filter import (EMBED_MODEL, LIMIT, LLM_MODEL, PROMPT_VERSION, THRESHOLD, answerability, bm25_search,
                    combined, llm_answer, load_cache, rerank, rrf, save_cache, semantic, timed_llm, weighted)


# =====================================================================
# Settings
# =====================================================================

ANSWER_F1 = 0.5   # an answer counts as correct if token F1 against the facit is >= this
LLM_WORKERS = 8   # questions sent to GPT-5 nano at the same time

# command-line arguments that are not flags, e.g. a question file
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
QUESTIONS = ARGS[0] if ARGS else "/question/test.json"


# =====================================================================
# Scoring helpers
# =====================================================================

def norm(text):
    """Lower case and single spaces, used to check if a text contains another text."""
    return " ".join(text.lower().split())


def key_page(q, results):
    """(key_ok, page_ok): 1 if the facit key text / facit page is in any of the chunks."""
    key_ok = int(any(norm(q["key"]) in norm(c["text"]) for c in results))
    page_ok = int(any(c["document"] == q["doc"] and q["page"] in c["pages"] for c in results))
    return key_ok, page_ok


def norm_answer(text):
    """Normalize an answer before comparing: lower case, same quotes and dashes, no punctuation
    (but decimals like 3.57 and % are kept) and no a/an/the."""
    t = text.lower().replace("’", "'").replace("‘", "'").replace("–", "-")
    t = re.sub(r"[.,](?!\d)|(?<!\d)[.,]", " ", t)
    t = re.sub(r"[;:!?\"'()\[\]{}*`\-]", " ", t)
    t = re.sub(r"\b(a|an|the)\b", " ", t)
    return " ".join(t.split())


def token_f1(pred, gold):
    """Word overlap between the model answer and the facit answer (0 = nothing, 1 = identical)."""
    p, g = norm_answer(pred).split(), norm_answer(gold).split()
    common = sum(min(p.count(w), g.count(w)) for w in set(p))
    if not p or not g or not common:
        return 0.0
    precision, recall = common / len(p), common / len(g)
    return 2 * precision * recall / (precision + recall)


def ratio(a, b):
    """a / b, but 0.0 instead of a division-by-zero error."""
    return a / b if b else 0.0


def count(records, condition):
    """How many records the condition is true for."""
    return sum(bool(condition(r)) for r in records)


def confusion(records, should_answer, answered):
    """Answerability counts. Positive = the question can be answered from the documents."""
    tp = sum(should_answer(r) and answered(r) for r in records)          # answered, correct to answer
    fn = sum(should_answer(r) and not answered(r) for r in records)      # abstained, should answer
    fp = sum(not should_answer(r) and answered(r) for r in records)      # answered, should abstain
    tn = sum(not should_answer(r) and not answered(r) for r in records)  # abstained, correct
    return tp, fp, tn, fn


# =====================================================================
# 1. Retrieval tests (default mode)
# =====================================================================

def evaluate(name, search, questions):
    """Run one search method on all questions and print key/page hits."""
    print(f"\n=== {name}")
    key_total = page_total = 0
    top_scores = {}  # type (in_doc/near/far) -> score of the top result per question
    for q in questions:
        results = search(q["q"])
        found_pages = [c["pages"] for c in results]
        top = results[0].get("confidence", results[0]["score"])
        top_scores.setdefault(q["type"], []).append(top)

        # near/far: key "x" (or missing) means the answer is not in the documents
        if q.get("key", "x") == "x":
            print(f"{q['id']}  key=x  page=x  top={top:.3f}  ({q['type']}, got {found_pages})")
            continue

        key_ok, page_ok = key_page(q, results)
        key_total += key_ok
        page_total += page_ok
        print(f"{q['id']}  key={key_ok}  page={page_ok}  top={top:.3f}  (facit page {q['page']}, got {found_pages})")

    n = len(questions)  # all questions count, x (near/far) counts as a miss
    print(f"key  {key_total}/{n} = {key_total / n:.2f}")
    print(f"page {page_total}/{n} = {page_total / n:.2f}")
    for t, s in top_scores.items():
        print(f"top score {t:6}  avg {sum(s) / len(s):.3f}  min {min(s):.3f}  max {max(s):.3f}")


def evaluate_filter(questions, threshold=THRESHOLD):
    """Cross-Encoder filter: how many questions of each type are stopped, and key/page before/after."""
    print(f"\n=== answerability filter (cross-encoder, threshold {threshold})")
    total, removed = {}, {}
    before = [0, 0]  # key, page without filter (x questions always miss)
    after = [0, 0]   # key, page with filter (x questions are right when filtered out)
    for q in questions:
        ok, confidence, results = answerability(q["q"], threshold)
        total[q["type"]] = total.get(q["type"], 0) + 1
        removed[q["type"]] = removed.get(q["type"], 0) + (not ok)

        if q.get("key", "x") == "x":
            b, a = (0, 0), (int(not ok), int(not ok))
        else:
            b = key_page(q, results)
            a = b if ok else (0, 0)
        before = [before[0] + b[0], before[1] + b[1]]
        after = [after[0] + a[0], after[1] + a[1]]
        status = "kept" if ok else "FILTERED"
        print(f"{q['id']}  {q['type']:6}  conf={confidence:6.2f}  {status:8}  key={a[0]}  page={a[1]}")

    for t in total:
        print(f"filtered {t:6}  {removed[t]}/{total[t]}")
    n = len(questions)
    print(f"before filter  key {before[0]}/{n} = {before[0] / n:.2f}  page {before[1]}/{n} = {before[1] / n:.2f}")
    print(f"after filter   key {after[0]}/{n} = {after[0] / n:.2f}  page {after[1]}/{n} = {after[1] / n:.2f}")


def run_retrieval_tests():
    questions = json.load(open(QUESTIONS, encoding="utf-8"))
    evaluate("semantic", semantic, questions)
    evaluate("bm25", bm25_search, questions)
    evaluate("rrf (semantic + bm25)", rrf, questions)
    evaluate("combined (all candidates)", combined, questions)
    evaluate("combined (top 5 by confidence)", lambda q: combined(q, LIMIT), questions)
    for w in (0.25, 0.40, 0.50, 0.60, 0.75):
        evaluate(f"weighted semantic {w:.0%} / bm25 {1 - w:.0%}", lambda q, w=w: weighted(q, w), questions)
    evaluate("rerank (cross-encoder on combined)", rerank, questions)
    evaluate_filter(questions)


# =====================================================================
# 2. GPT-5 nano on the five first papers (--llm)
# =====================================================================

LLM_CACHE_FILE = "/results/llm_cache.json"
QUESTION_FILES = [
    "/question/1512.03385v1_questions.json",
    "/question/1602.03837v1_questions.json",
    "/question/1808.00177v5_questions.json",
    "/question/Adapting_Software_Architectures_to_Machine_Learning_Challenges_questions.json",
    "/question/Cascaded_Debiasing_Studying_the_Cumulative_Effect_of_Multiple_Fairness-Enhancing_Interventions_questions.json",
]


def report_llm(name, records):
    print(f"\n==================== {name} ({len(records)} questions, model {LLM_MODEL})")
    in_doc = [r for r in records if r["should_answer"]]

    print("--- Retrieval (in_doc, top 5 after cross-encoder; independent of the LLM)")
    for k in ("doc_hit", "page_hit", "key_hit"):
        print(f"  {k:9} {sum(r['retrieval'][k] for r in in_doc)}/{len(in_doc)}")

    valid = [r for r in records if r["llm_status"] == "ok"]
    errors = [r for r in records if r["llm_status"] != "ok"]
    print(f"--- LLM answerability (positive = answerable; in_doc should answer, near/far should abstain)")
    print(f"  API errors {sum(r['llm_status'] == 'api_error' for r in records)}, "
          f"invalid JSON {sum(r['llm_status'] == 'invalid_json' for r in records)} "
          f"(excluded below, not counted as abstentions)")
    flows = (("LLM alone", lambda r: r["llm_answerable"]),
             ("cross-encoder -> LLM", lambda r: r["ce_ok"] and r["llm_answerable"]))
    for flow, answered in flows:
        tp, fp, tn, fn = confusion(valid, lambda r: r["should_answer"], answered)
        p, rec = ratio(tp, tp + fp), ratio(tp, tp + fn)
        print(f"  {flow:21} TP {tp:3}  FP {fp:3}  TN {tn:3}  FN {fn:3}   precision {p:.2f}  recall {rec:.2f}  "
              f"F1 {ratio(2 * p * rec, p + rec):.2f}  accuracy {ratio(tp + tn, len(valid)):.2f}")
    for t in ("in_doc", "near", "far"):
        rs = [r for r in valid if r["type"] == t]
        print(f"    {t:6} answered {sum(r['llm_answerable'] for r in rs)}/{len(rs)}")

    print("--- Answer quality")
    with_answer = [r for r in in_doc if r.get("answer_facit")]
    if not with_answer:
        print("  No short 'answer' facit in the question data -> Exact Match / token F1 not computed.")
        print("  (The long 'key' field is not used as exact facit.)")
    else:
        approved = [r for r in with_answer if r["llm_status"] == "ok" and r["llm_answerable"]]
        em = [int(norm_answer(r["llm"]["answer"]) == norm_answer(r["answer_facit"])) for r in approved]
        f1 = [token_f1(r["llm"]["answer"], r["answer_facit"]) for r in approved]
        print(f"  questions with 'answer' facit {len(with_answer)}, approved {len(approved)}")
        print(f"  exact match {sum(em)}/{len(approved)}   token F1 mean {ratio(sum(f1), len(f1)):.2f}   "
              f"correct (F1 >= {ANSWER_F1}) among approved {sum(x >= ANSWER_F1 for x in f1)}/{len(approved)}")
    print(f"  correct abstentions (near/far) {sum(not r['should_answer'] and not r['llm_answerable'] for r in valid)}"
          f"/{sum(not r['should_answer'] for r in valid)}")
    answered = [r for r in valid if r["llm_answerable"]]
    print(f"  evidence quote found verbatim in the passages   {sum(r['evidence_in_passages'] for r in answered)}"
          f"/{len(answered)}  (grounding check, not answer accuracy)")
    tp_rs = [r for r in answered if r["should_answer"]]
    print(f"  in_doc evidence contains the 'key' passage      {sum(r['evidence_contains_key'] for r in tp_rs)}"
          f"/{len(tp_rs)}  (grounding check, not answer accuracy)")

    usage = [r["usage"] for r in records if r.get("usage")]
    print(f"--- Usage  models {sorted({r['model'] for r in records if r.get('model')})}  "
          f"API calls {sum(not r['cached'] for r in records if r.get('usage'))} (cached {sum(r['cached'] for r in records)})  "
          f"prompt tokens {sum(u['prompt_tokens'] for u in usage)}  "
          f"completion tokens {sum(u['completion_tokens'] for u in usage)}  "
          f"(reasoning {sum(u['reasoning_tokens'] or 0 for u in usage)})")
    for r in errors:
        print(f"  ERROR {r['id']}: {r['llm_status']}: {r['llm_error']}")


def evaluate_llm_filter(question_file):
    questions = json.load(open(question_file, encoding="utf-8"))
    name = os.path.basename(question_file).replace("_questions.json", "")

    # same top 5 chunks as before: Combined candidates -> Cross-Encoder -> top 5
    retrieved = [answerability(q["q"]) for q in questions]
    with ThreadPoolExecutor(LLM_WORKERS) as pool:
        outputs = list(pool.map(llm_answer, [q["q"] for q in questions], [r[2] for r in retrieved]))

    records = []
    for q, (ce_ok, ce_conf, results), out in zip(questions, retrieved, outputs):
        has_key = q.get("key", "x") != "x"
        data = out.get("data") or {}
        evidence = data.get("evidence") or ""
        records.append({
            "file": name, "id": q["id"], "type": q["type"], "question": q["q"],
            "key": q.get("key"), "page": q.get("page"), "doc": q.get("doc"), "answer_facit": q.get("answer"),
            "should_answer": q["type"] == "in_doc",
            "retrieval": {
                "doc_hit": any(c["document"] == q["doc"] for c in results),
                "page_hit": has_key and any(c["document"] == q["doc"] and q["page"] in c["pages"] for c in results),
                "key_hit": has_key and any(norm(q["key"]) in norm(c["text"]) for c in results),
            },
            "chunks": [{"id": c["id"], "document": c["document"], "pages": c["pages"]} for c in results],
            "ce_ok": ce_ok, "ce_conf": ce_conf,
            "llm_status": out["status"], "llm_error": out.get("error"),
            "llm_answerable": data.get("answerable") if out["status"] == "ok" else None,
            "llm": data, "llm_raw": out.get("raw"), "model": out.get("model"),
            "usage": out.get("usage"), "cached": out["cached"],
            "evidence_in_passages": bool(evidence) and any(norm(evidence) in norm(c["text"]) for c in results),
            "evidence_contains_key": bool(evidence) and has_key and norm(q["key"]) in norm(evidence),
        })

    report_llm(name, records)
    with open(f"/results/llm_{name}.json", "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=1)
    return records


def run_llm():
    os.makedirs("/results", exist_ok=True)
    load_cache(LLM_CACHE_FILE)
    files = ARGS or QUESTION_FILES
    all_records = []
    for path in files:
        all_records += evaluate_llm_filter(path)
        save_cache(LLM_CACHE_FILE)
    if len(files) > 1:
        report_llm("ALL FILES", all_records)
    print("\nresults saved in /results (llm_<file>.json, llm_cache.json)")


# =====================================================================
# 3. Three RAG variants on new documents (--compare-new-docs)
#    A: hybrid (RRF) top 5 -> LLM
#    B: hybrid candidates -> Cross-Encoder rerank top 5 -> LLM
#    C: same as B, but questions under the Cross-Encoder threshold are stopped (no LLM call)
#    The facit (type/key/answer) is only used after retrieval and LLM, for scoring.
# =====================================================================

NEW_DOCS_DIR = "/question/new_docs"
NEW_DOCS = [
    "Dataset_Fault_Tree_Analysis_for_Systematic_Evaluation_of_Machine_Learning_Systems",
    "Engineering_problems_in_machine_learning_systems",
    "IEEE_Software_19__ML_Patterns",
    "attention",
]
NEW_RESULTS = "/results/new_docs"
NEW_CACHE_FILE = f"{NEW_RESULTS}/llm_cache.json"  # separate from the --llm cache
PRICE_IN, PRICE_OUT = 0.05, 0.40  # USD per 1M tokens for gpt-5-nano (list price assumption)
VARIANTS = {"a": "A: Hybrid + LLM", "b": "B: Hybrid + CE + LLM", "c": "C: Hybrid + CE-filter + LLM"}


def check_new_doc_files():
    """Load the four question files and check they are complete. Returns (problems, data)."""
    problems, data = [], {}
    for name in NEW_DOCS:
        path = f"{NEW_DOCS_DIR}/{name}_questions.json"
        if not os.path.exists(path):
            problems.append(f"missing file: {path}")
            continue
        qs = json.load(open(path, encoding="utf-8"))
        counts = {t: sum(q.get("type") == t for q in qs) for t in ("in_doc", "near", "far")}
        if len(qs) != 50 or counts != {"in_doc": 30, "near": 10, "far": 10}:
            problems.append(f"{name}: expected 30 in_doc / 10 near / 10 far, got {counts} ({len(qs)} questions)")
        for q in qs:
            if q.get("type") == "in_doc" and not (q.get("answer") and q.get("key") and q.get("page")):
                problems.append(f"{name} {q.get('id')}: in_doc question without answer/key/page")
            if q.get("type") in ("near", "far") and q.get("answer") is not None:
                problems.append(f"{name} {q.get('id')}: {q['type']} question should have answer null")
        data[name] = qs
    return problems, data


def as_text(value):
    """The model sometimes returns numbers instead of strings, e.g. "answer": 3."""
    return "" if value is None else str(value)


def score_record(q, results, out, ce_conf, stopped=False):
    """Score one question: was it right to answer/abstain, was the answer correct, is it grounded?"""
    in_doc = q["type"] == "in_doc"
    data = {} if stopped else (out.get("data") or {})
    status = "stopped by filter" if stopped else out["status"]
    pred = False if stopped else (data.get("answerable") if status == "ok" else None)
    sent = {c["id"]: c for c in results}  # the chunks the model got
    answer, evidence = as_text(data.get("answer")), as_text(data.get("evidence"))

    if pred is None:
        outcome = "error"
    elif in_doc and pred:
        outcome = "correct answer" if token_f1(answer, q["answer"]) >= ANSWER_F1 else "wrong answer"
    elif in_doc:
        outcome = "wrong abstention"
    else:
        outcome = "wrong answer (should abstain)" if pred else "correct abstention"

    cited = sent.get(data.get("chunk_id"))  # the chunk the model says it used
    cited_pages = re.findall(r"\d+", str(data.get("page")))
    return {
        "id": q["id"], "type": q["type"], "question": q["q"], "doc": q["doc"], "key": q.get("key"),
        "page": q.get("page"), "answer_facit": q.get("answer"),
        "chunks": [{"id": c["id"], "document": c["document"], "pages": c["pages"]} for c in results],
        "ce_conf": ce_conf, "stopped_by_filter": stopped,
        "retrieval": {
            "doc_hit": any(c["document"] == q["doc"] for c in results),
            "page_hit": in_doc and any(c["document"] == q["doc"] and q["page"] in c["pages"] for c in results),
            "key_hit": in_doc and any(norm(q["key"]) in norm(c["text"]) for c in results),
            "facit_chunk_in_top5": in_doc and q.get("answer_source_chunk") in sent,
        },
        "llm_status": status, "llm_error": None if stopped else out.get("error"), "answerable_pred": pred,
        "llm": data, "model": None if stopped else out.get("model"),
        "usage": None if stopped else out.get("usage"), "cached": False if stopped else out["cached"],
        "latency_s": None if stopped else out.get("latency_s"),
        "outcome": outcome,
        "em": int(norm_answer(answer) == norm_answer(q["answer"])) if in_doc and pred else None,
        "f1": token_f1(answer, q["answer"]) if in_doc and pred else None,
        "grounding": None if not pred else {
            "evidence_verbatim_in_sent_chunks": bool(evidence) and any(norm(evidence) in norm(c["text"]) for c in results),
            "cited_chunk_was_sent": cited is not None,
            "document_and_page_match_cited_chunk": cited is not None and data.get("document") == cited["document"]
                and any(int(p) in cited["pages"] for p in cited_pages),
            "answer_words_in_evidence": set(norm_answer(answer).split()) <= set(norm_answer(evidence).split()),
        },
    }


def summarize(recs):
    """All metrics for a list of scored questions."""
    valid = [r for r in recs if r["llm_status"] in ("ok", "stopped by filter")]  # errors excluded
    tp, fp, tn, fn = confusion(valid, lambda r: r["type"] == "in_doc", lambda r: r["answerable_pred"])
    p, rc = ratio(tp, tp + fp), ratio(tp, tp + fn)

    in_doc = [r for r in recs if r["type"] == "in_doc"]
    answered_in = [r for r in in_doc if r["answerable_pred"]]
    answered = [r for r in recs if r["answerable_pred"]]
    sent = [r for r in recs if not r["stopped_by_filter"]]  # questions that reached the LLM
    usage = [r["usage"] for r in sent if r["usage"]]
    prompt = sum(u["prompt_tokens"] for u in usage)
    completion = sum(u["completion_tokens"] for u in usage)
    latencies = [r["latency_s"] for r in sent if r["latency_s"]]
    types = ("in_doc", "near", "far")

    return {
        "questions": len(recs),
        "api_errors": count(recs, lambda r: r["llm_status"] == "api_error"),
        "invalid_json": count(recs, lambda r: r["llm_status"] == "invalid_json"),
        "answerability": {"TP": tp, "FP": fp, "TN": tn, "FN": fn, "precision": p, "recall": rc,
                          "F1": ratio(2 * p * rc, p + rc), "accuracy": ratio(tp + tn, len(valid))},
        "answered_per_type": {t: f"{count(recs, lambda r: r['type'] == t and r['answerable_pred'])}/"
                                 f"{count(recs, lambda r: r['type'] == t)}" for t in types},
        "stopped_by_filter_per_type": {t: count(recs, lambda r: r["type"] == t and r["stopped_by_filter"])
                                       for t in types},
        "retrieval_in_doc": {k: count(in_doc, lambda r: r["retrieval"][k])
                             for k in ("doc_hit", "page_hit", "key_hit", "facit_chunk_in_top5")},
        "answer_quality": {
            "in_doc": len(in_doc),
            "exact_match_all_in_doc": count(in_doc, lambda r: r["em"]),
            "token_f1_mean_all_in_doc": ratio(sum(r["f1"] or 0 for r in in_doc), len(in_doc)),
            "token_f1_mean_answered": ratio(sum(r["f1"] for r in answered_in), len(answered_in)),
            "correct_answers": count(recs, lambda r: r["outcome"] == "correct answer"),
            "wrong_answers": count(recs, lambda r: r["outcome"] == "wrong answer"),
            "correct_abstentions": count(recs, lambda r: r["outcome"] == "correct abstention"),
            "wrong_abstentions": count(recs, lambda r: r["outcome"] == "wrong abstention"),
            "answered_near_far": count(recs, lambda r: r["outcome"] == "wrong answer (should abstain)"),
            "accuracy_among_answered_in_doc": ratio(count(answered_in, lambda r: r["outcome"] == "correct answer"),
                                                    len(answered_in)),
        },
        "grounding_answered": {"answered": len(answered), **{
            k: count(answered, lambda r: r["grounding"][k])
            for k in ("evidence_verbatim_in_sent_chunks", "cited_chunk_was_sent",
                      "document_and_page_match_cited_chunk", "answer_words_in_evidence")}},
        "cost": {"llm_requests": len(sent), "api_calls_fresh": count(sent, lambda r: r["usage"] and not r["cached"]),
                 "cache_hits": count(sent, lambda r: r["cached"]), "prompt_tokens": prompt,
                 "completion_tokens": completion,
                 "reasoning_tokens": sum(u.get("reasoning_tokens") or 0 for u in usage),
                 "estimated_usd": (prompt * PRICE_IN + completion * PRICE_OUT) / 1e6,
                 "avg_latency_s": ratio(sum(latencies), len(latencies))},
    }


def comparison_table(summaries, title):
    """Markdown table with one column per variant."""
    rows = [
        ("Accuracy", lambda s: f"{s['answerability']['accuracy']:.3f}"),
        ("Precision", lambda s: f"{s['answerability']['precision']:.3f}"),
        ("Recall", lambda s: f"{s['answerability']['recall']:.3f}"),
        ("F1", lambda s: f"{s['answerability']['F1']:.3f}"),
        ("TP / FP / TN / FN", lambda s: "{TP} / {FP} / {TN} / {FN}".format(**s["answerability"])),
        ("Answered in_doc / near / far", lambda s: " / ".join(s["answered_per_type"].values())),
        ("Stopped by filter in_doc / near / far",
         lambda s: " / ".join(str(v) for v in s["stopped_by_filter_per_type"].values())),
        ("API errors / invalid JSON", lambda s: f"{s['api_errors']} / {s['invalid_json']}"),
        ("Retrieval: right document", lambda s: str(s["retrieval_in_doc"]["doc_hit"])),
        ("Retrieval: right page", lambda s: str(s["retrieval_in_doc"]["page_hit"])),
        ("Retrieval: key hit", lambda s: str(s["retrieval_in_doc"]["key_hit"])),
        ("Retrieval: facit chunk in top 5", lambda s: str(s["retrieval_in_doc"]["facit_chunk_in_top5"])),
        ("Exact Match (all in_doc)", lambda s: str(s["answer_quality"]["exact_match_all_in_doc"])),
        ("Token F1 mean (all in_doc)", lambda s: f"{s['answer_quality']['token_f1_mean_all_in_doc']:.3f}"),
        ("Token F1 mean (answered in_doc)", lambda s: f"{s['answer_quality']['token_f1_mean_answered']:.3f}"),
        ("Correct / wrong answers", lambda s: f"{s['answer_quality']['correct_answers']} / {s['answer_quality']['wrong_answers']}"),
        ("Correct / wrong abstentions",
         lambda s: f"{s['answer_quality']['correct_abstentions']} / {s['answer_quality']['wrong_abstentions']}"),
        ("Answer accuracy (answered in_doc)", lambda s: f"{s['answer_quality']['accuracy_among_answered_in_doc']:.3f}"),
        ("Grounding: evidence verbatim", lambda s: f"{s['grounding_answered']['evidence_verbatim_in_sent_chunks']}/{s['grounding_answered']['answered']}"),
        ("Grounding: doc+page match cited chunk", lambda s: f"{s['grounding_answered']['document_and_page_match_cited_chunk']}/{s['grounding_answered']['answered']}"),
        ("Grounding: answer words in evidence", lambda s: f"{s['grounding_answered']['answer_words_in_evidence']}/{s['grounding_answered']['answered']}"),
        ("LLM requests (fresh / cache hits)",
         lambda s: f"{s['cost']['llm_requests']} ({s['cost']['api_calls_fresh']} / {s['cost']['cache_hits']})"),
        ("Prompt / completion / reasoning tokens",
         lambda s: f"{s['cost']['prompt_tokens']} / {s['cost']['completion_tokens']} / {s['cost']['reasoning_tokens']}"),
        ("Estimated cost USD", lambda s: f"{s['cost']['estimated_usd']:.4f}"),
        ("Avg latency per LLM call (s)", lambda s: f"{s['cost']['avg_latency_s']:.1f}"),
    ]
    lines = [f"\n### {title}", "", "| Metric | " + " | ".join(VARIANTS.values()) + " |", "|---|---|---|---|"]
    for name, value in rows:
        lines.append(f"| {name} | " + " | ".join(value(summaries[v]) for v in VARIANTS) + " |")
    return lines


def compare_new_docs():
    problems, data = check_new_doc_files()
    if problems:
        print("Test NOT run. Missing or incomplete question files / facit:")
        print("\n".join(f"  - {p}" for p in problems))
        return
    os.makedirs(NEW_RESULTS, exist_ok=True)
    load_cache(NEW_CACHE_FILE)  # this experiment has its own cache

    all_recs = {v: [] for v in VARIANTS}
    per_doc = {}
    for name, qs in data.items():
        print(f"running {name} ({len(qs)} questions)")
        texts = [q["q"] for q in qs]

        # step 1: retrieval (uses only the question text)
        hybrid_top5 = [rrf(t) for t in texts]           # A
        reranked = [answerability(t) for t in texts]    # B and C: (passes filter, CE score, top 5)

        # step 2: GPT-5 nano
        with ThreadPoolExecutor(LLM_WORKERS) as pool:
            out_a = list(pool.map(timed_llm, texts, hybrid_top5))
            out_b = list(pool.map(timed_llm, texts, [r[2] for r in reranked]))
        save_cache(NEW_CACHE_FILE)

        # step 3: scoring against the facit
        recs = {"a": [], "b": [], "c": []}
        for i, q in enumerate(qs):
            ok, conf, top5 = reranked[i]
            recs["a"].append(score_record(q, hybrid_top5[i], out_a[i], None))
            recs["b"].append(score_record(q, top5, out_b[i], conf))
            # C = B's exact top 5 and LLM answer; stopped questions get no LLM call
            recs["c"].append(score_record(q, top5, None if not ok else out_b[i], conf, stopped=not ok))

        assert [r["id"] for r in recs["a"]] == [r["id"] for r in recs["b"]] == [r["id"] for r in recs["c"]]
        assert all(rb["chunks"] == rc["chunks"] for rb, rc in zip(recs["b"], recs["c"]))
        per_doc[name] = {}
        for v in VARIANTS:
            with open(f"{NEW_RESULTS}/variant_{v}_{name}.json", "w", encoding="utf-8") as f:
                json.dump(recs[v], f, ensure_ascii=False, indent=1)
            per_doc[name][v] = summarize(recs[v])
            all_recs[v] += recs[v]

    overall = {v: summarize(all_recs[v]) for v in VARIANTS}
    lines = [f"# Comparison of three RAG variants ({len(all_recs['a'])} questions, {len(data)} documents, "
             f"model {LLM_MODEL}, CE threshold {THRESHOLD}, correct answer = token F1 >= {ANSWER_F1})"]
    lines += comparison_table(overall, "All documents")
    for name in per_doc:
        lines += comparison_table(per_doc[name], name)
    report = "\n".join(lines)
    print(report)
    with open(f"{NEW_RESULTS}/comparison_report.md", "w", encoding="utf-8") as f:
        f.write(report + "\n")
    with open(f"{NEW_RESULTS}/comparison_summary.json", "w", encoding="utf-8") as f:
        json.dump({"variants": VARIANTS, "overall": overall, "per_document": per_doc,
                   "settings": {"model": LLM_MODEL, "ce_threshold": THRESHOLD, "answer_f1": ANSWER_F1,
                                "price_usd_per_1m_in_out": [PRICE_IN, PRICE_OUT]}}, f, ensure_ascii=False, indent=1)
    print(f"\nresults saved in {NEW_RESULTS}")


# =====================================================================
# 4. Repeated A vs B comparison (--repeat-comparison)
#    Retrieval is deterministic and computed once; only the GPT-5 nano calls are repeated.
#    Every run has its own cache file, so runs are independent and can be resumed.
# =====================================================================

REPEAT_DIR = f"{NEW_RESULTS}/repeated"
REPEAT_RUNS = 3
REPEAT_VARIANTS = {"A": "Hybrid (RRF) top 5 + GPT-5 nano", "B": "Hybrid + Cross-Encoder rerank top 5 + GPT-5 nano"}
IEEE = "IEEE_Software_19__ML_Patterns"

# metrics shown per run in the report: name -> how to read it from summarize()
SCALARS = {
    "Accuracy": lambda s: s["answerability"]["accuracy"],
    "Precision": lambda s: s["answerability"]["precision"],
    "Recall": lambda s: s["answerability"]["recall"],
    "F1": lambda s: s["answerability"]["F1"],
    "TP": lambda s: s["answerability"]["TP"], "FP": lambda s: s["answerability"]["FP"],
    "TN": lambda s: s["answerability"]["TN"], "FN": lambda s: s["answerability"]["FN"],
    "Exact Match (in_doc)": lambda s: s["answer_quality"]["exact_match_all_in_doc"],
    "Token F1 (all in_doc)": lambda s: s["answer_quality"]["token_f1_mean_all_in_doc"],
    "Token F1 (answered in_doc)": lambda s: s["answer_quality"]["token_f1_mean_answered"],
    "Correct answers": lambda s: s["answer_quality"]["correct_answers"],
    "Wrong answers": lambda s: s["answer_quality"]["wrong_answers"],
    "Correct abstentions": lambda s: s["answer_quality"]["correct_abstentions"],
    "Wrong abstentions": lambda s: s["answer_quality"]["wrong_abstentions"],
    "Answered near/far": lambda s: s["answer_quality"]["answered_near_far"],
    "Retrieval: right document": lambda s: s["retrieval_in_doc"]["doc_hit"],
    "Retrieval: right page": lambda s: s["retrieval_in_doc"]["page_hit"],
    "Retrieval: key hit": lambda s: s["retrieval_in_doc"]["key_hit"],
    "Retrieval: facit chunk in top 5": lambda s: s["retrieval_in_doc"]["facit_chunk_in_top5"],
    "Grounding: evidence verbatim": lambda s: s["grounding_answered"]["evidence_verbatim_in_sent_chunks"],
    "API errors": lambda s: s["api_errors"], "Invalid JSON": lambda s: s["invalid_json"],
    "API calls (fresh)": lambda s: s["cost"]["api_calls_fresh"], "Cache hits": lambda s: s["cost"]["cache_hits"],
    "Prompt tokens": lambda s: s["cost"]["prompt_tokens"],
    "Completion tokens": lambda s: s["cost"]["completion_tokens"],
    "Reasoning tokens": lambda s: s["cost"]["reasoning_tokens"],
    "Estimated cost USD": lambda s: s["cost"]["estimated_usd"],
    "Avg latency (s)": lambda s: s["cost"]["avg_latency_s"],
}


def mcnemar_exact(b, c):
    """Two-sided exact McNemar test. b = A right/B wrong, c = A wrong/B right. Returns the p-value."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def mean_std(xs):
    """Mean and sample standard deviation (0.0 if only one value)."""
    mean = sum(xs) / len(xs)
    if len(xs) < 2:
        return mean, 0.0
    variance = sum((x - mean) ** 2 for x in xs) / (len(xs) - 1)
    return mean, variance ** 0.5


def is_correct(r):
    """End-to-end: right answer for in_doc, abstention for near/far."""
    return r["outcome"] in ("correct answer", "correct abstention")


def answerability_correct(r):
    """Answered when it should, abstained when it should (answer quality ignored)."""
    return r["answerable_pred"] == (r["type"] == "in_doc")


def fmt(x):
    if isinstance(x, float):
        return f"{x:.3f}" if abs(x) < 10 else f"{x:.1f}"
    return str(x)


def run_repeat(run_id, data, tops, confs):
    """One run (e.g. "A2"): ask GPT-5 nano every question once with the given top 5 chunks."""
    folder = f"{REPEAT_DIR}/{run_id}"
    os.makedirs(folder, exist_ok=True)
    cache_file = f"{folder}/llm_cache.json"
    load_cache(cache_file)  # never share answers between runs
    recs = []
    for doc, qs in data.items():
        print(f"  {run_id}: {doc}")
        with ThreadPoolExecutor(LLM_WORKERS) as pool:
            outs = list(pool.map(timed_llm, [q["q"] for q in qs], tops[doc]))
        save_cache(cache_file)  # saved per document, so a stopped run can resume
        for q, top, conf, out in zip(qs, tops[doc], confs[doc], outs):
            recs.append({**score_record(q, top, out, conf), "document_set": doc, "run": run_id})
    with open(f"{folder}/results.json", "w", encoding="utf-8") as f:
        json.dump(recs, f, ensure_ascii=False, indent=1)
    return recs


def paired(a_recs, b_recs, judge):
    """Compare one A run and one B run question by question; errors on either side are excluded."""
    a = {(r["document_set"], r["id"]): r for r in a_recs}
    b = {(r["document_set"], r["id"]): r for r in b_recs}
    improved = worse = same = excluded = 0
    for k in a:
        if a[k]["llm_status"] != "ok" or b[k]["llm_status"] != "ok":
            excluded += 1
            continue
        ja, jb = judge(a[k]), judge(b[k])
        improved += (not ja) and jb
        worse += ja and not jb
        same += ja == jb
    return {"B_improves": improved, "B_worse": worse, "same": same, "excluded_errors": excluded,
            "mcnemar_p": mcnemar_exact(worse, improved)}


def chunk_line(c, facit_chunk):
    mark = " **<- facit chunk**" if c["id"] == facit_chunk else ""
    return f"`{c['id']}` ({c['document']}, p{c['pages']}){mark}"


def facit_rank(r, facit_chunk):
    """Position (1-5) of the facit chunk in the top 5, or None."""
    for i, c in enumerate(r["chunks"]):
        if c["id"] == facit_chunk:
            return i + 1
    return None


def question_detail(key, runs, data_by_key):
    """Markdown lines with all six answers and both top-5 lists for one question."""
    q = data_by_key[key]
    fc = q.get("answer_source_chunk")
    ra, rb = facit_rank(runs["A"][0][key], fc), facit_rank(runs["B"][0][key], fc)
    if fc is None:
        moved = "no facit chunk (near/far question)"
    elif ra and not rb:
        moved = f"reranking REMOVED the facit chunk (A rank {ra}, not in B top 5)"
    elif rb and not ra:
        moved = f"reranking ADDED the facit chunk (B rank {rb}, not in A top 5)"
    elif ra and rb:
        direction = " (moved down)" if rb > ra else " (moved up)" if rb < ra else ""
        moved = f"facit chunk in both: A rank {ra}, B rank {rb}" + direction
    else:
        moved = "facit chunk in neither top 5"

    lines = [f"\n#### {key[1]} ({q['type']}) {q['q']}",
             f"- Facit: `{q.get('answer')}` (page {q.get('page')}, chunk `{fc}`)",
             f"- Correct runs: A {sum(is_correct(r[key]) for r in runs['A'])}/3, "
             f"B {sum(is_correct(r[key]) for r in runs['B'])}/3",
             f"- Retrieval: {moved}"]
    for v in ("A", "B"):
        for i, run in enumerate(runs[v]):
            r = run[key]
            d = r["llm"]
            lines.append(f"- {v}{i + 1}: [{r['outcome']}] answer `{d.get('answer')}` | evidence: "
                         f"\"{(d.get('evidence') or '')[:160]}\" | cited {d.get('document')} p{d.get('page')}")
        lines.append(f"- {v} top 5: " + "; ".join(chunk_line(c, fc) for c in runs[v][0][key]["chunks"]))
    return lines


def repeat_comparison():
    problems, data = check_new_doc_files()
    if problems:
        print("Test NOT run. Missing or incomplete question files / facit:")
        print("\n".join(f"  - {p}" for p in problems))
        return
    os.makedirs(REPEAT_DIR, exist_ok=True)

    # --- retrieval once (question text only); identical chunks are used in every run
    tops = {"A": {}, "B": {}}
    confs = {"A": {}, "B": {}}
    for doc, qs in data.items():
        print(f"retrieval {doc}")
        tops["A"][doc] = [rrf(q["q"]) for q in qs]
        reranked = [answerability(q["q"]) for q in qs]  # only the reranked top 5 is used, never the filter
        tops["B"][doc] = [r[2] for r in reranked]
        confs["A"][doc] = [None] * len(qs)
        confs["B"][doc] = [r[1] for r in reranked]

    # --- three GPT runs per variant
    runs, summaries = {"A": [], "B": []}, {"A": [], "B": []}
    for v in ("A", "B"):
        for i in range(1, REPEAT_RUNS + 1):
            recs = run_repeat(f"{v}{i}", data, tops[v], confs[v])
            runs[v].append({(r["document_set"], r["id"]): r for r in recs})  # (document, question id) -> record
            summaries[v].append(summarize(recs))

    keys = set(runs["A"][0])
    assert len(keys) == 200 and all(set(r) == keys for v in runs for r in runs[v]), "runs differ in questions"
    data_by_key = {(doc, q["id"]): q for doc, qs in data.items() for q in qs}

    L = [f"# Repeated comparison: A ({REPEAT_VARIANTS['A']}) vs B ({REPEAT_VARIANTS['B']})", "",
         f"- Model `{LLM_MODEL}`, prompt version `{PROMPT_VERSION}`, top {LIMIT}, RRF k=60, "
         f"reranker `Xenova/ms-marco-MiniLM-L-6-v2`, embeddings `{EMBED_MODEL}`, no Cross-Encoder filter",
         f"- {len(keys)} questions ({len(data)} documents, {NEW_DOCS_DIR}), {REPEAT_RUNS} runs per variant, "
         f"separate cache per run, correct answer = token F1 >= {ANSWER_F1}",
         f"- Retrieval computed once and reused in all runs (deterministic); only GPT-5 nano calls repeat",
         f"- Cost estimate uses {PRICE_IN}/{PRICE_OUT} USD per 1M input/output tokens (assumption)"]

    # --- section 1-2: every run, mean and std
    L += ["", "## 1-2. All six runs, mean and standard deviation", "",
          "| Metric | A1 | A2 | A3 | B1 | B2 | B3 | A mean | A std | B mean | B std | B - A |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    stats = {}
    for name, get in SCALARS.items():
        va = [get(s) for s in summaries["A"]]
        vb = [get(s) for s in summaries["B"]]
        ma, sa = mean_std(va)
        mb, sb = mean_std(vb)
        stats[name] = {"A": va, "B": vb, "A_mean": ma, "A_std": sa, "B_mean": mb, "B_std": sb, "B_minus_A": mb - ma}
        L.append(f"| {name} | " + " | ".join(fmt(x) for x in va + vb) +
                 f" | {ma:.3f} | {sa:.3f} | {mb:.3f} | {sb:.3f} | {mb - ma:+.3f} |")

    # --- section 3: paired per question (A1 vs B1, A2 vs B2, A3 vs B3)
    L += ["", "## 3. Paired comparison per question (A_i vs B_i)", "",
          "| Pair | Measure | B improves | B worse | Same | Excluded (errors) | McNemar p |", "|---|---|---:|---:|---:|---:|---:|"]
    pairs = []
    for i in range(REPEAT_RUNS):
        a_recs, b_recs = list(runs["A"][i].values()), list(runs["B"][i].values())
        for measure, judge in (("answerability", answerability_correct), ("end-to-end correct", is_correct)):
            p = paired(a_recs, b_recs, judge)
            pairs.append({"pair": f"A{i + 1}/B{i + 1}", "measure": measure, **p})
            L.append(f"| A{i + 1}/B{i + 1} | {measure} | {p['B_improves']} | {p['B_worse']} | {p['same']} | "
                     f"{p['excluded_errors']} | {p['mcnemar_p']:.3f} |")

    # consistency over the three pairs (end-to-end) and majority vote
    cons = {"B better in all 3 pairs": 0, "A better in all 3 pairs": 0, "differs in some pairs only": 0,
            "same in all 3 pairs": 0}
    maj_b = maj_w = 0
    per_question = {}  # key -> (correct A runs, correct B runs)
    for k in keys:
        diffs = [is_correct(runs["B"][i][k]) - is_correct(runs["A"][i][k]) for i in range(REPEAT_RUNS)]
        if all(d == 1 for d in diffs):
            cons["B better in all 3 pairs"] += 1
        elif all(d == -1 for d in diffs):
            cons["A better in all 3 pairs"] += 1
        elif all(d == 0 for d in diffs):
            cons["same in all 3 pairs"] += 1
        else:
            cons["differs in some pairs only"] += 1
        ka = sum(is_correct(runs["A"][i][k]) for i in range(REPEAT_RUNS))
        kb = sum(is_correct(runs["B"][i][k]) for i in range(REPEAT_RUNS))
        per_question[k] = (ka, kb)
        maj_b += ka < 2 <= kb  # B correct in the majority of runs, A not
        maj_w += kb < 2 <= ka  # A correct in the majority of runs, B not
    L += ["", "Consistency over the three pairs (end-to-end correct):", ""]
    L += [f"- {n}: {c}" for n, c in cons.items()]
    L.append(f"- Majority vote (correct in >= 2 of 3 runs): B improves {maj_b}, B worse {maj_w}, "
             f"McNemar p = {mcnemar_exact(maj_w, maj_b):.3f}")

    # --- section 4: per document (mean over 3 runs)
    L += ["", "## 4. Per document (mean over 3 runs)", "",
          "| Document | A accuracy | B accuracy | A correct answers | B correct answers | A F1 tokens | B F1 tokens | "
          "A key hit | B key hit |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    per_doc = {}
    for doc in data:
        doc_summaries = {v: [summarize([r for r in run.values() if r["document_set"] == doc]) for run in runs[v]]
                         for v in runs}

        def mean_of(v, metric):
            return mean_std([SCALARS[metric](s) for s in doc_summaries[v]])[0]

        per_doc[doc] = {v: {name: mean_std([get(s) for s in doc_summaries[v]])[0] for name, get in SCALARS.items()}
                        for v in doc_summaries}
        L.append(f"| {doc[:40]} | {mean_of('A', 'Accuracy'):.3f} | {mean_of('B', 'Accuracy'):.3f} | "
                 f"{mean_of('A', 'Correct answers'):.1f} | {mean_of('B', 'Correct answers'):.1f} | "
                 f"{mean_of('A', 'Token F1 (all in_doc)'):.3f} | {mean_of('B', 'Token F1 (all in_doc)'):.3f} | "
                 f"{mean_of('A', 'Retrieval: key hit'):.0f} | {mean_of('B', 'Retrieval: key hit'):.0f} |")

    # --- section 5: IEEE in detail, then other questions where A and B differ
    def category(k):
        ka, kb = per_question[k]
        a_ok, b_ok = ka >= 2, kb >= 2
        if a_ok and b_ok:
            return "both correct"
        if not a_ok and not b_ok:
            return "both wrong"
        return "A correct, B wrong" if a_ok else "B correct, A wrong"

    def differing(ks):
        return [k for k in ks if per_question[k][0] != per_question[k][1]]

    ieee = sorted(k for k in keys if k[0] == IEEE)
    L += ["", "## 5. IEEE analysis (all 50 questions, majority over 3 runs)", ""]
    for cat in ("A correct, B wrong", "B correct, A wrong", "both wrong", "both correct"):
        ids = [k[1] for k in ieee if category(k) == cat]
        L.append(f"- {cat}: {len(ids)} {ids}")
    L += ["", "### IEEE questions where A and B differ in at least one run"]
    for k in differing(ieee):
        L += question_detail(k, runs, data_by_key)
    others = differing(sorted(k for k in keys if k[0] != IEEE))
    L += ["", f"### Other documents: questions where A and B differ ({len(others)})"]
    for k in others:
        L += question_detail(k, runs, data_by_key)

    # --- section 9: errors (6-8 are in the run table above)
    L += ["", "## 9. API errors and invalid JSON", ""]
    errs = []
    for v in runs:
        for i, run in enumerate(runs[v]):
            for k, r in run.items():
                if r["llm_status"] != "ok":
                    errs.append((v, i + 1, k, r["llm_status"], r["llm_error"]))
    L += [f"- {v}{i} {k[1]}: {s} ({e})" for v, i, k, s, e in errs] or ["- none"]
    L += ["", "## 10. Conclusion", "", "_See the written conclusion below (added after reviewing the numbers)._"]

    # --- save
    report = "\n".join(L)
    with open(f"{REPEAT_DIR}/comparison_report.md", "w", encoding="utf-8") as f:
        f.write(report + "\n")
    with open(f"{REPEAT_DIR}/comparison_summary.json", "w", encoding="utf-8") as f:
        json.dump({"settings": {"model": LLM_MODEL, "prompt_version": PROMPT_VERSION, "top_k": LIMIT,
                                "reranker": "Xenova/ms-marco-MiniLM-L-6-v2", "embedding": EMBED_MODEL,
                                "runs": REPEAT_RUNS, "answer_f1": ANSWER_F1, "cross_encoder_filter": False,
                                "questions": len(keys), "price_usd_per_1m_in_out": [PRICE_IN, PRICE_OUT]},
                   "stats": stats, "paired": pairs, "consistency": cons,
                   "majority_vote": {"B_improves": maj_b, "B_worse": maj_w, "mcnemar_p": mcnemar_exact(maj_w, maj_b)},
                   "per_document_mean": per_doc,
                   "per_question_correct_runs": {f"{d}/{i}": {"A": a, "B": b} for (d, i), (a, b) in per_question.items()},
                   "errors": [{"run": f"{v}{i}", "id": k[1], "status": s, "error": e} for v, i, k, s, e in errs]},
                  f, ensure_ascii=False, indent=1)
    print(report)


# =====================================================================
# Start: pick the mode from the command-line flag
# =====================================================================

def main():
    if "--repeat-comparison" in sys.argv:
        repeat_comparison()
    elif "--compare-new-docs" in sys.argv:
        compare_new_docs()
    elif "--llm" in sys.argv:
        run_llm()
    else:
        run_retrieval_tests()


if __name__ == "__main__":
    main()
