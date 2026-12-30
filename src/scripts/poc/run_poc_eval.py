"""Run the POC questions through the pipeline and write a run folder.

For each question the script retrieves documents, generates an answer, scores
the retrieval, and logs everything to Braintrust (when tracing is on). Output
goes to ``poc_runs/<run id>/``:

    answers.jsonl     question_id, answer, document_ids (repo evaluation format)
    retrieval.jsonl   ranked documents, expected documents and metrics per question
    run_config.json   models, settings and prompt used
    metrics.json      retrieval metrics overall, by question type and by source

Usage:
    python -m src.scripts.poc.run_poc_eval [OPTIONS]

Args:
    --limit        Run only the first N questions
    --question-id  Run one question (may be repeated)
    --run-name     Text added to the run folder name
    --top-k        Documents given to the model (default POC_TOP_K, 10)
    --search-mode  "dense" or "hybrid" (default POC_SEARCH_MODE, hybrid)
    --rrf-k        Constant in the rank fusion score (default POC_RRF_K, 60)

Answer correctness is scored afterwards with the repo's judge:
    LLM_PROVIDER=anthropic python -m src.scripts.answer_evaluation.metrics_based_eval \\
        --answers-file poc_runs/<run id>/answers.jsonl \\
        --questions-file questions_poc.jsonl \\
        --results-file poc_runs/<run id>/judge_results.json \\
        --updated-questions-file poc_runs/<run id>/questions_updated.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from datetime import datetime

from src.scripts.poc import settings

from src.llm.tracing import flush_traces, log_to_span, traced_span
from src.scripts.poc import db, rag


def load_questions(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def retrieval_metrics(question: dict, retrieved_ids: list[str], answer: str) -> dict:
    """Retrieval scores for one question. Fields are None when they do not apply."""
    expected = question["expected_doc_ids"]
    metrics: dict = {
        "recall": None,
        "hit": None,
        "first_expected_rank": None,
        "reciprocal_rank": None,
        "abstained": None,
    }
    if expected:
        found = [d for d in expected if d in retrieved_ids]
        ranks = [retrieved_ids.index(d) + 1 for d in expected if d in retrieved_ids]
        metrics["recall"] = len(found) / len(expected)
        metrics["hit"] = 1.0 if found else 0.0
        metrics["first_expected_rank"] = min(ranks) if ranks else None
        metrics["reciprocal_rank"] = 1 / min(ranks) if ranks else 0.0
    if question["question_type"] == "info_not_found":
        metrics["abstained"] = 1.0 if rag.ABSTAIN_PHRASE in answer.lower() else 0.0
    return metrics


def score_analysis(
    question: dict,
    scores: list[dict],
    top_k: int,
    keyword_ranking: list[dict] | None = None,
) -> dict:
    """How the question's similarity scores are spread over all stored documents.

    ``scores`` holds every document, best first. Ranks are over all documents.
    ``keyword_ranking`` adds each expected document's keyword (BM25) rank.
    """
    keyword_by_id = {k["dataset_doc_uuid"]: k for k in keyword_ranking or []}
    sims = [s["similarity"] for s in scores]
    top10 = sims[:10]
    gaps = [top10[i] - top10[i + 1] for i in range(len(top10) - 1)]
    biggest = max(range(len(gaps)), key=gaps.__getitem__) if gaps else None
    pct = lambda p: float(sorted(sims)[min(len(sims) - 1, int(p / 100 * len(sims)))])
    by_id = {s["dataset_doc_uuid"]: (i + 1, s) for i, s in enumerate(scores)}
    expected = []
    for doc_id in question["expected_doc_ids"]:
        if doc_id in by_id:
            rank, s = by_id[doc_id]
            expected.append(
                {
                    "doc_id": doc_id,
                    "source": s["source"],
                    "similarity": s["similarity"],
                    "rank": rank,
                    "in_top_k": rank <= top_k,
                    "keyword_rank": keyword_by_id.get(doc_id, {}).get("keyword_rank"),
                    "gap_to_top1": sims[0] - s["similarity"],
                }
            )
    return {
        "documents_scored": len(sims),
        "min": min(sims),
        "p50": pct(50),
        "p90": pct(90),
        "p99": pct(99),
        "max": max(sims),
        "top10_similarities": top10,
        "top10_sources": [s["source"] for s in scores[:10]],
        "gap_1_2": gaps[0] if gaps else None,
        "gaps_top10": gaps,
        # Position of the largest drop between neighbours in the top 10:
        # 1 means the drop is between rank 1 and rank 2.
        "largest_gap_after_rank": biggest + 1 if biggest is not None else None,
        "largest_gap": gaps[biggest] if biggest is not None else None,
        "expected": expected,
    }


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def summarize(rows: list[dict]) -> dict:
    """Average the metrics over a list of per-question rows."""
    with_docs = [r["metrics"] for r in rows if r["metrics"]["recall"] is not None]
    unanswerable = [r["metrics"] for r in rows if r["metrics"]["abstained"] is not None]
    return {
        "questions": len(rows),
        "questions_with_expected_documents": len(with_docs),
        "mean_recall": mean([m["recall"] for m in with_docs]),
        "hit_rate": mean([m["hit"] for m in with_docs]),
        "mean_reciprocal_rank": mean([m["reciprocal_rank"] for m in with_docs]),
        "unanswerable_questions": len(unanswerable),
        "abstain_rate": mean([m["abstained"] for m in unanswerable]),
    }


def build_metrics(rows: list[dict]) -> dict:
    by_type: dict[str, list[dict]] = defaultdict(list)
    by_source: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_type[r["question_type"]].append(r)
        for source in r["expected_sources"]:
            by_source[source].append(r)
    return {
        "overall": summarize(rows),
        "by_question_type": {k: summarize(v) for k, v in sorted(by_type.items())},
        "by_expected_source": {k: summarize(v) for k, v in sorted(by_source.items())},
    }


def fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the POC questions.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--question-id", action="append", default=None)
    parser.add_argument("--run-name", default="")
    parser.add_argument("--top-k", type=int, default=settings.TOP_K)
    parser.add_argument(
        "--search-mode", choices=["dense", "hybrid"], default=settings.SEARCH_MODE
    )
    parser.add_argument("--rrf-k", type=int, default=settings.RRF_K)
    args = parser.parse_args()

    settings.setup_tracing()
    questions = load_questions(settings.QUESTIONS_FILE)
    if args.question_id:
        questions = [q for q in questions if q["question_id"] in set(args.question_id)]
    if args.limit:
        questions = questions[: args.limit]

    run_id = datetime.now().strftime("%Y%m%d-%H%M%S") + (
        f"-{args.run_name}" if args.run_name else ""
    )
    run_dir = os.path.join(settings.RUNS_DIR, run_id)
    os.makedirs(run_dir, exist_ok=True)

    conn = db.connect()
    rag.check_corpus_size(conn)
    client = settings.get_openai_client()
    print(
        f"Run {run_id}: {len(questions)} questions, table {settings.TABLE_NAME}, "
        f"search {args.search_mode}, top_k {args.top_k}"
    )

    rows: list[dict] = []
    all_scores: dict = {"questions": {}}
    keyword_scores: dict = {"questions": {}}
    for q in questions:
        expected_info = db.describe_documents(conn, q["expected_doc_ids"])
        missing = [d for d in q["expected_doc_ids"] if d not in expected_info]

        with traced_span("eval_question", span_type="eval") as span:
            result = rag.answer_question(
                q["question"],
                conn,
                client,
                top_k=args.top_k,
                search_mode=args.search_mode,
                rrf_k=args.rrf_k,
            )
            scores = result["rankings"]["dense"]
            keyword_ranking = result["rankings"]["keyword"]
            analysis = score_analysis(q, scores, args.top_k, keyword_ranking)
            all_scores.setdefault("doc_ids", sorted(s["dataset_doc_uuid"] for s in scores))
            keyword_scores.setdefault("doc_ids", all_scores["doc_ids"])
            by_id = {s["dataset_doc_uuid"]: s["similarity"] for s in scores}
            all_scores["questions"][q["question_id"]] = [
                round(by_id[d], 6) for d in all_scores["doc_ids"]
            ]
            kw_by_id = {k["dataset_doc_uuid"]: k["keyword_score"] for k in keyword_ranking}
            keyword_scores["questions"][q["question_id"]] = [
                round(kw_by_id.get(d, 0.0), 4) for d in all_scores["doc_ids"]
            ]
            retrieved_ids = [d["dataset_doc_uuid"] for d in result["retrieved"]]
            metrics = retrieval_metrics(q, retrieved_ids, result["answer"])
            sources_for_trace = [
                {
                    "rank": d["rank"],
                    "title": d["title"],
                    "file_name": os.path.basename(d["path"]),
                    "source": d["source"],
                    "path": d["path"],
                    "dataset_doc_uuid": d["dataset_doc_uuid"],
                    "similarity": round(d["similarity"], 4),
                    "dense_rank": d["dense_rank"],
                    "keyword_rank": d["keyword_rank"],
                    "fused_score": d["fused_score"],
                    "is_expected_document": d["dataset_doc_uuid"]
                    in q["expected_doc_ids"],
                }
                for d in result["retrieved"]
            ]
            log_to_span(
                span,
                input=q["question"],
                output={
                    "answer": result["answer"],
                    "answer_with_sources": result["answer_with_sources"],
                    "sources_used": [
                        s
                        for s in sources_for_trace
                        if s["rank"] in result["cited_ranks"]
                    ],
                },
                expected=q["gold_answer"],
                scores={
                    k: v
                    for k, v in metrics.items()
                    if k in ("recall", "hit", "reciprocal_rank", "abstained")
                    and v is not None
                },
                metadata={
                    "all_retrieved": sources_for_trace,
                    "question_id": q["question_id"],
                    "question_type": q["question_type"],
                    "expected_doc_ids": q["expected_doc_ids"],
                    "expected_documents": expected_info,
                    "retrieved_document_ids": retrieved_ids,
                    "first_expected_rank": metrics["first_expected_rank"],
                    "score_analysis": {
                        k: analysis[k]
                        for k in (
                            "top10_similarities",
                            "gap_1_2",
                            "largest_gap_after_rank",
                            "largest_gap",
                            "expected",
                        )
                    },
                    "run_id": run_id,
                },
                tags=[q["question_type"], run_id],
            )
            trace_ids = {
                "span_id": getattr(span, "id", None),
                "root_span_id": getattr(span, "root_span_id", None),
            }

        rows.append(
            {
                "question_id": q["question_id"],
                "question_type": q["question_type"],
                "question": q["question"],
                "gold_answer": q["gold_answer"],
                "answer": result["answer"],
                "raw_model_output": result["raw_model_output"],
                "answer_with_sources": result["answer_with_sources"],
                "cited_ranks": result["cited_ranks"],
                "expected_doc_ids": q["expected_doc_ids"],
                "expected_documents": expected_info,
                "expected_missing_from_table": missing,
                "expected_sources": sorted(
                    {d["source"] for d in expected_info.values()}
                ),
                "retrieved": result["retrieved"],
                "score_analysis": analysis,
                "metrics": metrics,
                "trace": trace_ids,
            }
        )
        print(
            f"  {q['question_id']} [{q['question_type']}] recall={fmt(metrics['recall'])} "
            f"hit={fmt(metrics['hit'])} abstained={fmt(metrics['abstained'])}"
            + (
                f"  ({len(missing)} expected documents are not in the table)"
                if missing
                else ""
            )
        )

    with open(os.path.join(run_dir, "answers.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(
                json.dumps(
                    {
                        "question_id": r["question_id"],
                        "answer": r["answer"],
                        "document_ids": [d["dataset_doc_uuid"] for d in r["retrieved"]],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    with open(os.path.join(run_dir, "retrieval.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    # Similarity of every question to every document, for analyze_scores.py.
    all_scores["note"] = (
        "questions[qid][i] is the cosine similarity of the question to doc_ids[i]"
    )
    with open(os.path.join(run_dir, "all_scores.json"), "w", encoding="utf-8") as f:
        json.dump(all_scores, f)
    # BM25 score of every question for every document (0 when no word matches).
    keyword_scores["note"] = (
        "questions[qid][i] is the BM25 score of the question for doc_ids[i]"
    )
    with open(
        os.path.join(run_dir, "all_keyword_scores.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(keyword_scores, f)
    with open(os.path.join(run_dir, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "run_id": run_id,
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "questions_file": settings.QUESTIONS_FILE,
                "num_questions": len(rows),
                "table": settings.TABLE_NAME,
                "embedding_model": settings.EMBEDDING_MODEL,
                "dimensions": settings.EMBEDDING_DIMENSIONS,
                "generation_model": settings.GENERATION_MODEL,
                "top_k": args.top_k,
                "search_mode": args.search_mode,
                "rrf_k": args.rrf_k,
                "candidate_depth": settings.CANDIDATE_DEPTH,
                "search": (
                    "exact cosine similarity merged with BM25 keyword search "
                    "(Reciprocal Rank Fusion)"
                    if args.search_mode == "hybrid"
                    else "exact cosine similarity"
                ),
                "system_prompt": rag.SYSTEM_PROMPT,
                "tracing": bool(
                    os.getenv("BRAINTRUST_API_KEY") and os.getenv("BRAINTRUST_PROJECT")
                ),
                "braintrust_project": os.getenv("BRAINTRUST_PROJECT"),
            },
            f,
            indent=2,
        )
    metrics = build_metrics(rows)
    with open(os.path.join(run_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    flush_traces()
    overall = metrics["overall"]
    print(f"\nRun folder: {run_dir}")
    print(
        f"Overall: mean recall {fmt(overall['mean_recall'])}, hit rate {fmt(overall['hit_rate'])}, "
        f"MRR {fmt(overall['mean_reciprocal_rank'])}, abstain rate {fmt(overall['abstain_rate'])}"
    )


if __name__ == "__main__":
    main()
