"""Summarize how similarity scores are spread for a POC run.

Reads ``retrieval.jsonl`` and ``all_scores.json`` from a run folder (written by
``run_poc_eval``) and writes ``score_analysis.md`` and ``score_analysis.json``
next to them. It needs no database and no API key.

Usage:
    .venv/bin/python -m src.scripts.poc.analyze_scores --run <run id>

It answers: how wide the scores are for each question, how the top 10 scores
look across questions, where the expected document sits (score and rank), where
the biggest drop in the top 10 is, and what simple cut off rules would keep.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from src.scripts.poc import settings

TOP_N = 10
FIXED_K = [1, 3, 5, 10, 20]
WITHIN_TOP = [0.01, 0.02, 0.05, 0.10]
ABSOLUTE = [0.40, 0.45, 0.50, 0.55, 0.60]


def load_run(run_id: str) -> tuple[list[dict], dict]:
    run_dir = os.path.join(settings.RUNS_DIR, run_id)
    with open(os.path.join(run_dir, "retrieval.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    with open(os.path.join(run_dir, "all_scores.json"), encoding="utf-8") as f:
        all_scores = json.load(f)
    return rows, all_scores


def table(headers: list[str], body: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(lines)


def f3(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.3f}"


def per_question(rows: list[dict]) -> tuple[list[dict], str]:
    out, body = [], []
    for r in rows:
        a = r["score_analysis"]
        best = min(a["expected"], key=lambda e: e["rank"]) if a["expected"] else None
        worst = max(a["expected"], key=lambda e: e["rank"]) if a["expected"] else None
        top10 = a["top10_similarities"]
        gap_rank = a["largest_gap_after_rank"]
        # Is the best expected document above the biggest drop in the top 10?
        above_gap = (best["rank"] <= gap_rank) if best and gap_rank else None
        out.append(
            {
                "question_id": r["question_id"],
                "question_type": r["question_type"],
                "min": a["min"], "p50": a["p50"], "p99": a["p99"], "max": a["max"],
                "top1": top10[0], "top5": top10[4], "top10": top10[9],
                "gap_1_2": a["gap_1_2"],
                "largest_gap_after_rank": gap_rank, "largest_gap": a["largest_gap"],
                "expected": a["expected"],
                "expected_above_largest_gap": above_gap,
            }
        )
        body.append(
            [
                r["question_id"],
                r["question_type"],
                f"{f3(a['min'])} / {f3(a['p50'])} / {f3(a['p99'])} / {f3(a['max'])}",
                f"{f3(top10[0])} to {f3(top10[4])}",
                f"{f3(top10[0])} to {f3(top10[9])}",
                f3(a["gap_1_2"]),
                f"{f3(a['largest_gap'])} after rank {gap_rank}",
                f3(best["similarity"]) if best else "n/a",
                f"{best['rank']}" if best else "n/a",
                f3(best["gap_to_top1"]) if best else "n/a",
                "n/a" if above_gap is None else ("yes" if above_gap else "NO"),
            ]
        )
    headers = [
        "Question", "Type", "All docs: min / median / p99 / max", "Top 5 range", "Top 10 range",
        "Gap rank 1 to 2", "Largest gap in top 10", "Expected score", "Expected rank",
        "Expected below top 1 by", "Expected above that gap",
    ]
    return out, table(headers, body)


def pooled_top10(rows: list[dict]) -> tuple[list[dict], str]:
    sims = np.array([r["score_analysis"]["top10_similarities"] for r in rows])
    out, body = [], []
    for i in range(TOP_N):
        col = sims[:, i]
        stats = {
            "rank": i + 1, "min": float(col.min()), "p25": float(np.percentile(col, 25)),
            "median": float(np.median(col)), "p75": float(np.percentile(col, 75)),
            "max": float(col.max()), "mean": float(col.mean()),
        }
        out.append(stats)
        body.append([str(i + 1)] + [f3(stats[k]) for k in ("min", "p25", "median", "p75", "max", "mean")])
    return out, table(["Rank", "Min", "25th pct", "Median", "75th pct", "Max", "Mean"], body)


def expected_summary(rows: list[dict]) -> tuple[dict, str]:
    exp = [e for r in rows for e in r["score_analysis"]["expected"]]
    if not exp:
        return {}, "No expected documents."
    sims = np.array([e["similarity"] for e in exp])
    ranks = np.array([e["rank"] for e in exp])
    buckets = [("rank 1", 1), ("rank 2 to 5", 5), ("rank 6 to 10", 10), ("rank 11 to 20", 20), ("rank 21 to 100", 100), ("rank over 100", 10**9)]
    prev, body = 0, []
    for name, hi in buckets:
        body.append([name, str(int(((ranks > prev) & (ranks <= hi)).sum()))])
        prev = hi
    summary = {
        "expected_documents": len(exp),
        "similarity_min": float(sims.min()), "similarity_median": float(np.median(sims)),
        "similarity_max": float(sims.max()),
        "rank_median": float(np.median(ranks)), "rank_max": int(ranks.max()),
    }
    text = (
        f"{len(exp)} expected documents. Similarity: min {f3(summary['similarity_min'])}, "
        f"median {f3(summary['similarity_median'])}, max {f3(summary['similarity_max'])}. "
        f"Rank: median {summary['rank_median']:.0f}, worst {summary['rank_max']}.\n\n"
        + table(["Where the expected document ranks", "Documents"], body)
    )
    return summary, text


def cutoff_rules(rows: list[dict], all_scores: dict) -> tuple[list[dict], str]:
    """What simple rules would keep: share of expected documents and documents kept."""
    sims_by_q = {qid: np.sort(np.array(v))[::-1] for qid, v in all_scores["questions"].items()}
    questions = [r for r in rows if r["score_analysis"]["expected"]]
    n_expected = sum(len(r["score_analysis"]["expected"]) for r in questions)

    def evaluate(name: str, keep_count) -> dict:
        kept_expected, kept_docs = 0, []
        for r in questions:
            sims = sims_by_q[r["question_id"]]
            n_keep = keep_count(r, sims)
            kept_docs.append(n_keep)
            kept_expected += sum(e["rank"] <= n_keep for e in r["score_analysis"]["expected"])
        return {
            "rule": name,
            "expected_kept_pct": 100 * kept_expected / n_expected,
            "avg_docs_kept": float(np.mean(kept_docs)),
        }

    results = []
    for k in FIXED_K:
        results.append(evaluate(f"top {k}", lambda r, s, k=k: k))
    results.append(
        evaluate(
            "keep everything above the largest gap in the top 10",
            lambda r, s: r["score_analysis"]["largest_gap_after_rank"],
        )
    )
    for d in WITHIN_TOP:
        results.append(evaluate(f"within {d:.2f} of the top score", lambda r, s, d=d: int((s >= s[0] - d).sum())))
    for t in ABSOLUTE:
        results.append(evaluate(f"similarity at least {t:.2f}", lambda r, s, t=t: int((s >= t).sum())))
    body = [[x["rule"], f"{x['expected_kept_pct']:.0f}%", f"{x['avg_docs_kept']:.1f}"] for x in results]
    text = table(["Rule", "Expected documents kept", "Documents kept per question"], body)
    return results, text


def safe_floor(rows: list[dict], all_scores: dict) -> tuple[dict, str]:
    """The score at or above which every expected document in this run sits."""
    questions = [r for r in rows if r["score_analysis"]["expected"]]
    if not questions:
        return {}, "No expected documents."
    floor = min(e["similarity"] for r in questions for e in r["score_analysis"]["expected"])
    above = []
    for r in questions:
        sims = np.array(all_scores["questions"][r["question_id"]])
        above.append(int((sims >= floor).sum()))
    summary = {"lowest_expected_similarity": float(floor), "avg_documents_at_or_above": float(np.mean(above)),
               "max_documents_at_or_above": int(max(above))}
    text = (
        f"The lowest expected score in this run is {f3(floor)}. Below it, no expected document appeared "
        f"in these {len(questions)} questions. Using it as a cut off would keep on average "
        f"{summary['avg_documents_at_or_above']:.0f} documents per question (at most {summary['max_documents_at_or_above']})."
    )
    return summary, text


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize similarity score spreads for a run.")
    parser.add_argument("--run", required=True, help="Run id in poc_runs/")
    args = parser.parse_args()

    rows, all_scores = load_run(args.run)
    if not rows or "score_analysis" not in rows[0]:
        raise SystemExit("This run has no score analysis. Rerun it with the current run_poc_eval.")

    per_q, per_q_text = per_question(rows)
    pooled, pooled_text = pooled_top10(rows)
    exp_summary, exp_text = expected_summary(rows)
    rules, rules_text = cutoff_rules(rows, all_scores)
    floor, floor_text = safe_floor(rows, all_scores)

    n_docs = rows[0]["score_analysis"]["documents_scored"]
    md = "\n\n".join(
        [
            f"# Score analysis for {args.run}",
            f"{len(rows)} questions, each scored against all {n_docs:,} stored documents (cosine similarity).",
            "## Each question\n" + per_q_text,
            "## Top 10 scores across all questions\nRange of the score at each rank.\n\n" + pooled_text,
            "## Where the expected documents are\n" + exp_text,
            "## What simple cut off rules would keep\n" + rules_text,
            "## Lowest expected score\n" + floor_text,
        ]
    )
    run_dir = os.path.join(settings.RUNS_DIR, args.run)
    with open(os.path.join(run_dir, "score_analysis.md"), "w", encoding="utf-8") as f:
        f.write(md + "\n")
    with open(os.path.join(run_dir, "score_analysis.json"), "w", encoding="utf-8") as f:
        json.dump(
            {"per_question": per_q, "pooled_top10": pooled, "expected": exp_summary,
             "cutoff_rules": rules, "lowest_expected": floor},
            f, indent=2,
        )
    print(md)
    print(f"\nWritten to {run_dir}/score_analysis.md and score_analysis.json")


if __name__ == "__main__":
    main()
