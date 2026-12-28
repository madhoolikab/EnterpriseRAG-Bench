"""Show what POC runs cost, or estimate what a planned run will cost.

Costs come from the token counts that Braintrust recorded for each run, so
nothing is saved in the run folders. Prices are in ``PRICES`` below (US dollars
per million tokens); check them against the provider's pricing page.

Usage:
    # Actual cost of runs, side by side
    python -m src.scripts.poc.run_cost 20261224-181746-baseline50 20261227-231938-hybrid10

    # Estimate before a run, using an earlier run to learn the size of a document
    python -m src.scripts.poc.run_cost --estimate --questions 50 --top-k 10 \\
        --reference-run 20261227-231938-hybrid10

The answer judge (Anthropic) is not included. Its traces carry no run id, and
it costs about a cent per 50 questions with Haiku 5.5.
"""

from __future__ import annotations

import argparse

import requests

from src.scripts.poc import settings  # loads .env

import os

# Price per million tokens: input, cached input, output. Checked 2026-12-28 against
# OpenAI's model pages (gpt-5.4 $2.50 / $0.25 / $15, text-embedding-3-large $0.13).
PRICES: dict[str, tuple[float, float, float]] = {
    "gpt-5.4": (2.50, 0.25, 15.00),
    "text-embedding-3-large": (0.13, 0.13, 0.0),
}
# Output tokens per answer when estimating, from the 50-question runs (about 170).
ESTIMATED_OUTPUT_TOKENS = 170

API = "https://api.braintrust.dev"


def _headers() -> dict:
    key = os.getenv("BRAINTRUST_API_KEY")
    if not key:
        raise SystemExit("BRAINTRUST_API_KEY is not set. Add it to your .env file.")
    return {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}


def _btql(query: str) -> list[dict]:
    r = requests.post(
        f"{API}/btql", headers=_headers(), json={"query": query, "fmt": "json"}
    )
    r.raise_for_status()
    return r.json()["data"]


def _project_id() -> str:
    name = os.getenv("BRAINTRUST_PROJECT")
    r = requests.get(
        f"{API}/v1/project", headers=_headers(), params={"project_name": name}
    )
    r.raise_for_status()
    objects = r.json()["objects"]
    if not objects:
        raise SystemExit(f"Braintrust project '{name}' not found.")
    return objects[0]["id"]


def usage_for_run(project_id: str, run_id: str) -> dict:
    """Calls and tokens per model for one run, from its Braintrust traces."""
    roots = _btql(
        f"select: root_span_id from: project_logs('{project_id}') spans "
        f"filter: span_attributes.name = 'eval_question' and tags includes '{run_id}' "
        "limit: 1000"
    )
    root_ids = sorted({r["root_span_id"] for r in roots})
    usage: dict = {"questions": len(root_ids), "models": {}}
    for i in range(0, len(root_ids), 40):
        ids = ", ".join(f"'{x}'" for x in root_ids[i : i + 40])
        rows = _btql(
            "select: metadata.model as model, metrics.prompt_tokens as prompt, "
            "metrics.completion_tokens as completion, "
            "metrics.prompt_cached_tokens as cached "
            f"from: project_logs('{project_id}') spans "
            f"filter: root_span_id in ({ids}) and metrics.prompt_tokens is not null "
            "limit: 1000"
        )
        for r in rows:
            m = usage["models"].setdefault(
                r["model"], {"calls": 0, "prompt": 0, "cached": 0, "completion": 0}
            )
            m["calls"] += 1
            m["prompt"] += r["prompt"] or 0
            m["cached"] += r["cached"] or 0
            m["completion"] += r["completion"] or 0
    return usage


def cost_of(model: str, m: dict) -> float | None:
    """Dollars for one model's usage. Cached tokens are part of the prompt tokens."""
    if model not in PRICES:
        return None
    p_in, p_cached, p_out = PRICES[model]
    uncached = m["prompt"] - m["cached"]
    return (uncached * p_in + m["cached"] * p_cached + m["completion"] * p_out) / 1e6


def print_actual(run_ids: list[str]) -> None:
    project_id = _project_id()
    usages = {r: usage_for_run(project_id, r) for r in run_ids}
    width = 30
    print(f"{'':32}" + "".join(f"{r:>{width}}" for r in run_ids))
    models = sorted({m for u in usages.values() for m in u["models"]})
    totals = {r: 0.0 for r in run_ids}
    print(f"{'Questions':32}" + "".join(f"{usages[r]['questions']:>{width}}" for r in run_ids))
    for model in models:
        for label, key in (
            ("calls", "calls"),
            ("input tokens", "prompt"),
            ("  of which cached", "cached"),
            ("output tokens", "completion"),
        ):
            vals = [usages[r]["models"].get(model, {}).get(key, 0) for r in run_ids]
            print(f"{model + ' ' + label:32}" + "".join(f"{v:>{width},}" for v in vals))
        costs = []
        for r in run_ids:
            m = usages[r]["models"].get(model)
            c = cost_of(model, m) if m else 0.0
            costs.append(c)
            totals[r] += c or 0.0
        print(
            f"{model + ' cost':32}"
            + "".join(
                f"{('$%.4f' % c) if c is not None else 'no price':>{width}}" for c in costs
            )
        )
    print(f"{'Total cost':32}" + "".join(f"{'$%.4f' % totals[r]:>{width}}" for r in run_ids))
    print(
        f"{'Cost per question':32}"
        + "".join(
            f"{'$%.4f' % (totals[r] / max(usages[r]['questions'], 1)):>{width}}"
            for r in run_ids
        )
    )


def print_estimate(questions: int, top_k: int, reference_run: str) -> None:
    ref = usage_for_run(_project_id(), reference_run)
    gen = ref["models"].get(settings.GENERATION_MODEL)
    emb = ref["models"].get(settings.EMBEDDING_MODEL)
    if not gen or not ref["questions"]:
        raise SystemExit(f"No generation usage found for run {reference_run}.")
    # Input per document, learned from the reference run's own top k.
    ref_top_k = _reference_top_k(reference_run)
    per_doc = gen["prompt"] / (ref["questions"] * ref_top_k)
    gen_in = questions * top_k * per_doc
    gen_out = questions * ESTIMATED_OUTPUT_TOKENS
    p_in, _, p_out = PRICES[settings.GENERATION_MODEL]
    gen_cost = (gen_in * p_in + gen_out * p_out) / 1e6
    emb_tokens = (emb["prompt"] / ref["questions"]) * questions if emb else 0
    emb_cost = emb_tokens * PRICES[settings.EMBEDDING_MODEL][0] / 1e6
    print(
        f"Estimate for {questions} questions at top k {top_k} "
        f"(document size from run {reference_run}, top k {ref_top_k}):"
    )
    print(f"  {settings.GENERATION_MODEL}: {gen_in:,.0f} input + {gen_out:,.0f} output tokens = ${gen_cost:.2f}")
    print(f"  {settings.EMBEDDING_MODEL}: {emb_tokens:,.0f} tokens = ${emb_cost:.4f}")
    print(f"  Total: ${gen_cost + emb_cost:.2f} (no prompt caching assumed, judge not included)")


def _reference_top_k(run_id: str) -> int:
    import json

    with open(os.path.join(settings.RUNS_DIR, run_id, "run_config.json")) as f:
        return int(json.load(f)["top_k"])


def main() -> None:
    parser = argparse.ArgumentParser(description="POC run costs.")
    parser.add_argument("run_ids", nargs="*", help="Run folder names to compare")
    parser.add_argument("--estimate", action="store_true")
    parser.add_argument("--questions", type=int, default=50)
    parser.add_argument("--top-k", type=int, default=settings.TOP_K)
    parser.add_argument("--reference-run", help="Earlier run used to size documents")
    args = parser.parse_args()
    if args.estimate:
        if not args.reference_run:
            raise SystemExit("--estimate needs --reference-run.")
        print_estimate(args.questions, args.top_k, args.reference_run)
    elif args.run_ids:
        print_actual(args.run_ids)
    else:
        parser.error("give run ids, or use --estimate")


if __name__ == "__main__":
    main()
