"""Build a small proof-of-concept (POC) dataset from the full corpus.

Picks a stratified set of questions, copies the documents that answer them,
adds random noise documents in the same source mix as the full corpus, and
writes everything under ``generated_data/sources_poc/`` using the same relative
paths as ``generated_data/sources/``.

This script only READS the full corpus. It never modifies ``sources/`` or the
full ``uuid_index.json``.

Outputs:
    generated_data/sources_poc/            copied documents (same paths as sources/)
    generated_data/uuid_index_poc.json     dataset_doc_uuid -> relative path (POC only)
    generated_data/poc_manifest.json       every POC document and its role
    questions_poc.jsonl                    the selected questions

Usage:
    python -m src.scripts.poc.build_poc_dataset [OPTIONS]

Args:
    --num-questions   Total questions to select (default: 50)
    --num-unanswerable  How many of those are Info Not Found (default: 4)
    --num-noise       Random noise documents to add (default: 5000)
    --seed            Random seed (default: 42)
    --force           Replace an existing POC dataset
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from collections import Counter, defaultdict

from src.paths import (
    GENERATED_DATA_DIR,
    QUESTIONS_PATH,
    SOURCES_DIR,
    UUID_INDEX_PATH,
)

POC_SOURCES_DIR = f"{GENERATED_DATA_DIR}/sources_poc"
POC_UUID_INDEX_PATH = f"{GENERATED_DATA_DIR}/uuid_index_poc.json"
POC_MANIFEST_PATH = f"{GENERATED_DATA_DIR}/poc_manifest.json"
POC_QUESTIONS_PATH = "questions_poc.jsonl"

UNANSWERABLE_TYPE = "info_not_found"
EXCLUDED_TYPES = {"high_level", UNANSWERABLE_TYPE}


def load_questions(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def source_of(rel_path: str) -> str:
    return rel_path.split("/")[0]


def allocate_proportionally(weights: dict[str, int], total: int) -> dict[str, int]:
    """Split ``total`` across keys in proportion to ``weights`` (largest remainder)."""
    weight_sum = sum(weights.values())
    exact = {k: total * w / weight_sum for k, w in weights.items()}
    counts = {k: int(v) for k, v in exact.items()}
    leftover = total - sum(counts.values())
    by_remainder = sorted(exact, key=lambda k: (exact[k] - counts[k], k), reverse=True)
    for k in by_remainder[:leftover]:
        counts[k] += 1
    return counts


def answer_sources(question: dict, uuid_index: dict[str, str]) -> set[str]:
    return {source_of(uuid_index[d]) for d in question["expected_doc_ids"]}


def select_questions(
    questions: list[dict],
    uuid_index: dict[str, str],
    num_questions: int,
    num_unanswerable: int,
    rng: random.Random,
) -> list[dict]:
    """Stratified pick: answerable types in proportion to the full set, plus a few
    unanswerable ones. Then make sure every source has at least one answer document."""
    pool = [q for q in questions if q["question_type"] not in EXCLUDED_TYPES]
    pool = [q for q in pool if q["expected_doc_ids"]]
    unanswerable = [q for q in questions if q["question_type"] == UNANSWERABLE_TYPE]

    missing_ids = {
        d for q in pool for d in q["expected_doc_ids"] if d not in uuid_index
    }
    if missing_ids:
        raise SystemExit(f"{len(missing_ids)} answer document IDs are not in the index")

    by_type: dict[str, list[dict]] = defaultdict(list)
    for q in pool:
        by_type[q["question_type"]].append(q)

    quota = allocate_proportionally(
        {t: len(qs) for t, qs in sorted(by_type.items())},
        num_questions - num_unanswerable,
    )
    selected: list[dict] = []
    for qtype in sorted(by_type):
        selected.extend(rng.sample(by_type[qtype], quota[qtype]))

    # Make sure every source in the corpus has at least one answer document.
    all_sources = {source_of(p) for p in uuid_index.values()}
    for _ in range(100):
        covered: Counter[str] = Counter()
        for q in selected:
            covered.update(answer_sources(q, uuid_index))
        missing = sorted(all_sources - set(covered))
        if not missing:
            break
        target = missing[0]
        chosen_ids = {q["question_id"] for q in selected}
        candidates = [
            q
            for q in pool
            if q["question_id"] not in chosen_ids
            and target in answer_sources(q, uuid_index)
        ]
        if not candidates:
            raise SystemExit(f"No question has an answer document in '{target}'")
        new_q = rng.choice(candidates)
        # Replace a same-type question whose removal keeps every source covered.
        swappable = []
        for old in selected:
            if old["question_type"] != new_q["question_type"]:
                continue
            rest: Counter[str] = Counter()
            for q in selected:
                if q is not old:
                    rest.update(answer_sources(q, uuid_index))
            rest.update(answer_sources(new_q, uuid_index))
            if all_sources.issubset(set(rest) | set(missing[1:])):
                swappable.append(old)
        if not swappable:
            swappable = [
                q for q in selected if q["question_type"] == new_q["question_type"]
            ]
        selected.remove(rng.choice(swappable))
        selected.append(new_q)
    else:
        raise SystemExit("Could not cover every source with the selected questions")

    selected.extend(rng.sample(unanswerable, num_unanswerable))
    selected.sort(key=lambda q: q["question_id"])
    return selected


def select_noise(
    uuid_index: dict[str, str],
    exclude_ids: set[str],
    num_noise: int,
    rng: random.Random,
) -> list[str]:
    """Random documents per source, in proportion to the full corpus source mix."""
    by_source: dict[str, list[str]] = defaultdict(list)
    for dsid, rel_path in uuid_index.items():
        by_source[source_of(rel_path)].append(dsid)

    quota = allocate_proportionally(
        {s: len(ids) for s, ids in sorted(by_source.items())}, num_noise
    )
    noise: list[str] = []
    for source in sorted(by_source):
        candidates = sorted(i for i in by_source[source] if i not in exclude_ids)
        noise.extend(rng.sample(candidates, quota[source]))
    return noise


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the POC dataset.")
    parser.add_argument("--num-questions", type=int, default=50)
    parser.add_argument("--num-unanswerable", type=int, default=4)
    parser.add_argument("--num-noise", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--force", action="store_true", help="Replace existing POC data"
    )
    args = parser.parse_args()

    outputs = [
        POC_SOURCES_DIR,
        POC_UUID_INDEX_PATH,
        POC_MANIFEST_PATH,
        POC_QUESTIONS_PATH,
    ]
    existing = [p for p in outputs if os.path.exists(p)]
    if existing and not args.force:
        raise SystemExit(
            "POC output already exists: "
            + ", ".join(existing)
            + "\nRe-run with --force to replace it."
        )

    rng = random.Random(args.seed)

    print(f"Loading full index from {UUID_INDEX_PATH}...")
    with open(UUID_INDEX_PATH, encoding="utf-8") as f:
        uuid_index: dict[str, str] = json.load(f)
    questions = load_questions(QUESTIONS_PATH)

    selected = select_questions(
        questions, uuid_index, args.num_questions, args.num_unanswerable, rng
    )
    answer_ids = sorted({d for q in selected for d in q["expected_doc_ids"]})
    noise_ids = sorted(select_noise(uuid_index, set(answer_ids), args.num_noise, rng))

    roles = {d: "answer" for d in answer_ids}
    roles.update({d: "noise" for d in noise_ids})
    if len(roles) != len(answer_ids) + len(noise_ids):
        raise SystemExit("Overlap between answer and noise documents")

    # Copy files (replace any previous POC data only after selection succeeded).
    for p in (POC_SOURCES_DIR,):
        if os.path.exists(p):
            shutil.rmtree(p)
    manifest = []
    poc_index: dict[str, str] = {}
    for dsid in sorted(roles, key=lambda d: uuid_index[d]):
        rel_path = uuid_index[dsid]
        src = os.path.join(SOURCES_DIR, rel_path)
        dst = os.path.join(POC_SOURCES_DIR, rel_path)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
        poc_index[dsid] = rel_path
        manifest.append(
            {
                "dataset_doc_uuid": dsid,
                "path": rel_path,
                "source": source_of(rel_path),
                "role": roles[dsid],
            }
        )

    with open(POC_UUID_INDEX_PATH, "w", encoding="utf-8") as f:
        json.dump(poc_index, f, indent=2)
    with open(POC_MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "seed": args.seed,
                "num_questions": len(selected),
                "num_answer_docs": len(answer_ids),
                "num_noise_docs": len(noise_ids),
                "documents": manifest,
            },
            f,
            indent=2,
        )
    with open(POC_QUESTIONS_PATH, "w", encoding="utf-8") as f:
        for q in selected:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    verify(selected, poc_index, uuid_index)

    print("\nPOC dataset created")
    print(f"  Questions: {len(selected)} -> {POC_QUESTIONS_PATH}")
    print(f"  Documents: {len(poc_index)} -> {POC_SOURCES_DIR}")
    print(f"    answer: {len(answer_ids)}, noise: {len(noise_ids)}")
    print("  Questions by type:", dict(Counter(q["question_type"] for q in selected)))
    print("  Documents by source:")
    counts: Counter[str] = Counter()
    answer_counts: Counter[str] = Counter()
    for m in manifest:
        counts[m["source"]] += 1
        answer_counts[m["source"]] += m["role"] == "answer"
    for source in sorted(counts):
        print(
            f"    {source:14s} total={counts[source]:5d}  answer={answer_counts[source]}"
        )
    size = sum(
        os.path.getsize(os.path.join(POC_SOURCES_DIR, m["path"])) for m in manifest
    )
    print(f"  Size on disk: {size / 1e6:.1f} MB")


def verify(
    selected: list[dict], poc_index: dict[str, str], full_index: dict[str, str]
) -> None:
    """Fail loudly if the POC does not contain what the questions need."""
    for q in selected:
        for d in q["expected_doc_ids"]:
            if d not in poc_index:
                raise SystemExit(f"{q['question_id']}: answer doc {d} missing from POC")
    on_disk = set()
    for root, _dirs, files in os.walk(POC_SOURCES_DIR):
        for name in files:
            if name.endswith(".json"):
                on_disk.add(os.path.relpath(os.path.join(root, name), POC_SOURCES_DIR))
    if on_disk != set(poc_index.values()):
        raise SystemExit("Files on disk do not match the POC index")
    if len(set(poc_index.values())) != len(poc_index):
        raise SystemExit("Duplicate paths in the POC index")
    for dsid, rel_path in poc_index.items():
        if full_index[dsid] != rel_path:
            raise SystemExit(f"Path mismatch for {dsid}")
    # Spot check that file contents carry the same UUID as the index says.
    for dsid, rel_path in list(poc_index.items())[:200]:
        with open(os.path.join(POC_SOURCES_DIR, rel_path), encoding="utf-8") as f:
            if json.load(f).get("dataset_doc_uuid") != dsid:
                raise SystemExit(f"UUID inside {rel_path} does not match the index")
    print("Verification passed")


if __name__ == "__main__":
    main()
