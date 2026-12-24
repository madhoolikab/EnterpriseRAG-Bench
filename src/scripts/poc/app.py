"""Local web app for error analysis of POC runs.

Reads the run folders in ``poc_runs/`` (``retrieval.jsonl`` and friends) and
shows one question at a time with its answer, expected documents and the
retrieved documents. It also shows the run metrics (``metrics.json``) and, when
the run has been scored, the judge results (``judge_results.json``). Notes are
saved per run in ``notes.json`` in the run folder.

Usage:
    .venv/bin/python -m src.scripts.poc.app [OPTIONS]

Args:
    --run   Run id to open first (default: the newest run)
    --host  Host to bind (default: 127.0.0.1)
    --port  Port to bind (default: 8000)

Open http://127.0.0.1:8000 in a browser. Showing the similarity of an expected
document that was not retrieved needs the Postgres container and OPENAI_API_KEY.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
import threading
from typing import Any

from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse

from src.scripts.poc import settings

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app_static")
NAME_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")
MAX_NOTE_CHARS = 100_000
MAX_DOCUMENT_CHARS = 60_000

app = FastAPI(title="POC error analysis")
_write_lock = threading.Lock()
_default_run: str | None = None


# --------------------------------------------------------------------------- #
# Reading run folders
# --------------------------------------------------------------------------- #


def _run_dir(run_id: str) -> str:
    """Folder of a run. Rejects names that are not a plain folder name."""
    if not NAME_PATTERN.match(run_id):
        raise HTTPException(404, "Run not found")
    path = os.path.join(settings.RUNS_DIR, run_id)
    if not os.path.isfile(os.path.join(path, "retrieval.jsonl")):
        raise HTTPException(404, "Run not found")
    return path


def _read_json(path: str) -> Any:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _load_rows(run_id: str) -> list[dict]:
    path = os.path.join(_run_dir(run_id), "retrieval.jsonl")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _find_row(run_id: str, question_id: str) -> dict:
    for row in _load_rows(run_id):
        if row["question_id"] == question_id:
            return row
    raise HTTPException(404, "Question not found")


def _judge_by_question(run_id: str) -> dict[str, dict]:
    """Judge result of each question, keyed by question id. Empty if not judged."""
    judge = _read_json(os.path.join(_run_dir(run_id), "judge_results.json"))
    if not isinstance(judge, dict):
        return {}
    return {
        q["question_id"]: q
        for q in judge.get("questions", [])
        if isinstance(q, dict) and "question_id" in q
    }


def _list_run_ids() -> list[str]:
    if not os.path.isdir(settings.RUNS_DIR):
        return []
    names = [
        n
        for n in os.listdir(settings.RUNS_DIR)
        if NAME_PATTERN.match(n)
        and os.path.isfile(os.path.join(settings.RUNS_DIR, n, "retrieval.jsonl"))
    ]
    return sorted(names, reverse=True)


# --------------------------------------------------------------------------- #
# Notes
# --------------------------------------------------------------------------- #


def _notes_path(run_id: str) -> str:
    return os.path.join(_run_dir(run_id), "notes.json")


def _read_notes(run_id: str) -> dict[str, str]:
    notes = _read_json(_notes_path(run_id))
    return notes if isinstance(notes, dict) else {}


def _write_json_atomic(path: str, data: Any) -> None:
    """Write JSON through a temp file and a rename, so a crash cannot corrupt it."""
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


# --------------------------------------------------------------------------- #
# Shaping one question
# --------------------------------------------------------------------------- #


def _judge_summary(judge: dict | None) -> dict | None:
    """The judge fields shown in the UI for one question."""
    if not judge:
        return None
    return {
        "answer_correct": judge.get("answer_correct"),
        "correctness_reasoning": judge.get("correctness_reasoning", ""),
        "completeness_pct": judge.get("completeness_pct"),
        "document_recall_pct": judge.get("document_recall_pct"),
        "invalid_extra_docs": judge.get("invalid_extra_docs"),
        "corrected": bool(judge.get("corrected")),
    }


def _question_summary(
    row: dict, notes: dict[str, str], judge: dict | None = None
) -> dict:
    metrics = row.get("metrics") or {}
    has_expected = bool(row.get("expected_doc_ids"))
    return {
        "question_id": row["question_id"],
        "question_type": row.get("question_type"),
        "question": row.get("question", ""),
        "has_expected": has_expected,
        "hit": bool(metrics.get("hit")) if has_expected else None,
        "first_expected_rank": metrics.get("first_expected_rank"),
        "has_note": bool(notes.get(row["question_id"], "").strip()),
        "answer_correct": judge.get("answer_correct") if judge else None,
    }


def _question_detail(row: dict, note: str, judge: dict | None = None) -> dict:
    expected_ids = row.get("expected_doc_ids") or []
    cited = set(row.get("cited_ranks") or [])
    retrieved = [
        {
            "rank": d["rank"],
            "doc_id": d["dataset_doc_uuid"],
            "source": d.get("source"),
            "path": d.get("path"),
            "title": d.get("title"),
            "similarity": d.get("similarity"),
            "is_expected": d["dataset_doc_uuid"] in expected_ids,
            "is_cited": d["rank"] in cited,
        }
        for d in row.get("retrieved", [])
    ]
    rank_by_id = {d["doc_id"]: d["rank"] for d in retrieved}
    info = row.get("expected_documents") or {}
    expected = [
        {
            "doc_id": doc_id,
            "source": (info.get(doc_id) or {}).get("source"),
            "path": (info.get(doc_id) or {}).get("path"),
            "title": (info.get(doc_id) or {}).get("title"),
            "retrieved_rank": rank_by_id.get(doc_id),
            "in_table": doc_id not in (row.get("expected_missing_from_table") or []),
        }
        for doc_id in expected_ids
    ]
    metrics = row.get("metrics") or {}
    return {
        **_question_summary(row, {row["question_id"]: note}, judge),
        "judge": _judge_summary(judge),
        "answer": row.get("answer", ""),
        "gold_answer": row.get("gold_answer", ""),
        "abstained": metrics.get("abstained"),
        "expected": expected,
        "retrieved": retrieved,
        "note": note,
    }


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #


@app.get("/")
def index() -> FileResponse:
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/api/config")
def config() -> dict:
    return {"default_run": _default_run}


@app.get("/api/runs")
def list_runs() -> list[dict]:
    runs = []
    for run_id in _list_run_ids():
        run_dir = os.path.join(settings.RUNS_DIR, run_id)
        run_config = _read_json(os.path.join(run_dir, "run_config.json")) or {}
        overall = (_read_json(os.path.join(run_dir, "metrics.json")) or {}).get(
            "overall", {}
        )
        runs.append(
            {
                "run_id": run_id,
                "created_at": run_config.get("created_at"),
                "num_questions": run_config.get("num_questions"),
                "hit_rate": overall.get("hit_rate"),
                "mean_recall": overall.get("mean_recall"),
            }
        )
    return runs


@app.get("/api/runs/{run_id}/questions")
def list_questions(run_id: str) -> list[dict]:
    notes = _read_notes(run_id)
    judged = _judge_by_question(run_id)
    return [
        _question_summary(row, notes, judged.get(row["question_id"]))
        for row in _load_rows(run_id)
    ]


@app.get("/api/runs/{run_id}/metrics")
def run_metrics(run_id: str) -> dict:
    """Run level numbers: retrieval metrics, judge totals and the main settings.

    Each part is null when its file is missing, for example before the judge ran.
    """
    run_dir = _run_dir(run_id)
    run_config = _read_json(os.path.join(run_dir, "run_config.json")) or {}
    judge = _read_json(os.path.join(run_dir, "judge_results.json"))
    judge = judge if isinstance(judge, dict) else {}
    return {
        "config": {
            k: run_config.get(k)
            for k in (
                "created_at",
                "num_questions",
                "embedding_model",
                "dimensions",
                "generation_model",
                "top_k",
                "search",
            )
        },
        "retrieval": _read_json(os.path.join(run_dir, "metrics.json")),
        "judge": {
            "aggregate": judge.get("aggregate_stats"),
            "by_question_type": judge.get("question_type_stats"),
        }
        if judge.get("aggregate_stats")
        else None,
    }


@app.get("/api/runs/{run_id}/questions/{question_id}")
def get_question(run_id: str, question_id: str) -> dict:
    row = _find_row(run_id, question_id)
    judge = _judge_by_question(run_id).get(question_id)
    return _question_detail(row, _read_notes(run_id).get(question_id, ""), judge)


@app.put("/api/runs/{run_id}/questions/{question_id}/note")
def save_note(run_id: str, question_id: str, body: dict = Body(...)) -> dict:
    _find_row(run_id, question_id)
    text = body.get("text")
    if not isinstance(text, str) or len(text) > MAX_NOTE_CHARS:
        raise HTTPException(400, "Note must be text of at most 100,000 characters")
    with _write_lock:
        notes = _read_notes(run_id)
        if text.strip():
            notes[question_id] = text
        else:
            notes.pop(question_id, None)
        _write_json_atomic(_notes_path(run_id), notes)
    return {"saved": True}


@app.get("/api/runs/{run_id}/questions/{question_id}/documents/{doc_id}")
def get_document(run_id: str, question_id: str, doc_id: str) -> dict:
    """Text of a retrieved or expected document of this question."""
    row = _find_row(run_id, question_id)
    paths = {d["dataset_doc_uuid"]: d["path"] for d in row.get("retrieved", [])}
    for expected_id, info in (row.get("expected_documents") or {}).items():
        paths.setdefault(expected_id, info.get("path"))
    rel_path = paths.get(doc_id)
    if not rel_path:
        raise HTTPException(404, "Document not found")

    root = os.path.realpath(settings.SOURCES_DIR)
    full = os.path.realpath(os.path.join(root, rel_path))
    if not full.startswith(root + os.sep) or not os.path.isfile(full):
        raise HTTPException(404, "Document file not found")

    from src.scripts.poc.index_poc import embedding_text, read_document

    doc = read_document(root, os.path.relpath(full, root))
    # Exactly the text that was embedded (title, blank line, content, cut at the token limit).
    text, tokens, was_cut = embedding_text(doc)
    return {
        "doc_id": doc_id,
        "title": doc["title"],
        "text": text,
        "tokens": tokens,
        "truncated": was_cut,
    }


def _compute_similarities(question: str, doc_ids: list[str]) -> list[dict]:
    """Similarity of each document to the question, and its rank among all rows."""
    from psycopg import sql

    from src.scripts.poc import db, rag

    client = settings.get_openai_client(traced=False)
    embedding = rag.embed_question(client, question)
    conn = db.connect()
    try:
        import numpy as np

        vec = np.array(embedding, dtype=np.float32)
        total = db.count_rows(conn)
        results = []
        for doc_id in doc_ids:
            row = conn.execute(
                sql.SQL(
                    "SELECT 1 - (embedding <=> %s) FROM {table} "
                    "WHERE dataset_doc_uuid = %s AND chunk_index = 0"
                ).format(table=db.table()),
                (vec, doc_id),
            ).fetchone()
            if row is None:
                results.append({"doc_id": doc_id, "error": "Not in the table"})
                continue
            similarity = float(row[0])
            higher = conn.execute(
                sql.SQL(
                    "SELECT count(*) FROM {table} WHERE 1 - (embedding <=> %s) > %s"
                ).format(table=db.table()),
                (vec, similarity),
            ).fetchone()[0]
            results.append(
                {
                    "doc_id": doc_id,
                    "similarity": similarity,
                    "rank": higher + 1,
                    "total": total,
                }
            )
        return results
    finally:
        conn.close()


@app.get("/api/runs/{run_id}/questions/{question_id}/expected-similarity")
def expected_similarity(run_id: str, question_id: str) -> list[dict]:
    """Similarity to the question of the expected documents that were not retrieved.

    Computed on demand (needs Postgres and OpenAI) and cached in the run folder.
    """
    row = _find_row(run_id, question_id)
    retrieved_ids = {d["dataset_doc_uuid"] for d in row.get("retrieved", [])}
    missing = [d for d in row.get("expected_doc_ids", []) if d not in retrieved_ids]
    if not missing:
        return []

    cache_path = os.path.join(_run_dir(run_id), "similarity_cache.json")
    cache = _read_json(cache_path)
    cache = cache if isinstance(cache, dict) else {}
    cached = {r["doc_id"]: r for r in cache.get(question_id, [])}
    todo = [d for d in missing if d not in cached]

    if todo:
        try:
            fresh = _compute_similarities(row["question"], todo)
        except Exception as exc:  # database down, no key, network error
            raise HTTPException(
                503,
                f"Could not compute similarity ({type(exc).__name__}). "
                "Check that Docker is running and OPENAI_API_KEY is set.",
            )
        for result in fresh:
            if "error" not in result:
                cached[result["doc_id"]] = result
        with _write_lock:
            cache = _read_json(cache_path)
            cache = cache if isinstance(cache, dict) else {}
            cache[question_id] = list(cached.values())
            _write_json_atomic(cache_path, cache)
        by_id = {**cached, **{r["doc_id"]: r for r in fresh}}
    else:
        by_id = cached
    return [by_id[d] for d in missing if d in by_id]


@app.post("/api/text-similarity")
def text_similarity(body: dict = Body(...)) -> dict:
    """Cosine similarity of two texts, embedded the same way RAG embeds a question.

    Uses ``rag.embed_question`` (same model and dimensions as the index), and the
    cosine similarity that pgvector reports as ``1 - (embedding <=> query)``.
    """
    texts = [body.get("text_a"), body.get("text_b")]
    if not all(isinstance(t, str) and t.strip() for t in texts):
        raise HTTPException(400, "Both texts must be non-empty")
    if any(len(t) > MAX_DOCUMENT_CHARS for t in texts):
        raise HTTPException(400, "Text is too long")
    try:
        import numpy as np

        from src.scripts.poc import rag

        client = settings.get_openai_client(traced=False)
        a, b = (np.array(rag.embed_question(client, t), dtype=np.float64) for t in texts)
    except Exception as exc:  # no key, network error
        raise HTTPException(
            503,
            f"Could not compute similarity ({type(exc).__name__}). Check OPENAI_API_KEY and the network.",
        )
    similarity = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    return {"similarity": similarity, "model": settings.EMBEDDING_MODEL}


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def main() -> None:
    global _default_run
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", help="Run id to open first (default: newest)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    runs = _list_run_ids()
    if args.run and args.run not in runs:
        raise SystemExit(f"Run '{args.run}' not found in {settings.RUNS_DIR}/")
    _default_run = args.run or (runs[0] if runs else None)
    print(f"Open http://{args.host}:{args.port}  (run: {_default_run})")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
