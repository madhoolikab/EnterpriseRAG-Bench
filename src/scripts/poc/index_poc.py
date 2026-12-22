"""Embed whole documents with OpenAI and store them in Postgres (pgvector).

Reads every ``.json`` document under ``SOURCES_DIR`` (the POC folder by
default), builds the text ``"<title>\\n\\n<content>"``, embeds it, and inserts one
row per document. Documents already in the table are skipped, so a stopped run
can be started again. Documents longer than the model limit are cut at the
limit for embedding only. The full text is still stored.

Usage:
    python -m src.scripts.poc.index_poc [OPTIONS]

Args:
    --limit            Process only the first N documents (by path)
    --for-questions    Only the answer documents of the first N questions
    --extra-docs       With --for-questions, also add this many other documents
    --batch-size       Documents per embedding request (default: 100)
    --recreate         Drop and recreate the table first
    --yes              Allow more than 20,000 documents (a large, paid run)
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any

from src.scripts.poc import settings

import numpy as np
import tiktoken
from psycopg.types.json import Jsonb
from psycopg import sql
from tqdm import tqdm

from src.llm.tracing import flush_traces, log_to_span, traced_span
from src.scripts.poc import db
from src.utils.document_content import extract_document_content

MAX_BATCH_TOKENS = 250_000
LARGE_RUN_DOCS = 20_000
PRICE_PER_MILLION_TOKENS = 0.13  # text-embedding-3-large, standard

_encoding = tiktoken.get_encoding("cl100k_base")


def list_document_paths(sources_dir: str) -> list[str]:
    """Relative paths of all .json documents under ``sources_dir``, sorted."""
    paths = []
    for root, _dirs, files in os.walk(sources_dir):
        for name in files:
            if name.endswith(".json"):
                paths.append(os.path.relpath(os.path.join(root, name), sources_dir))
    return sorted(paths)


def read_document(sources_dir: str, rel_path: str) -> dict:
    """Load a document and return the fields that are stored in the table."""
    with open(os.path.join(sources_dir, rel_path), encoding="utf-8") as f:
        doc = json.load(f)
    title, content = extract_document_content(doc)
    skip = set(doc["content_field_names"])
    metadata = {k: v for k, v in doc.items() if k not in skip}
    return {
        "dataset_doc_uuid": doc["dataset_doc_uuid"],
        "path": rel_path,
        "source": rel_path.split(os.sep)[0],
        "title": _clean(title),
        "content": _clean(content),
        "metadata": json.loads(json.dumps(metadata).replace("\\u0000", "")),
    }


def _clean(text: str) -> str:
    # Postgres text cannot hold NUL characters.
    return text.replace("\x00", "")


def embedding_text(doc: dict) -> tuple[str, int, bool]:
    """Text to embed, its token count, and whether it was cut at the model limit."""
    text = f"{doc['title']}\n\n{doc['content']}"
    tokens = _encoding.encode(text, disallowed_special=())
    if len(tokens) <= settings.EMBEDDING_MAX_INPUT_TOKENS:
        return text, len(tokens), False
    cut = tokens[: settings.EMBEDDING_MAX_INPUT_TOKENS]
    return _encoding.decode(cut), len(cut), True


def select_paths(args: argparse.Namespace, all_paths: list[str]) -> list[str]:
    if args.for_questions is None:
        return all_paths[: args.limit] if args.limit else all_paths

    # Answer documents of the first N questions, found through the POC index.
    with open(settings.QUESTIONS_FILE, encoding="utf-8") as f:
        questions = [json.loads(line) for line in f if line.strip()][
            : args.for_questions
        ]
    wanted = {d for q in questions for d in q["expected_doc_ids"]}
    index_path = os.getenv("UUID_INDEX_PATH", "generated_data/uuid_index_poc.json")
    with open(index_path, encoding="utf-8") as f:
        uuid_index = json.load(f)
    answer_paths = sorted(uuid_index[d] for d in wanted if d in uuid_index)
    others = [p for p in all_paths if p not in set(answer_paths)][: args.extra_docs]
    return answer_paths + others


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed documents into Postgres.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--for-questions", type=int, default=None)
    parser.add_argument("--extra-docs", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--recreate", action="store_true")
    parser.add_argument("--yes", action="store_true")
    args = parser.parse_args()

    settings.setup_tracing()
    all_paths = list_document_paths(settings.SOURCES_DIR)
    paths = select_paths(args, all_paths)
    print(f"Source folder: {settings.SOURCES_DIR} ({len(all_paths)} documents found)")
    print(f"Documents selected: {len(paths)}")
    print(
        f"Table: {settings.TABLE_NAME}  Model: {settings.EMBEDDING_MODEL}  Dimensions: {settings.EMBEDDING_DIMENSIONS}"
    )

    if len(paths) > LARGE_RUN_DOCS and not args.yes:
        raise SystemExit(
            f"{len(paths)} documents is a large run (roughly "
            f"${len(paths) * 1200 * PRICE_PER_MILLION_TOKENS / 1e6:.0f} in embedding cost). "
            "Run again with --yes to continue."
        )

    conn = db.connect()
    if args.recreate:
        db.drop_schema(conn)
    db.create_schema(conn)
    already = db.stored_document_ids(conn)

    client = settings.get_openai_client(traced=False)

    totals = {"stored": 0, "skipped": 0, "bad": 0, "cut": 0, "tokens": 0}
    batch: list[tuple[dict, str, int]] = []
    batch_tokens = 0

    insert = sql.SQL(
        "INSERT INTO {table} (dataset_doc_uuid, chunk_index, source, path, title, content, "
        "metadata, embedding_model, embedding) VALUES (%s, 0, %s, %s, %s, %s, %s, %s, %s) "
        "ON CONFLICT DO NOTHING"
    ).format(table=db.table())

    def flush(run_span: Any) -> None:
        nonlocal batch, batch_tokens
        if not batch:
            return
        with traced_span("embed_and_store_batch", span_type="task") as span:
            response = client.embeddings.create(
                model=settings.EMBEDDING_MODEL,
                input=[text for _doc, text, _n in batch],
                dimensions=settings.EMBEDDING_DIMENSIONS,
            )
            rows = []
            for (doc, _text, _n), item in zip(batch, response.data):
                rows.append(
                    (
                        doc["dataset_doc_uuid"],
                        doc["source"],
                        doc["path"],
                        doc["title"],
                        doc["content"],
                        Jsonb(doc["metadata"]),
                        settings.EMBEDDING_MODEL,
                        np.array(item.embedding, dtype=np.float32),
                    )
                )
            with conn.cursor() as cur:
                cur.executemany(insert, rows)
            totals["stored"] += len(rows)
            totals["tokens"] += batch_tokens
            log_to_span(
                span,
                input={"documents": [d["dataset_doc_uuid"] for d, _t, _n in batch]},
                output={"stored": len(rows), "embedding_tokens": batch_tokens},
            )
        batch = []
        batch_tokens = 0

    with traced_span("ingest_documents", span_type="task") as run_span:
        log_to_span(
            run_span,
            input={
                "sources_dir": settings.SOURCES_DIR,
                "documents_selected": len(paths),
            },
            metadata={
                "table": settings.TABLE_NAME,
                "embedding_model": settings.EMBEDDING_MODEL,
                "dimensions": settings.EMBEDDING_DIMENSIONS,
            },
        )
        for rel_path in tqdm(paths, desc="Embedding", unit="doc"):
            try:
                doc = read_document(settings.SOURCES_DIR, rel_path)
            except Exception as e:  # unreadable or malformed document
                print(f"  Skipping {rel_path}: {e}")
                totals["bad"] += 1
                continue
            if doc["dataset_doc_uuid"] in already:
                totals["skipped"] += 1
                continue
            text, n_tokens, was_cut = embedding_text(doc)
            totals["cut"] += was_cut
            if batch and (
                len(batch) >= args.batch_size
                or batch_tokens + n_tokens > MAX_BATCH_TOKENS
            ):
                flush(run_span)
            batch.append((doc, text, n_tokens))
            batch_tokens += n_tokens
        flush(run_span)
        log_to_span(run_span, output=dict(totals))

    flush_traces()
    cost = totals["tokens"] * PRICE_PER_MILLION_TOKENS / 1e6
    print("\nDone")
    print(f"  Stored this run: {totals['stored']}")
    print(f"  Already in table (skipped): {totals['skipped']}")
    print(f"  Unreadable documents: {totals['bad']}")
    print(
        f"  Cut at the {settings.EMBEDDING_MAX_INPUT_TOKENS} token limit: {totals['cut']}"
    )
    print(
        f"  Embedding tokens: {totals['tokens']:,} (about ${cost:.2f} at standard price)"
    )
    print(f"  Rows in table now: {db.count_rows(conn)}")


if __name__ == "__main__":
    main()
