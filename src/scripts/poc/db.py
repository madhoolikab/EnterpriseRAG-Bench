"""Postgres and pgvector helpers for the POC pipeline."""

from __future__ import annotations

from src.scripts.poc import settings

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg import sql


def connect() -> psycopg.Connection:
    """Connect to Postgres, make sure the pgvector extension exists, register it."""
    conn = psycopg.connect(settings.DATABASE_URL, autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    return conn


def table() -> sql.Identifier:
    return sql.Identifier(settings.TABLE_NAME)


def create_schema(conn: psycopg.Connection) -> None:
    """Create the documents table if it does not exist.

    One row per document chunk. Documents are embedded whole for now, so
    ``chunk_index`` is always 0, but the column lets chunking be added later
    without changing the table.
    """
    conn.execute(sql.SQL("""
            CREATE TABLE IF NOT EXISTS {table} (
                dataset_doc_uuid text NOT NULL,
                chunk_index integer NOT NULL DEFAULT 0,
                source text NOT NULL,
                path text NOT NULL,
                title text NOT NULL,
                content text NOT NULL,
                metadata jsonb NOT NULL DEFAULT '{{}}'::jsonb,
                embedding_model text NOT NULL,
                embedding vector({dims}) NOT NULL,
                created_at timestamptz NOT NULL DEFAULT now(),
                PRIMARY KEY (dataset_doc_uuid, chunk_index)
            )
            """).format(table=table(), dims=sql.Literal(settings.EMBEDDING_DIMENSIONS)))
    conn.execute(
        sql.SQL("CREATE INDEX IF NOT EXISTS {idx} ON {table} (source)").format(
            idx=sql.Identifier(f"{settings.TABLE_NAME}_source_idx"), table=table()
        )
    )


def drop_schema(conn: psycopg.Connection) -> None:
    conn.execute(sql.SQL("DROP TABLE IF EXISTS {table}").format(table=table()))


def count_rows(conn: psycopg.Connection) -> int:
    row = conn.execute(
        sql.SQL("SELECT count(*) FROM {table}").format(table=table())
    ).fetchone()
    assert row is not None
    return int(row[0])


def stored_document_ids(conn: psycopg.Connection) -> set[str]:
    rows = conn.execute(
        sql.SQL("SELECT dataset_doc_uuid FROM {table} WHERE chunk_index = 0").format(
            table=table()
        )
    ).fetchall()
    return {r[0] for r in rows}


def search(
    conn: psycopg.Connection, query_embedding: list[float], top_k: int
) -> list[dict]:
    """Exact cosine similarity search. Returns the ``top_k`` closest rows."""
    vec = np.array(query_embedding, dtype=np.float32)
    rows = conn.execute(
        sql.SQL("""
            SELECT dataset_doc_uuid, chunk_index, source, path, title, content,
                   1 - (embedding <=> %s) AS similarity
            FROM {table}
            ORDER BY embedding <=> %s
            LIMIT %s
            """).format(table=table()),
        (vec, vec, top_k),
    ).fetchall()
    return [
        {
            "rank": i + 1,
            "dataset_doc_uuid": r[0],
            "chunk_index": r[1],
            "source": r[2],
            "path": r[3],
            "title": r[4],
            "content": r[5],
            "similarity": float(r[6]),
        }
        for i, r in enumerate(rows)
    ]


def fetch_documents(conn: psycopg.Connection, doc_ids: list[str]) -> dict[str, dict]:
    """Source, path, title and full text of the given documents, by document ID."""
    if not doc_ids:
        return {}
    rows = conn.execute(
        sql.SQL(
            "SELECT dataset_doc_uuid, chunk_index, source, path, title, content "
            "FROM {table} WHERE chunk_index = 0 AND dataset_doc_uuid = ANY(%s)"
        ).format(table=table()),
        (doc_ids,),
    ).fetchall()
    return {
        r[0]: {
            "chunk_index": r[1],
            "source": r[2],
            "path": r[3],
            "title": r[4],
            "content": r[5],
        }
        for r in rows
    }


def all_scores(conn: psycopg.Connection, query_embedding: list[float]) -> list[dict]:
    """Cosine similarity of the question to every stored document, best first."""
    vec = np.array(query_embedding, dtype=np.float32)
    rows = conn.execute(
        sql.SQL("""
            SELECT dataset_doc_uuid, source, 1 - (embedding <=> %s) AS similarity
            FROM {table}
            WHERE chunk_index = 0
            ORDER BY embedding <=> %s
            """).format(table=table()),
        (vec, vec),
    ).fetchall()
    return [
        {"dataset_doc_uuid": r[0], "source": r[1], "similarity": float(r[2])}
        for r in rows
    ]


def describe_documents(conn: psycopg.Connection, doc_ids: list[str]) -> dict[str, dict]:
    """Source, path and title for the given document IDs that are in the table."""
    if not doc_ids:
        return {}
    rows = conn.execute(
        sql.SQL(
            "SELECT dataset_doc_uuid, source, path, title FROM {table} "
            "WHERE chunk_index = 0 AND dataset_doc_uuid = ANY(%s)"
        ).format(table=table()),
        (doc_ids,),
    ).fetchall()
    return {r[0]: {"source": r[1], "path": r[2], "title": r[3]} for r in rows}
