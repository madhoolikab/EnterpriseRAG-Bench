"""Keyword (BM25) search over the stored documents, and rank fusion.

BM25 scores a document by how many of the question's words it contains. Rare
words count more than common ones, and a word repeated many times helps with
diminishing returns. A long document is slightly discounted.

The index is built in memory from the documents table (about 5,000 documents
in the POC, a few seconds) the first time it is needed. This is fine for the
POC. A corpus of hundreds of thousands of documents needs a search engine or
Postgres full-text search instead.

``fuse_rankings`` merges ranked lists with Reciprocal Rank Fusion: each
document scores ``1 / (rrf_k + rank)`` in every list it appears in, and the
scores are added. Only ranks are used, because cosine similarity and BM25
scores are on different scales and cannot be compared directly.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Any

import numpy as np
from psycopg import sql

from src.scripts.poc import db, settings

K1 = 1.5
B = 0.75

_TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    """a an and are as at be been but by can could did do does for from had has have
    how i if in into is it its of on or our s so than that the their then there these
    they this to us was we were what when where which who why will with would you your
    """.split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase words and numbers, without very common words."""
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25Index:
    """BM25 over a list of documents, each given as (document id, text)."""

    def __init__(self, documents: list[tuple[str, str]]):
        self.doc_ids = [d for d, _ in documents]
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        lengths = []
        for i, (_, text) in enumerate(documents):
            counts: dict[str, int] = defaultdict(int)
            tokens = tokenize(text)
            for t in tokens:
                counts[t] += 1
            lengths.append(len(tokens))
            for term, n in counts.items():
                self.postings[term].append((i, n))
        self.lengths = np.array(lengths, dtype=np.float64)
        self.avg_length = float(self.lengths.mean()) if len(lengths) else 0.0
        n_docs = len(documents)
        self.idf = {
            term: math.log(1 + (n_docs - len(p) + 0.5) / (len(p) + 0.5))
            for term, p in self.postings.items()
        }

    def scores(self, query: str) -> np.ndarray:
        """BM25 score of the query against every document, in index order."""
        out = np.zeros(len(self.doc_ids), dtype=np.float64)
        norm = K1 * (1 - B + B * self.lengths / (self.avg_length or 1.0))
        for term in set(tokenize(query)):
            for i, tf in self.postings.get(term, ()):
                out[i] += self.idf[term] * tf * (K1 + 1) / (tf + norm[i])
        return out

    def ranking(self, query: str) -> list[dict]:
        """Documents with a score above zero, best first, with ranks from 1."""
        scores = self.scores(query)
        order = np.argsort(-scores, kind="stable")
        return [
            {
                "dataset_doc_uuid": self.doc_ids[i],
                "keyword_score": float(scores[i]),
                "keyword_rank": rank,
            }
            for rank, i in enumerate(order, 1)
            if scores[i] > 0
        ]


_cache: dict[tuple[str, int], BM25Index] = {}


def get_index(conn: Any) -> BM25Index:
    """The BM25 index for the documents table, built once per process."""
    count = db.count_rows(conn)
    key = (settings.TABLE_NAME, count)
    if key not in _cache:
        rows = conn.execute(
            sql.SQL(
                "SELECT dataset_doc_uuid, title, content FROM {table} "
                "WHERE chunk_index = 0 ORDER BY dataset_doc_uuid"
            ).format(table=db.table())
        ).fetchall()
        _cache[key] = BM25Index([(r[0], f"{r[1]}\n{r[2]}") for r in rows])
    return _cache[key]


def fuse_rankings(
    dense: list[dict],
    keyword: list[dict],
    rrf_k: int,
    depth: int,
) -> list[dict]:
    """Merge the dense and keyword rankings with Reciprocal Rank Fusion.

    Only the first ``depth`` documents of each list take part. Each result has
    ``dataset_doc_uuid``, ``fused_score``, and the document's rank in each list
    (None when it was outside that list's first ``depth``). Best first. Ties go
    to the better dense rank.
    """
    fused: dict[str, dict] = {}
    for name, ranking, rank_key in (
        ("dense", dense, "dense_rank"),
        ("keyword", keyword, "keyword_rank"),
    ):
        for d in ranking[:depth]:
            entry = fused.setdefault(
                d["dataset_doc_uuid"],
                {
                    "dataset_doc_uuid": d["dataset_doc_uuid"],
                    "fused_score": 0.0,
                    "dense_rank": None,
                    "keyword_rank": None,
                },
            )
            entry[rank_key] = d[rank_key]
            entry["fused_score"] += 1.0 / (rrf_k + d[rank_key])
    return sorted(
        fused.values(),
        key=lambda e: (-e["fused_score"], e["dense_rank"] or 10**9),
    )
