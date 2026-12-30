"""Search the stored documents and answer a question from them.

``answer_question`` is the one function that the scoring script (and later a UI)
calls. It embeds the question, finds documents with exact cosine search merged
with a keyword (BM25) search (or cosine search alone), and asks the generation model to answer using only those documents.
Every step is a span in a Braintrust trace when tracing is on.
"""

from __future__ import annotations

import os
import re
from typing import Any

from src.scripts.poc import settings

from src.llm.tracing import log_to_span, traced_span
from src.scripts.poc import db, keyword

ABSTAIN_PHRASE = "not in the provided documents"

SYSTEM_PROMPT = (
    "You answer questions using only the documents provided below. "
    "Do not use any other knowledge. "
    f"If the documents do not contain the answer, reply that the answer is {ABSTAIN_PHRASE}. "
    "Do not guess. "
    "If the documents contain only part of the answer, give that part and say which part is missing. "
    "Do not mention document numbers or add citation markers inside the answer. "
    "After the answer, add a blank line and then the line 'Sources:' followed by one numbered line "
    "for each document you actually used. Copy the document's 'Source label' exactly, "
    "for example '1. Google Drive, example-file.json'. "
    "If you used no document, write 'Sources: none'."
)

SOURCE_NAMES = {
    "google_drive": "Google Drive",
    "gmail": "Gmail",
    "slack": "Slack",
    "confluence": "Confluence",
    "jira": "Jira",
    "linear": "Linear",
    "github": "GitHub",
    "hubspot": "HubSpot",
    "fireflies": "Fireflies",
}

_CITATION = re.compile(r"\[\s*Documents?\s+([^\]]*)\]", re.IGNORECASE)
_SOURCES_HEADING = re.compile(
    r"^\W*sources(?:\s+used)?\s*:(.*)$|^\W*sources(?:\s+used)?\W*$", re.IGNORECASE
)


def source_label(doc: dict) -> str:
    """How a document is named to the person asking, such as 'Google Drive, file.json'."""
    name = SOURCE_NAMES.get(doc["source"], doc["source"])
    return f"{name}, {os.path.basename(doc['path'])}"


def cited_ranks(answer: str, num_documents: int) -> list[int]:
    """Document numbers cited as [Document N], in case the model uses that form."""
    ranks: set[int] = set()
    for match in _CITATION.finditer(answer):
        ranks.update(int(n) for n in re.findall(r"\d+", match.group(1)))
    return sorted(r for r in ranks if 1 <= r <= num_documents)


def strip_citations(answer: str) -> str:
    """The text without any [Document N] markers."""
    cleaned = re.sub(r"\s*\[\s*Documents?\s+[^\]]*\]", "", answer, flags=re.IGNORECASE)
    return cleaned.strip()


def split_sources(raw: str) -> tuple[str, str | None]:
    """Split the model's reply into the answer and the text after its 'Sources:' line."""
    lines = raw.strip().splitlines()
    for i in range(len(lines) - 1, -1, -1):
        match = _SOURCES_HEADING.match(lines[i].strip())
        if match:
            rest = match.group(1) or ""
            return "\n".join(lines[:i]), "\n".join([rest] + lines[i + 1 :])
    return raw, None


def parse_answer(raw: str, retrieved: list[dict]) -> tuple[str, list[dict]]:
    """The answer text and the retrieved documents that the model says it used.

    Documents are matched by file name in the model's sources list. If the model
    wrote no sources list, any [Document N] markers are used instead.
    """
    body, tail = split_sources(raw)
    if tail is None:
        ranks = cited_ranks(raw, len(retrieved))
        used = [d for d in retrieved if d["rank"] in ranks]
    else:
        low = tail.lower()
        found = [(low.find(os.path.basename(d["path"]).lower()), d) for d in retrieved]
        used = [d for pos, d in sorted(found, key=lambda x: x[0]) if pos >= 0]
    return strip_citations(body), used


def format_answer_with_sources(answer: str, used: list[dict]) -> str:
    """The answer followed by a numbered list of the documents it used."""
    if not used:
        return f"{answer.strip()}\n\nSources: none"
    lines = [answer.strip(), "", "Sources:"]
    lines += [f"{i}. {source_label(d)}" for i, d in enumerate(used, 1)]
    return "\n".join(lines)


def source_summary(doc: dict) -> dict:
    """The fields shown for a retrieved document in a trace."""
    return {
        "rank": doc["rank"],
        "title": doc["title"],
        "file_name": os.path.basename(doc["path"]),
        "source": doc["source"],
        "path": doc["path"],
        "dataset_doc_uuid": doc["dataset_doc_uuid"],
        "similarity": round(doc["similarity"], 4),
        "dense_rank": doc.get("dense_rank"),
        "keyword_rank": doc.get("keyword_rank"),
        "fused_score": (
            round(doc["fused_score"], 5) if doc.get("fused_score") is not None else None
        ),
    }


def embed_question(client: Any, question: str) -> list[float]:
    with traced_span("embed_question", span_type="function") as span:
        response = client.embeddings.create(
            model=settings.EMBEDDING_MODEL,
            input=[question],
            dimensions=settings.EMBEDDING_DIMENSIONS,
        )
        log_to_span(
            span,
            input=question,
            metadata={
                "model": settings.EMBEDDING_MODEL,
                "dimensions": settings.EMBEDDING_DIMENSIONS,
            },
        )
        return list(response.data[0].embedding)


def check_corpus_size(conn: Any) -> None:
    """Stop if the table is too big for the POC search, which ranks every document."""
    count = db.count_rows(conn)
    if count > settings.MAX_DOCUMENTS:
        raise SystemExit(
            f"The table has {count:,} documents, more than the POC limit of "
            f"{settings.MAX_DOCUMENTS:,}. This search scores every document for every "
            "question and keeps the keyword index in memory, so it is built for the "
            "POC only. The full corpus needs an indexed dense search and a "
            "database-side keyword search first (set POC_MAX_DOCUMENTS to override)."
        )


def rank_all(conn: Any, question: str, query_embedding: list[float]) -> dict:
    """Rank every stored document for the question, by embedding and by keywords.

    ``dense`` lists all documents by cosine similarity. ``keyword`` lists the
    documents that share at least one word with the question, by BM25 score.
    """
    check_corpus_size(conn)
    dense = [
        dict(d, dense_rank=i)
        for i, d in enumerate(db.all_scores(conn, query_embedding), 1)
    ]
    return {"dense": dense, "keyword": keyword.get_index(conn).ranking(question)}


def retrieve(
    conn: Any,
    question: str,
    query_embedding: list[float],
    top_k: int,
    search_mode: str,
    rrf_k: int,
    depth: int,
) -> tuple[list[dict], dict]:
    """The ``top_k`` documents for the question, and the full rankings behind them.

    In "dense" mode the documents are the closest by embedding. In "hybrid" mode
    the embedding and keyword rankings are merged with Reciprocal Rank Fusion.
    Each document records its rank in both searches, so a run can be replayed
    with other settings.
    """
    with traced_span("search", span_type="function") as span:
        rankings = rank_all(conn, question, query_embedding)
        dense_by_id = {d["dataset_doc_uuid"]: d for d in rankings["dense"]}
        keyword_by_id = {d["dataset_doc_uuid"]: d for d in rankings["keyword"]}
        if search_mode == "hybrid":
            chosen = keyword.fuse_rankings(
                rankings["dense"], rankings["keyword"], rrf_k, depth
            )[:top_k]
            fused_scores = {c["dataset_doc_uuid"]: c["fused_score"] for c in chosen}
            chosen_ids = [c["dataset_doc_uuid"] for c in chosen]
        else:
            chosen_ids = [d["dataset_doc_uuid"] for d in rankings["dense"][:top_k]]
            fused_scores = {}
        stored = db.fetch_documents(conn, chosen_ids)
        docs = []
        for rank, doc_id in enumerate(chosen_ids, 1):
            dense_doc = dense_by_id[doc_id]
            kw = keyword_by_id.get(doc_id)
            docs.append(
                {
                    "rank": rank,
                    "dataset_doc_uuid": doc_id,
                    **stored[doc_id],
                    "similarity": dense_doc["similarity"],
                    "dense_rank": dense_doc["dense_rank"],
                    "keyword_rank": kw["keyword_rank"] if kw else None,
                    "keyword_score": kw["keyword_score"] if kw else None,
                    "fused_score": fused_scores.get(doc_id),
                }
            )
        log_to_span(
            span,
            input={
                "table": settings.TABLE_NAME,
                "top_k": top_k,
                "search_mode": search_mode,
                "rrf_k": rrf_k,
                "candidate_depth": depth,
            },
            output=[source_summary(d) for d in docs],
        )
        return docs, rankings


def format_documents(docs: list[dict]) -> str:
    parts = []
    for d in docs:
        parts.append(
            f"Document {d['rank']}\nTitle: {d['title']}\nSource label: {source_label(d)}\n"
            f"Path: {d['path']}\n\n{d['content']}"
        )
    return "\n\n---\n\n".join(parts)


def generate_answer(client: Any, question: str, docs: list[dict]) -> str:
    with traced_span("generate_answer", span_type="function") as span:
        user_message = f"Documents:\n\n{format_documents(docs)}\n\nQuestion: {question}"
        response = client.chat.completions.create(
            model=settings.GENERATION_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
        )
        answer = response.choices[0].message.content or ""
        log_to_span(
            span,
            input={
                "question": question,
                "documents": [d["dataset_doc_uuid"] for d in docs],
            },
            output=answer,
            metadata={"model": settings.GENERATION_MODEL},
        )
        return answer


def answer_question(
    question: str,
    conn: Any,
    client: Any,
    top_k: int | None = None,
    search_mode: str | None = None,
    rrf_k: int | None = None,
) -> dict:
    """Retrieve documents for ``question`` and answer it from them.

    Returns the answer and the ranked documents (without their full text).
    """
    top_k = top_k or settings.TOP_K
    search_mode = search_mode or settings.SEARCH_MODE
    rrf_k = rrf_k or settings.RRF_K
    depth = settings.CANDIDATE_DEPTH
    with traced_span("rag_question", span_type="task") as span:
        query_embedding = embed_question(client, question)
        docs, rankings = retrieve(
            conn, question, query_embedding, top_k, search_mode, rrf_k, depth
        )
        raw_answer = generate_answer(client, question, docs)
        retrieved = [{k: v for k, v in d.items() if k != "content"} for d in docs]
        answer, used = parse_answer(raw_answer, retrieved)
        cited = [d["rank"] for d in used]
        answer_with_sources = format_answer_with_sources(answer, used)
        log_to_span(
            span,
            input=question,
            output={
                "answer": answer,
                "answer_with_sources": answer_with_sources,
                "sources_used": [source_summary(d) for d in docs if d["rank"] in cited],
            },
            metadata={
                "all_retrieved": [source_summary(d) for d in docs],
                "retrieved_document_ids": [d["dataset_doc_uuid"] for d in docs],
                "top_k": top_k,
                "search_mode": search_mode,
                "rrf_k": rrf_k,
                "candidate_depth": depth,
                "embedding_model": settings.EMBEDDING_MODEL,
                "dimensions": settings.EMBEDDING_DIMENSIONS,
                "generation_model": settings.GENERATION_MODEL,
                "table": settings.TABLE_NAME,
            },
        )
    return {
        "question": question,
        "query_embedding": query_embedding,
        "rankings": rankings,
        "answer": answer,
        "raw_model_output": raw_answer,
        "answer_with_sources": answer_with_sources,
        "cited_ranks": cited,
        "retrieved": retrieved,
        "settings": {
            "embedding_model": settings.EMBEDDING_MODEL,
            "dimensions": settings.EMBEDDING_DIMENSIONS,
            "generation_model": settings.GENERATION_MODEL,
            "top_k": top_k,
            "search_mode": search_mode,
            "rrf_k": rrf_k,
            "candidate_depth": depth,
            "table": settings.TABLE_NAME,
        },
    }
