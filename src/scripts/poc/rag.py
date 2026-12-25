"""Search the stored documents and answer a question from them.

``answer_question`` is the one function that the scoring script (and later a UI)
calls. It embeds the question, finds the closest documents with exact cosine
search, and asks the generation model to answer using only those documents.
Every step is a span in a Braintrust trace when tracing is on.
"""

from __future__ import annotations

import os
import re
from typing import Any

from src.scripts.poc import settings

from src.llm.tracing import log_to_span, traced_span
from src.scripts.poc import db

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


def retrieve(conn: Any, query_embedding: list[float], top_k: int) -> list[dict]:
    with traced_span("vector_search", span_type="function") as span:
        docs = db.search(conn, query_embedding, top_k)
        log_to_span(
            span,
            input={"table": settings.TABLE_NAME, "top_k": top_k, "metric": "cosine"},
            output=[source_summary(d) for d in docs],
        )
        return docs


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
    question: str, conn: Any, client: Any, top_k: int | None = None
) -> dict:
    """Retrieve documents for ``question`` and answer it from them.

    Returns the answer and the ranked documents (without their full text).
    """
    top_k = top_k or settings.TOP_K
    with traced_span("rag_question", span_type="task") as span:
        query_embedding = embed_question(client, question)
        docs = retrieve(conn, query_embedding, top_k)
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
                "embedding_model": settings.EMBEDDING_MODEL,
                "dimensions": settings.EMBEDDING_DIMENSIONS,
                "generation_model": settings.GENERATION_MODEL,
                "table": settings.TABLE_NAME,
            },
        )
    return {
        "question": question,
        "query_embedding": query_embedding,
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
            "table": settings.TABLE_NAME,
        },
    }
