"""Ask one question and print the answer with the documents it used.

Usage:
    python -m src.scripts.poc.ask "your question" [--top-k N]

The answer is followed by the sources it cites (title, source system, file name
and path) and the other documents that were retrieved. The question is traced in
Braintrust when tracing is on.
"""

from __future__ import annotations

import argparse

from src.scripts.poc import settings

from src.llm.tracing import flush_traces
from src.scripts.poc import db, rag


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a question.")
    parser.add_argument("question")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--search-mode", choices=["dense", "hybrid"], default=None)
    args = parser.parse_args()

    settings.setup_tracing()
    conn = db.connect()
    client = settings.get_openai_client()
    result = rag.answer_question(
        args.question,
        conn,
        client,
        top_k=args.top_k,
        search_mode=args.search_mode,
    )
    print()
    print(result["answer_with_sources"])
    flush_traces()


if __name__ == "__main__":
    main()
