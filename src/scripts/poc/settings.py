"""Settings for the POC pipeline.

Values come from environment variables, which can be set in a ``.env`` file in
the repo root (see ``.env.example``). Import this module before anything that
reads Braintrust settings, so the ``.env`` file is loaded first.
"""

from __future__ import annotations

import os
import re
from typing import Any

from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv(
    "DATABASE_URL", "postgresql://postgres:enterprise_rag@localhost:5433/enterprise_rag"
)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

EMBEDDING_MODEL = os.getenv("POC_EMBEDDING_MODEL", "text-embedding-3-large")
EMBEDDING_DIMENSIONS = int(os.getenv("POC_EMBEDDING_DIMENSIONS", "1536"))
# Maximum tokens the embedding model accepts for one input.
EMBEDDING_MAX_INPUT_TOKENS = 8191
GENERATION_MODEL = os.getenv("POC_GENERATION_MODEL", "gpt-5.4")
TOP_K = int(os.getenv("POC_TOP_K", "10"))
# "hybrid" merges the embedding search with a keyword (BM25) search using
# Reciprocal Rank Fusion. "dense" uses the embedding search alone.
SEARCH_MODE = os.getenv("POC_SEARCH_MODE", "hybrid")
# Constant in the fusion score 1 / (RRF_K + rank). Smaller values make a top
# rank in either search count for more.
RRF_K = int(os.getenv("POC_RRF_K", "60"))
# The POC search ranks every document on every question, and keeps the keyword
# index in memory. That is only practical for a small table, so runs stop above
# this many documents. The full corpus needs the scalable version of the search.
MAX_DOCUMENTS = int(os.getenv("POC_MAX_DOCUMENTS", "10000"))
# How many documents of each search take part in the fusion.
CANDIDATE_DEPTH = int(os.getenv("POC_CANDIDATE_DEPTH", "50"))

# The POC folder by default. Set SOURCES_DIR to use another folder.
SOURCES_DIR = os.getenv("SOURCES_DIR", "generated_data/sources_poc")
QUESTIONS_FILE = os.getenv("POC_QUESTIONS_FILE", "questions_poc.jsonl")
RUNS_DIR = os.getenv("POC_RUNS_DIR", "poc_runs")


def _default_table_name() -> str:
    slug = re.sub(r"[^a-z0-9]", "", EMBEDDING_MODEL.replace("text-embedding-", ""))
    return f"docs_openai{slug}_{EMBEDDING_DIMENSIONS}_whole"


TABLE_NAME = os.getenv("POC_TABLE_NAME", _default_table_name())

if SEARCH_MODE not in ("dense", "hybrid"):
    raise SystemExit(f"POC_SEARCH_MODE must be 'dense' or 'hybrid', not '{SEARCH_MODE}'.")

if not re.fullmatch(r"[a-z_][a-z0-9_]*", TABLE_NAME):
    raise SystemExit(
        f"Invalid table name '{TABLE_NAME}'. Use lowercase letters, digits and _."
    )


def setup_tracing() -> bool:
    """Start Braintrust tracing if it is configured. Returns True when it is on."""
    from src.llm.tracing import init_tracing, is_tracing_enabled

    if not is_tracing_enabled():
        print(
            "Braintrust tracing: off "
            "(set BRAINTRUST_API_KEY and BRAINTRUST_PROJECT in .env to turn it on)"
        )
        return False
    init_tracing()
    print(f"Braintrust tracing: on (project '{os.getenv('BRAINTRUST_PROJECT')}')")
    return True


def get_openai_client(traced: bool = True) -> Any:
    """Create the OpenAI client.

    When ``traced`` is True and Braintrust tracing is on, every call is recorded
    in the trace, including the full request text. Ingestion passes False, so the
    text of every document is not uploaded.
    """
    from openai import OpenAI

    if not OPENAI_API_KEY:
        raise SystemExit("OPENAI_API_KEY is not set. Add it to your .env file.")
    client = OpenAI(api_key=OPENAI_API_KEY)

    from src.llm.tracing import is_tracing_enabled

    if traced and is_tracing_enabled():
        from braintrust import wrap_openai

        client = wrap_openai(client)
    return client
