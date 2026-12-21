"""Create the POC documents table and check that pgvector works.

Usage:
    python -m src.scripts.poc.setup_db [--recreate]

Args:
    --recreate   Drop the table first. This deletes every stored embedding.
"""

from __future__ import annotations

import argparse

from src.scripts.poc import settings
from src.scripts.poc import db


def main() -> None:
    parser = argparse.ArgumentParser(description="Create the POC documents table.")
    parser.add_argument("--recreate", action="store_true", help="Drop the table first")
    args = parser.parse_args()

    conn = db.connect()
    version_row = conn.execute(
        "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
    ).fetchone()
    assert version_row is not None
    print(f"Connected. pgvector version {version_row[0]}")

    if args.recreate:
        print(f"Dropping table {settings.TABLE_NAME}...")
        db.drop_schema(conn)
    db.create_schema(conn)
    print(
        f"Table {settings.TABLE_NAME} is ready ({db.count_rows(conn)} rows, {settings.EMBEDDING_DIMENSIONS} dimensions)"
    )

    # Cosine check: the same direction gives similarity 1, perpendicular gives 0.
    check_row = conn.execute(
        "SELECT 1 - ('[1,0]'::vector <=> '[2,0]'::vector), 1 - ('[1,0]'::vector <=> '[0,1]'::vector)"
    ).fetchone()
    assert check_row is not None
    same, perpendicular = check_row
    print(
        f"Cosine similarity check: same direction {same:.2f}, perpendicular {perpendicular:.2f}"
    )


if __name__ == "__main__":
    main()
