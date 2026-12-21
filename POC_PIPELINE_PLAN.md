# POC pipeline plan

This plan describes the end to end proof of concept (POC) pipeline. The pipeline ingests documents, stores their embeddings in Postgres, retrieves documents for a question, generates an answer from only those documents, scores the result, and records every step so that errors can be analyzed in a UI. The POC uses the same setup that the full corpus will use, so that building the full version later means changing the data and the settings, not the code.

## Decisions

| Area | Decision |
|---|---|
| Vector database | Postgres 17 with the pgvector extension, run as a server on this machine |
| Vector size | 1,536 numbers per embedding |
| Search | Exact cosine similarity search, top 5 documents. No approximate index for now. |
| Document handling | Whole documents, one embedding each. No chunking for now. |
| Embedding model | OpenAI `text-embedding-3-large`, asking for 1,536 dimensions (assumption, please confirm) |
| Answer generation | An OpenAI chat model, set by a setting (assumption, please confirm the model name) |
| Answer judge | Anthropic, through the repo's existing evaluation script |
| Tracing | Braintrust, using the repo's `src/llm/tracing.py` helpers |
| Error handling | None for now. Retries and rate limit handling are added when they are needed. |
| UI | Streamlit, built last, for error analysis |
| Data | The POC dataset in `generated_data/sources_poc/` and `questions_poc.jsonl` (50 questions) |

The table name includes the settings that produced the vectors, for example `docs_openai3large_1536_whole`. A different model, vector size or chunking choice gets its own table, so vectors from different setups are never mixed.

## Out of scope for now

- Approximate search indexes such as HNSW
- Splitting documents into chunks
- Keyword search combined with vector search, and re-ranking
- Retry and rate limit handling
- Near match documents that confuse retrieval, and a held back question set
- Hosting the app publicly

## Accounts and keys

| Setting | Used for |
|---|---|
| `OPENAI_API_KEY` | Embeddings and answer generation |
| `LLM_PROVIDER=anthropic` and `LLM_API_KEY` | The repo's answer judge, which reads these two names |
| `BRAINTRUST_API_KEY` and `BRAINTRUST_PROJECT` | Tracing |
| `DATABASE_URL` | The Postgres connection |

The repo's own vector scripts read the OpenAI key from `LLM_API_KEY`. The new scripts read it from `OPENAI_API_KEY` instead, so the two keys do not clash. Keys go in a local `.env` file that stays out of git, and the repo gets a `.env.example` with the names and no values.

## Phase 1. Settings and database

1. Make `SOURCES_DIR` and `UUID_INDEX_PATH` in `src/paths.py` overridable by environment variables, with the current values as defaults.
2. Add the new packages to `requirements.txt` and install them in `.venv`. The packages are `psycopg`, `pgvector` and `streamlit`.
3. Run Postgres with pgvector in Docker through `docker-compose.yml` (the Homebrew pgvector does not support Postgres 17), on port 5433, with the database `enterprise_rag`.
4. Add a script that creates the extension and the table. Each row holds the document ID, a chunk number (always 0 for now), the source, the path, the title, the content, a JSON column for the remaining document fields, the model name, and the 1,536 number embedding. The primary key is the document ID plus the chunk number.

Done when the table exists and a test insert and a cosine query work.

## Phase 2. Ingestion

1. Add `src/scripts/poc/index_poc.py`. It reads documents from the folder in `SOURCES_DIR`, builds the text as the title, a blank line and the content, and embeds each document with the model above.
2. Documents longer than the model limit of 8,191 tokens are cut at the limit, and the script prints how many were cut.
3. The script sends documents to the embedding API in batches and inserts rows with an "ignore if already stored" rule, so a stopped run can be restarted.
4. A `--limit` option processes only the first few documents, for the smoke test.
5. Each batch is wrapped in a Braintrust span that records document IDs and counts. Ingestion uses an untraced OpenAI client, so the document text is not uploaded to Braintrust.

Done when all 5,075 POC documents are stored, the row count matches the manifest, and a repeat run adds nothing.

## Phase 3. Search and answer

1. Add `src/scripts/poc/rag.py` with one function that takes a question and returns the retrieved documents with their rank and similarity score, the generated answer, and the settings used. The UI and the scoring script both call this function, so neither one repeats the logic.
2. Retrieval embeds the question with the same model and size, and runs a cosine distance query for the top 5 rows.
3. The generation prompt tells the model to use only the retrieved documents and to say when the answer is not in them:

   > You answer questions using only the documents provided below. Do not use any other knowledge. If the documents do not contain the answer, reply that the answer is not in the provided documents. Do not guess. If the documents contain only part of the answer, give that part and say which part is missing. Do not mention document numbers or add citation markers inside the answer. After the answer, add a blank line and then the line 'Sources:' followed by one numbered line for each document you actually used. Copy the document's 'Source label' exactly, for example '1. Google Drive, example-file.json'. If you used no document, write 'Sources: none'.

4. Every call is one Braintrust trace with spans for the question embedding, the database search and the answer generation. The trace records the question, the retrieved document IDs, scores and titles, the prompt, the answer, and the settings.

5. The answer shown to the person asking ends with a numbered list of the documents it used, each as the source system and the file name, for example "1. Google Drive, example-file.json". The model writes this list itself, so the Braintrust Thread view shows it too. The code matches the file names in the list to the retrieved documents. The other retrieved documents are kept in the trace metadata and the run files. The scoring files use the answer text without the sources list.

Done when a free text question returns documents and an answer with its sources, and the trace appears in Braintrust.

## Phase 4. Scoring

1. Add `src/scripts/poc/run_poc_eval.py`. It runs every question in `questions_poc.jsonl` through the Phase 3 function.
2. Each run writes a folder `poc_runs/<run id>/` with these files.
   - `answers.jsonl`, in the repo format (`question_id`, `answer`, `document_ids`)
   - `retrieval.jsonl`, with the full ranked list, scores and expected documents for each question
   - `run_config.json`, with the model names, vector size, number of documents retrieved, prompt and time
   - `metrics.json`, with the scores below
3. The retrieval metrics are document recall (the share of expected documents found in the top 5), whether any expected document was found, and the rank of the first expected document. They are reported overall, by question type and by source.
4. For the Info Not Found questions, the script checks whether the answer says the information is not available.
5. Answer correctness and completeness come from the repo's `metrics_based_eval`, run with `LLM_PROVIDER=anthropic`. Its scores are added to `metrics.json` and logged to the matching Braintrust trace.

Done when one command runs all 50 questions and writes the run folder.

## Phase 5. Smoke test

Run Phases 2 to 4 with `--limit 3` before the full run. Check by hand that the stored rows, retrieved documents, answers and scores look right for those three questions, and review the result together before running all 50.

## Phase 6. Error analysis UI, built last

Add `src/scripts/poc/app.py`, a Streamlit app that reads a run folder. The data matches what is logged to Braintrust, so the UI shows the same information as the traces.

- A run selector, and a table of all questions with filters for question type, source, retrieval hit or miss, and correct or incorrect.
- A detail view for each question showing the question, the expected answer and the actual answer, the answer facts the judge checked, the expected documents next to the retrieved documents with rank, score and a hit or miss mark, and the judge verdict.
- A link to the Braintrust trace for each question, when tracing is on.
- A box for a free text question, which calls the Phase 3 function.

Open decision. The UI can read the local run folder or fetch traces from Braintrust. The plan starts with the local folder, because it works without extra setup, and adds a Braintrust loader later if it is useful. The Braintrust interface for reading logs needs to be checked at that point.

## Work breakdown

Each part is a new branch and a pull request that you review and merge.

1. Settings, database and ingestion (Phases 1 and 2)
2. Search, answer, tracing and scoring (Phases 3, 4 and 5)
3. The UI (Phase 6)

## Open items

- Confirm OpenAI for embeddings and generation, and the generation model name.
- Create the Braintrust account, project and key.
- Confirm that the local run folder is acceptable as the first data source for the UI.
