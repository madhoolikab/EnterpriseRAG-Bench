# Project notes

These notes record how this copy of the repo is set up and what has been decided so far. Update them whenever a decision or a setup step changes, so that anyone starting a new session can read one file and continue.

## Git workflow

Every change goes to git through a new branch and a pull request against `main` on the fork `madhoolikab/EnterpriseRAG-Bench`. Nobody commits directly to `main`. The repo owner reviews and merges each pull request.

## Goal

We are building an end to end RAG pipeline on this dataset. The pipeline embeds whole documents with OpenAI `text-embedding-3-large` (1,536 numbers), stores them in Postgres with pgvector, retrieves the top 10 documents with hybrid search (exact cosine similarity merged with a BM25 keyword search by Reciprocal Rank Fusion), and answers questions with an OpenAI chat model (`gpt-5.4`) from only those documents. The answers are scored with the repo's Anthropic judge, and every question is traced in Braintrust. We test it on the POC subset first, and we run it on the full corpus only after the pipeline works. The full plan is in `POC_PIPELINE_PLAN.md`.

## Python environment

The project uses a virtual environment in `.venv`, created with Python 3.11. The system `python3` on this machine is version 3.9, which is too old because the repo needs 3.10 or newer.

Activate it from the repo folder before running anything.

```bash
source .venv/bin/activate
```

To recreate it on another machine, run the following commands.

```bash
python3.11 -m venv .venv
```

```bash
.venv/bin/python -m pip install -r requirements.txt
```

The folder `.venv/` is listed in `.gitignore`, so it is not pushed to git. The Gemini package (`google-genai`) is not installed, because the POC uses OpenAI embeddings.

## Where the data is

The full corpus is in `generated_data/sources/`, with about 512,000 JSON files. The file `generated_data/uuid_index.json` maps each document ID to its path inside that folder. Neither one should be changed.

The files `questions.jsonl` (500 questions) and `extra_questions.jsonl` (100 metadata questions) hold the evaluation questions. Each question lists its answer documents in `expected_doc_ids`. High Level and Info Not Found questions have no answer documents.

## The POC dataset

The proof of concept (POC) dataset is a small copy of the corpus that is used for testing. It is committed to git on purpose.

| Path | Contents |
|---|---|
| `generated_data/sources_poc/` | 5,075 documents (about 29 MB), using the same relative paths as `sources/` |
| `questions_poc.jsonl` | 50 selected questions |
| `generated_data/uuid_index_poc.json` | Document ID to path lookup for the POC only |
| `generated_data/poc_manifest.json` | Every POC document, its source, and whether it is an answer or noise document |

The POC has 75 answer documents and 5,000 random noise documents. The noise follows the source mix of the full corpus, for example 2,788 Slack documents and 1,186 Gmail documents. All nine sources have at least two answer documents.

The 50 questions are 17 Basic, 12 Semantic, 4 Intra document reasoning, 4 Project related, 3 Constrained, 2 Conflicting info, 2 Completeness, 2 Miscellaneous and 4 Info Not Found. High Level questions are left out because they have no answer documents.

We did not add documents that closely resemble the answer documents, because the POC only has to prove that the pipeline works. Scores from the POC say nothing about retrieval quality. Add confusing near matches later, when we start measuring and improving quality.

To rebuild the POC data, run the following command. It refuses to overwrite existing output unless `--force` is added, and the seed is fixed so the result is the same each time.

```bash
python -m src.scripts.poc.build_poc_dataset --force
```

## Rules for POC runs

A POC run must read `sources_poc/` and `uuid_index_poc.json`. It must never write to `generated_data/uuid_index.json`. The helper in `src/utils/document_index.py` rebuilds the index file whenever an ID is missing, and if it is pointed at the POC folder it would replace the full index with a much smaller one.

The folder paths are set in `src/paths.py` as `SOURCES_DIR` and `UUID_INDEX_PATH`. Both can be overridden by environment variables of the same names, so a POC run sets both in `.env` and a full run sets neither.

## Existing scripts

The script `src/scripts/answer_generation/index_document_vectors.py` splits documents into 512 token chunks with 10% overlap, embeds them with OpenAI `text-embedding-3-large`, and stores them in Qdrant. The script `vector_retrieval.py` searches those vectors and has an LLM write the answers. Both read the full corpus, and neither uses Gemini yet.

## Cost estimates for the full corpus

The text of all documents comes to about 605 million tokens, counted with an OpenAI tokenizer, so the Gemini count will differ a little. With `gemini-embedding-001` ($0.15 per million tokens) a single pass costs about $91, and with `gemini-embedding-2` ($0.20 per million tokens) it costs about $121. The Batch API takes 50% off. Slack threads average about 840 tokens and the longest is about 4,100, so every thread fits in `gemini-embedding-2` (8,192 tokens) without splitting.

## Leaderboard

To submit to the leaderboard, email joachim@onyx.app. Open source systems must include a guide for reproducing the results, and closed source systems must provide a sandbox or URL for verification. The benchmark data should not be used for training.

## Decisions made

The vector database is Postgres with pgvector, using 1,536 number embeddings, exact cosine search merged with BM25 keyword search (Reciprocal Rank Fusion) and the top 10 documents. Documents are embedded whole, with no chunking. Approximate indexes and error handling are postponed. Tracing uses Braintrust, and the answer judge uses Anthropic. The error analysis UI is a local FastAPI server with one HTML page.

## Current status

Phases 1 to 5 of `POC_PIPELINE_PLAN.md` are done in code. Postgres runs in Docker and holds all 5,075 POC documents in the table `docs_openai3large_1536_whole`. Three smoke runs with 3 questions each (Dec 20) all had a retrieval recall of 1.0.

The first larger run, `poc_runs/20261222-111403-ten`, used 10 Basic questions. Retrieval recall and hit rate were 0.70 and the mean reciprocal rank was 0.625, so 3 of the 10 questions missed their expected document. The judge gave 70% correctness and 61% completeness, with 4.3 extra invalid documents per question. The run folders in `poc_runs/` stay on this machine and are ignored by git.

The judge needed one small fix in `src/llm/anthropic_llm.py`: it no longer forces `temperature = 1` when extended thinking is on.

The correctness and fact check judges now use Claude Haiku 5.5 with thinking off when `LLM_PROVIDER=anthropic` (set `JUDGE_MODEL_NAME` to use another model, also with thinking off). On the 10 question run it gave the same verdicts as Sonnet and the same completeness (61%), with 924 output tokens for 41 calls instead of thousands. Haiku 5.5 thinks by default when no thinking setting is sent, so the code sends `thinking: disabled` for it. The document consensus step still uses `LLM_MODEL_NAME`.

The error analysis UI (Phase 6) is built. It reads the run folders in `poc_runs/`, shows each question with its answer, expected documents and retrieved documents, and saves notes per run. It also shows the run metrics (from `metrics.json` and `judge_results.json`) in a bar at the top, and the judge verdict, reasoning and scores for each question. A run that has not been judged shows only the retrieval metrics.

## Next steps

1. Look at why 3 of the 10 questions missed their expected document.
2. Run all 50 questions with `run_poc_eval`, then score them with the judge.
3. Consider logging the similarity of missed expected documents during the run.
4. Confirm the open item in the plan, which is the generation model name.

## Running the POC pipeline

Postgres with pgvector runs in Docker (`docker-compose.yml`), on port 5433 of this machine only. Port 5432 is used by the Homebrew Postgres 17, which does not have pgvector. Copy `.env.example` to `.env` and fill in the keys. The file `.env` is ignored by git.

Start the database and create the table.

```bash
docker compose up -d
```

```bash
python -m src.scripts.poc.setup_db
```

Smoke test with the answer documents of the first 3 questions plus 20 other documents, then run those 3 questions.

```bash
python -m src.scripts.poc.index_poc --for-questions 3 --extra-docs 20
```

```bash
python -m src.scripts.poc.run_poc_eval --limit 3
```

Ask a single question and see the answer with the sources it used, listed as the source system and file name.

```bash
python -m src.scripts.poc.ask "your question"
```

Full POC run. The ingestion skips documents that are already stored, so it continues from the smoke test.

```bash
python -m src.scripts.poc.index_poc
```

```bash
python -m src.scripts.poc.run_poc_eval
```

Each run writes a folder under `poc_runs/` with the answers, the ranked documents, the settings and the retrieval metrics. Answer correctness is scored afterwards with the repo's judge, using the command in the header of `src/scripts/poc/run_poc_eval.py`. The judge saves each answer fact's own verdict and the judge's reply under `fact_results` in `judge_results.json`. The UI does not show them yet.

Search settings are `POC_SEARCH_MODE` (`hybrid` or `dense`), `POC_TOP_K` (10), `POC_RRF_K` (60) and `POC_CANDIDATE_DEPTH` (50). The flags `--search-mode`, `--top-k` and `--rrf-k` on `run_poc_eval` override them for one run, so the baseline is `--search-mode dense --top-k 5`. The keyword index is built in memory from the table at start, and the search scores every document for every question, which suits the POC and not the full corpus. Runs stop with a message when the table has more than `POC_MAX_DOCUMENTS` documents (10,000 by default). Every retrieved document records its `dense_rank`, `keyword_rank` and `fused_score`. Each run also saves `all_scores.json` (cosine similarity) and `all_keyword_scores.json` (BM25 score) for every document, so other fusion settings can be replayed offline without new model calls.

## Error analysis UI

The UI shows one question at a time from a run folder. It needs no Braintrust account. Showing the similarity of an expected document that was not retrieved needs the Postgres container and `OPENAI_API_KEY`.

```bash
.venv/bin/python -m src.scripts.poc.app
```

Use the project's `.venv` as shown, because the system `python` on this machine is version 3.9 and does not have the packages. Open `http://127.0.0.1:8000`. Use the up and down arrow keys, or j and k, to move between questions, and Esc to leave the notes box. The button in the top right switches between light and dark mode. The page starts in your system's mode and remembers your choice. Notes are saved to `notes.json` in the run folder. Add `--run <run id>` to open a specific run, and `--port` to change the port.

## Tracing

Braintrust tracing turns on when `BRAINTRUST_API_KEY` and `BRAINTRUST_PROJECT` are both set. Every question is one trace with steps for embedding the question, the search and the answer, and the trace holds the question, expected answer, retrieved documents and retrieval scores. Ingestion is traced only with document IDs and counts.

The answer judge (`metrics_based_eval`) is traced too. Each judged question is one `judge_question` trace with the question, gold answer, candidate answer, the verdict and scores (`correct`, `completeness`, `document_recall`). Under it are one `correctness_judge` step and one `fact_check` step per answer fact, each with its prompt, the model's answer, the model and the token counts. Document texts are not uploaded. The document consensus step is not traced. The ingestion uses an untraced OpenAI client, so the text of the documents is not uploaded to Braintrust.
