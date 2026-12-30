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

Status as of 2026-12-30. All pull requests so far are merged, and the latest is pull request 11. The code for the POC pipeline, the error analysis UI, hybrid search, the judge tracing and the cost script is all on `main`. Postgres runs in Docker (`docker compose up -d`, port 5433) and holds all 5,075 POC documents in the table `docs_openai3large_1536_whole`. Docker was not running when the last session ended, so start it before the next run.

The answer judge uses Claude Haiku 5.5 with thinking off when `LLM_PROVIDER=anthropic` (set `JUDGE_MODEL_NAME` to use another model, also with thinking off). On the 10 question run it gave the same verdicts as Sonnet 4.6 and the same completeness (61%), with 924 output tokens for 41 calls. Haiku 5.5 thinks by default when no thinking setting is sent, so the code sends `thinking: disabled` for it. The document consensus step still uses `LLM_MODEL_NAME`, and we do not run it. All judge runs below used `--no-correction`.

```bash
LLM_PROVIDER=anthropic .venv/bin/python -m src.scripts.answer_evaluation.metrics_based_eval \
    --answers-file poc_runs/<run id>/answers.jsonl --questions-file questions_poc.jsonl \
    --results-file poc_runs/<run id>/judge_results.json \
    --updated-questions-file poc_runs/<run id>/questions_updated.jsonl --no-correction
```

The Anthropic and Braintrust keys in `.env` expired once during the last session. If a run fails with a 401 error, renew the key.

## Results so far

Both runs use the 50 POC questions and the same judge. The run folders are in `poc_runs/` on the owner's machine and are not in git.

| Measure | Baseline `20261224-181746-baseline50` (dense, top 5) | Hybrid `20261227-231938-hybrid10` (top 10) |
|---|---|---|
| Hit rate (46 questions with expected documents) | 78% | 96% |
| Mean recall | 0.71 | 0.92 |
| Mean reciprocal rank | 0.71 | 0.89 |
| Correctness | 66% | 84% |
| Completeness | 67.1% | 78.6% |
| Combined score | 60.2 | 70.9 |
| Extra (non required) documents per question | 3.98 | 8.63 |
| gpt-5.4 cost for the run | $0.91 | $1.85 |

By question type, the number of correct answers went from 14 to 17 of 17 for Basic, 5 to 8 of 12 for Semantic, 3 to 4 of 4 for Intra document, 2 to 3 of 3 for Constrained, 1 to 2 of 4 for Project related. Completeness (1 of 2), Conflicting info (1 of 2), Miscellaneous (2 of 2) and Info Not Found (4 of 4) did not change.

The 8 answers still judged wrong in the hybrid run are qst_0187 and qst_0298 (semantic, no expected document in the top 10), qst_0189 (semantic, got worse than the baseline although its documents were retrieved both times), qst_0224 (semantic, documents retrieved, completeness 50%), qst_0362 (project related, 7 of 9 documents), qst_0368 (project related, both documents retrieved, the judge was strict), qst_0430 (conflicting info, 1 of 2 documents) and qst_0447 (completeness, 5 of 6 documents).

The leaderboard score called Overall Score is the average of correctness (0 or 1) times completeness for each question. This is the same as our combined score. The first place system (codos.ai) has 98.36 overall, 99.2 correctness, 98.54 completeness, 98.12 recall and 0.87 extra documents. The tenth place system has 90.91, 92.4, 94.37, 93.13 and 0.24. The last place (29th) has 70.31. Our 70.89 would sit between 28th (71.9) and 29th. This is only a rough comparison, because the leaderboard uses all 500 questions and our 50 include no High Level questions.

## Findings so far

1. **Document counts.** Of the 470 benchmark questions that have expected documents, 377 need 1 document, 42 need 2, 25 need 3 to 5, and 26 need 6 or more (up to 10). Wording of the question does not reliably tell how many are needed, so a fixed top 10 is the practical choice.
2. **Semantic questions** are paraphrased on purpose, so they have longer text and fewer shared words with the answer document. Dense search put the expected document outside the top 5 for 6 of 12 of them. Causes seen: very paraphrased wording, one vector per long document blurring the detail, and Slack threads or lookalike emails taking the top places. A keyword search did well on the same questions.
3. **Keyword search alone** found an expected document for 93.5% of the 46 questions at top 5, against 78% for dense. Hybrid at top 10 reached 96%.
4. **Fusion settings were replayed and are settled.** On 2026-12-30 we replayed 14 settings on the saved scores of the hybrid run, with no model calls. The current setting (constant 60, dense and keyword weights 1 and 1, 50 documents per list) was as good as any. A smaller constant (5, 10, 20), a dense weight of 2, a keyword weight of 2, guaranteed top slots, and depths of 20 and 100 each gave at most a small gain on one measure and a loss on another, within one or two of the 46 questions. The replay of the current setting reproduced the saved retrieval for all 50 questions. Decision: no more tuning of the fusion parameters. The script was not kept in the repo, and the saved score files let anyone redo it.
5. **Source types.** Jira and Linear documents were found most often. Confluence did worst for its size, with 8 of 22 documents at rank 1. Both Fireflies documents ranked beyond 100 by dense search.
6. **Judge.** The judge sees only the gold answer, so it can call accurate extra detail unsupported (qst_0368 is an example, where the extra detail was in the retrieved Jira ticket). It was not strict about a correct short answer when only part of the expected documents were retrieved (qst_0438, where the summary document held the answer).
7. **Extra documents.** The count of 8.63 per question is too high, because we skip the consensus step that marks non required documents as valid. The real gap to the leaderboard is smaller, but still large. The cause is that we send 10 documents and need about 1 to 2.
8. **Abstain rate.** The `abstained` metric in `metrics.json` only looks for the exact phrase "not in the provided documents", so it counted two reworded refusals as misses (3 of 4 became 2 of 4). The judge marked all 4 Info Not Found answers correct in both runs.
9. **Cost.** gpt-5.4 costs $2.50 per million input tokens, $0.25 cached and $15 output, and `text-embedding-3-large` costs $0.13 (OpenAI model pages, checked 2026-12-28). The cost doubled in the hybrid run because top 10 sends twice the document text, about 1,400 tokens per document. Judge calls with Haiku 5.5 cost $0.10 input and $0.50 output per million tokens, about 6 cents for all 569 judge calls so far.
10. **Keyword libraries.** The BM25 code in `src/scripts/poc/keyword.py` is our own. On the 46 questions it matched `rank_bm25` and `bm25s` within one question. `bm25s` is the fastest, and `rank_bm25` is the slowest. None of the in-process libraries suits the full corpus.
11. **First 5 versus first 10 documents.** With the current hybrid setting, only the first 5 of the 10 documents already give a hit rate of 95.7% and a recall of 0.912, against 95.7% and 0.923 for all 10. The second 5 add little recall, except for the few questions that need 6 or more documents, which top 5 cannot reach. Half the documents would halve the answer cost (about $0.9 instead of $1.85 per 50 questions). How the answers would change is not known without a real run.

## Open decisions

1. **Keyword search for the full corpus.** The in-memory BM25 works for the POC only. Options found:
   - A BM25 extension inside Postgres: `pg_textsearch` (TigerData, version 1.0 from March 2026, Postgres license, has a hybrid search example with pgvector, reportedly must be loaded at server start so it needs a custom image, and its Postgres 17 support is not checked), or `pg_search` (ParadeDB, built on Tantivy, more mature, reportedly AGPL license). The built in `ts_rank` is not real BM25.
   - A search engine next to Postgres, such as Elasticsearch or OpenSearch, which have BM25, vector search and rank fusion built in, but add a second system to keep in sync.
   - A vector database with sparse vectors, such as Qdrant. The benchmark's own reference code uses Qdrant.
   - The recommendation was a Postgres BM25 extension, behind one function that returns a ranked list so the backend can change. Keep the rank fusion in our own code. Keep the in-memory version as a reference for tests, and check that the Postgres version gives the same hit rate on the 46 questions. Not decided yet.
2. **Link judge traces to answer traces in Braintrust.** Plan: `run_poc_eval` saves each question's trace reference in `retrieval.jsonl`, the judge starts its `judge_question` span under that trace and records the run id in the metadata. Then the cost script can include the judge cost for each run. It touches `run_poc_eval.py` and `metrics_based_eval.py`. Pull request 10 is merged now, so this can be its own pull request. Not started.
3. **Abstain metric.** Loosen the phrase match, or use the judge verdict for Info Not Found questions. Not decided.
4. **What to try next to improve correctness and cut extra documents.** See the next steps. The order is a recommendation, not a decision. The fusion parameters are settled and need no more tuning.
5. **Show the per fact judge verdicts in the UI.** The verdicts are saved in `judge_results.json` as `fact_results`. The owner will ask for the UI change when wanted.
6. **`RETRIEVAL_ACTION_ITEMS.md`** is an older action list that is untracked and out of date, because it was written before hybrid search. Decide whether to update it or delete it. It is not in git.

## Next steps

1. Read the 8 wrong answers listed above, and the qst_0189 regression, and sort each into retrieval, generation or judge strictness.
2. Add a reranker over the top 20 to 30 documents, to bring the extra documents down and lower the answer cost. Its own cost is not priced yet. The first 5 documents already hold most of the recall (finding 11), so a reranker that picks a better 5 to 10 is the main route to fewer extra documents.
3. Fix the abstain metric (decision 3) and link the judge traces (decision 2).
4. Plan the full corpus run. It needs the keyword backend (decision 1), an index for the dense search instead of the exact scan, and logging of only the top few hundred ranks per question instead of every document (the saved score files would be many gigabytes at 512,000 documents). Runs stop on a table of more than 10,000 documents (`POC_MAX_DOCUMENTS`) until this is done.
5. Try section level embeddings (chunking) only if long documents are still missed after the steps above. A quick probe suggested a section can beat the whole document for 5 of 6 semantic misses, but it was one sided. A real test needs the whole POC corpus chunked, about $1 in embeddings.
6. Not planned: more tuning of the fusion parameters (done, see finding 4), a score cutoff (the analysis found no safe threshold), a metadata boost (project related questions already find their documents), repeating the judge three times, and the document consensus scoring.

## Working agreements

1. Every change goes through a new branch and a pull request. Do not stack a branch on another open pull request.
2. Before any paid run, show the estimated cost. After it, show the actual cost. Use `python -m src.scripts.poc.run_cost`, which reads Braintrust's own cost figure. Compare runs by passing their run ids, or estimate a planned run with `--estimate --questions 50 --top-k 10 --reference-run <run id>`. The estimate was 3% under the actual cost in a test.
3. Do not use the Batch API for POC runs. When a full run of the 500 questions is planned, remind the owner that batching gives 50% off.
4. Keep answers short. Check prices and facts instead of assuming them.
5. Run folders in `poc_runs/` stay on the machine and are not committed.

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

Show what runs cost, side by side, from the numbers Braintrust recorded.

```bash
.venv/bin/python -m src.scripts.poc.run_cost 20261224-181746-baseline50 20261227-231938-hybrid10
```

## Error analysis UI

The UI shows one question at a time from a run folder. It needs no Braintrust account. Showing the similarity of an expected document that was not retrieved needs the Postgres container and `OPENAI_API_KEY`.

```bash
.venv/bin/python -m src.scripts.poc.app
```

Use the project's `.venv` as shown, because the system `python` on this machine is version 3.9 and does not have the packages. Open `http://127.0.0.1:8000`. Use the up and down arrow keys, or j and k, to move between questions, and Esc to leave the notes box. The button in the top right switches between light and dark mode. The page starts in your system's mode and remembers your choice. Notes are saved to `notes.json` in the run folder. Add `--run <run id>` to open a specific run, and `--port` to change the port.

## Tracing

Braintrust tracing turns on when `BRAINTRUST_API_KEY` and `BRAINTRUST_PROJECT` are both set. Every question is one trace with steps for embedding the question, the search and the answer, and the trace holds the question, expected answer, retrieved documents and retrieval scores. Ingestion is traced only with document IDs and counts.

The answer judge (`metrics_based_eval`) is traced too. Each judged question is one `judge_question` trace with the question, gold answer, candidate answer, the verdict and scores (`correct`, `completeness`, `document_recall`). Under it are one `correctness_judge` step and one `fact_check` step per answer fact, each with its prompt, the model's answer, the model and the token counts. Document texts are not uploaded. The document consensus step is not traced. The ingestion uses an untraced OpenAI client, so the text of the documents is not uploaded to Braintrust.
