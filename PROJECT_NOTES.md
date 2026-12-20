# Project notes

These notes record how this copy of the repo is set up and what has been decided so far. Update them whenever a decision or a setup step changes, so that anyone starting a new session can read one file and continue.

## Git workflow

Every change goes to git through a new branch and a pull request against `main` on the fork `madhoolikab/EnterpriseRAG-Bench`. Nobody commits directly to `main`. The repo owner reviews and merges each pull request.

## Goal

We are building an end to end RAG pipeline on this dataset. The pipeline ingests documents, splits them into chunks, creates embeddings with a Gemini embedding model, stores them in a vector database, and answers questions using the retrieved text. We test it on a small subset first, and we run it on the full corpus only after the pipeline works.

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

The folder `.venv/` is listed in `.gitignore`, so it is not pushed to git. The Gemini package (`google-genai`) is not installed yet.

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

The folder paths are fixed in `src/paths.py` as `SOURCES_DIR` and `UUID_INDEX_PATH`. The plan is to let environment variables override them, so that a POC run sets both and a full run sets neither. This change has not been made yet.

## Existing scripts

The script `src/scripts/answer_generation/index_document_vectors.py` splits documents into 512 token chunks with 10% overlap, embeds them with OpenAI `text-embedding-3-large`, and stores them in Qdrant. The script `vector_retrieval.py` searches those vectors and has an LLM write the answers. Both read the full corpus, and neither uses Gemini yet.

## Cost estimates for the full corpus

The text of all documents comes to about 605 million tokens, counted with an OpenAI tokenizer, so the Gemini count will differ a little. With `gemini-embedding-001` ($0.15 per million tokens) a single pass costs about $91, and with `gemini-embedding-2` ($0.20 per million tokens) it costs about $121. The Batch API takes 50% off. Slack threads average about 840 tokens and the longest is about 4,100, so every thread fits in `gemini-embedding-2` (8,192 tokens) without splitting.

## Leaderboard

To submit to the leaderboard, email joachim@onyx.app. Open source systems must include a guide for reproducing the results, and closed source systems must provide a sandbox or URL for verification. The benchmark data should not be used for training.

## Next steps

1. Make `SOURCES_DIR` and `UUID_INDEX_PATH` overridable through environment variables.
2. Install `google-genai` and adapt the indexing script to use Gemini embeddings and the POC folder.
3. Decide how to run Qdrant, either as a server on `localhost:6333` or inside the Python program.
4. Run the 50 POC questions through the pipeline and score them with `src/scripts/answer_evaluation/metrics_based_eval.py`.
