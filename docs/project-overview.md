# FakeNewsNLP Project Overview

## What this project does

`FakeNewsNLP` is an English fake-news NLP workspace with 2 connected layers:

1. A data and retrieval pipeline under `src/fakenews_nlp/`
2. A small baseline BERT training workspace under `modeling/`

At the moment, the repository covers 5 main jobs:

1. Download and normalize multiple datasets:
   - `ISOT`
   - `LIAR`
   - `FakeNewsNet`
2. Build cleaned train/val/test data for binary article classification.
3. Build a RAG-style corpus (`documents` and `chunks`) from the processed data.
4. Build and query a retriever that supports:
   - `BM25`
   - `FAISS`
   - `Hybrid`
5. Fine-tune and run inference for a baseline `bert-base-uncased` classifier on the processed binary article splits.

This is still not a full productized fake-news platform. The code is mainly organized around:

- data preparation
- corpus building
- tokenization
- retrieval/indexing
- a small FastAPI retrieval API
- a separate baseline modeling workspace

## High-level architecture

```mermaid
flowchart TD
    A["configs/pipeline.yaml"] --> B["CLI: fakenews_nlp.cli"]

    B --> C["prepare-data"]
    C --> C1["Download ISOT / LIAR / FakeNewsNet"]
    C1 --> C2["Clean text, map labels, dedupe, split train/val/test"]
    C2 --> C3["data/processed/all_datasets/all.parquet"]
    C2 --> C4["data/processed/combined_binary/{train,val,test}.parquet"]

    B --> D["build-rag"]
    C3 --> D
    D --> D1["Build document text per row"]
    D1 --> D2["Chunk text with overlap"]
    D2 --> D3["data/rag/documents.jsonl"]
    D2 --> D4["data/rag/chunks.jsonl"]

    B --> E["tokenize"]
    C4 --> E1["Classifier tokenization"]
    D4 --> E2["Retriever corpus tokenization"]
    C3 --> E3["Retriever query tokenization"]
    E1 --> E4["artifacts/tokenized/classifier/*.parquet"]
    E2 --> E5["artifacts/tokenized/retriever/corpus.parquet"]
    E3 --> E6["artifacts/tokenized/retriever/queries.parquet"]

    B --> F["build-retriever"]
    D4 --> F
    F --> F1["metadata.parquet"]
    F --> F2["bm25.pkl"]
    F --> F3["faiss.index"]
    F --> F4["manifest.json"]

    F1 --> G["RetrieverStore"]
    F2 --> G
    F3 --> G
    G --> H["FastAPI /retrieve"]
    G --> I["CLI query-retriever"]

    J["modeling/config.yaml"] --> K["CLI: modeling.cli"]
    C4 --> K
    K --> L["train-baseline"]
    L --> M["artifacts/modeling/runs/baseline_bert/best_model"]
    M --> N["predict-baseline"]
```

## How the code is organized

### Main pipeline entry points

- `src/fakenews_nlp/cli.py`
  - Main command-line entrypoint.
  - Supports:
    - `prepare-data`
    - `build-rag`
    - `tokenize`
    - `build-retriever`
    - `query-retriever`
    - `run-all`

- `src/fakenews_nlp/api/app.py`
  - FastAPI app for retrieval.
  - Main endpoints:
    - `GET /`
    - `GET /health`
    - `GET /backends`
    - `POST /retrieve`

### Modeling entry points

- `modeling/cli.py`
  - Separate command-line entrypoint for the baseline classifier.
  - Supports:
    - `train-baseline`
    - `predict-baseline`

- `run_pipeline_and_modeling_colab.ipynb`
  - Colab notebook that runs the same 2-step flow used locally:
    - `python -m fakenews_nlp.cli run-all --config configs/pipeline.yaml`
    - `python -m modeling.cli train-baseline`
    - `python -m modeling.cli predict-baseline --text "..."`

### Shared utilities

- `src/fakenews_nlp/common/text.py`
  - Text cleaning
  - Title/text joining with `[SEP]`
  - LIAR label mapping to binary classes
  - Query text creation for retriever tokenization

- `src/fakenews_nlp/common/utils.py`
  - Config loading from YAML
  - Directory creation
  - Download helpers
  - ZIP extraction
  - Stable ID hashing
  - JSONL read/write
  - Word-based chunking with overlap

- `modeling/common.py`
  - YAML loading
  - Parquet loading with Git LFS pointer checks
  - Shared text-building helpers for the modeling layer
  - Seed and device utilities

## Data preparation

- `src/fakenews_nlp/data/datasets.py`
  - Downloads and standardizes each dataset into one schema
  - Builds:
    - dataset-specific processed files
    - combined binary train/val/test splits
    - all-datasets parquet

Important behavior:

- `ISOT`
  - Uses article title + text
  - Maps `True.csv` to `real` / `0`
  - Maps `Fake.csv` to `fake` / `1`

- `LIAR`
  - Treated as `claim_veracity`
  - Converts multi-class labels into binary labels via `liar_to_binary()`
  - Current config sets `half_true_policy: drop`, so `half-true` rows are excluded from binary outputs

- `FakeNewsNet`
  - Uses metadata CSVs
  - Adds `source_name` such as `politifact` or `gossipcop`
  - Article crawling exists in code but is disabled by default in `configs/pipeline.yaml`

Binary classifier splits are created only from rows where:

- `task_type == article_binary`
- text length passes `min_text_chars`
- duplicates are removed if `dedupe_on_combined_text` is enabled

That means `LIAR` contributes to the all-datasets table and RAG corpus, but not to the `combined_binary` classifier splits used by the baseline BERT model.

## RAG corpus building

- `src/fakenews_nlp/data/rag.py`
  - Reads `data/processed/all_datasets/all.parquet`
  - Converts each row into a document
  - Splits each document into overlapping word chunks

Document construction differs by task:

- `article_binary`
  - Uses `title + text`
- `claim_veracity`
  - Formats a richer text block:
    - `Claim: ...`
    - `Speaker: ...`
    - `Subject: ...`
    - `Context: ...`

Outputs:

- `data/rag/documents.jsonl`
- `data/rag/chunks.jsonl`

## Tokenization layer

- `src/fakenews_nlp/data/tokenization.py`

Two tokenization targets exist:

1. Classifier tokenization
   - input: `data/processed/combined_binary/{train,val,test}.parquet`
   - tokenizer: `bert-base-uncased`
   - output: `artifacts/tokenized/classifier/*.parquet`

2. Retriever tokenization
   - corpus input: `data/rag/chunks.jsonl`
   - query input: `data/processed/all_datasets/all.parquet`
   - tokenizer: `sentence-transformers/all-MiniLM-L6-v2`
   - output:
     - `artifacts/tokenized/retriever/corpus.parquet`
     - `artifacts/tokenized/retriever/queries.parquet`

This layer prepares tokenized features. The actual baseline classifier training happens in `modeling/train.py`, not in `src/fakenews_nlp/data/tokenization.py`.

## Retrieval and indexing

- `src/fakenews_nlp/retrieval/store.py`

This is the main retrieval implementation.

It does 3 things:

1. Build BM25 index from chunk text
2. Build FAISS dense index from sentence embeddings
3. Query and merge results at document level

Index build artifacts:

- `artifacts/retriever_index/metadata.parquet`
- `artifacts/retriever_index/bm25.pkl`
- `artifacts/retriever_index/faiss.index`
- `artifacts/retriever_index/manifest.json`

Retrieval logic:

- `bm25`
  - Cleans and tokenizes the query
  - Scores all chunks with `BM25Okapi`

- `faiss`
  - Encodes query using `SentenceTransformer`
  - Searches dense vectors in `faiss.index`

- `hybrid`
  - Runs both BM25 and FAISS
  - Aggregates chunk hits to document hits
  - Combines rankings with Reciprocal Rank Fusion using `rrf_k = 60`

Returned results are document-level payloads, not raw chunk rows. Each result keeps:

- `doc_id`
- `title`
- `source_name`
- `score`
- `best_chunk_text`
- `label_text`
- `url`

## Baseline modeling workspace

- `modeling/datasets.py`
  - Reads `data/processed/combined_binary/*.parquet`
  - Builds simple `{example_id, text, label}` records

- `modeling/train.py`
  - Loads `bert-base-uncased`
  - Fine-tunes `AutoModelForSequenceClassification(num_labels=2)`
  - Evaluates on validation and test splits
  - Saves:
    - `artifacts/modeling/runs/baseline_bert/best_model/`
    - `artifacts/modeling/runs/baseline_bert/metrics.json`

- `modeling/infer.py`
  - Loads the saved model and tokenizer
  - Runs single-text inference
  - Returns label id, label name, and class probabilities

The modeling workspace uses:

- `0 = real`
- `1 = fake`

and trains only on the article-binary splits produced by the main pipeline.

## Config-driven behavior

Main runtime settings live in:

- `configs/pipeline.yaml`
- `modeling/config.yaml`

Important pipeline config sections:

- `paths`
- `datasets`
- `preprocessing`
- `rag`
- `retrieval`
- `models`

Important modeling config sections:

- `data`
- `training`
- `baseline`

Current notable defaults:

- classifier tokenizer: `bert-base-uncased`
- baseline model: `bert-base-uncased`
- retriever embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- default retrieval backend: `hybrid`
- FAISS metric: `inner_product`
- chunk size: `160` words
- chunk overlap: `30` words

## End-to-end pipeline in plain language

1. `prepare-data`
   - Download source datasets
   - Normalize fields into a shared schema
   - Clean text and map labels
   - Build train/val/test parquet files for article-binary classification
   - Save one combined parquet for all datasets

2. `build-rag`
   - Read the combined processed dataset
   - Convert each record into a retrieval document
   - Split each document into overlapping chunks
   - Save JSONL files for documents and chunks

3. `tokenize`
   - Tokenize classifier inputs
   - Tokenize retriever corpus and query texts

4. `build-retriever`
   - Read chunk corpus
   - Save chunk metadata
   - Build BM25 and/or FAISS indices

5. `train-baseline`
   - Read `data/processed/combined_binary/{train,val,test}.parquet`
   - Build article text from `combined_text` or cleaned title/text
   - Fine-tune baseline BERT
   - Save `best_model` and `metrics.json`

6. `predict-baseline`
   - Load the trained baseline model
   - Run one-text fake/real inference

7. `query-retriever` or API `/retrieve`
   - Accept a query or claim
   - Search the chunk index
   - Merge chunk hits into top-k document results

## Current artifact note

In the current repository state, several large files are Git LFS pointers rather than the real artifacts, including:

- `data/processed/all_datasets/all.parquet`
- `data/rag/documents.jsonl`
- `data/rag/chunks.jsonl`

The code expects real files at runtime. Anyone cloning the repo must either:

- pull Git LFS objects correctly, or
- regenerate these artifacts locally with the pipeline commands

The committed retriever manifest shows a previously built index with:

- `192,418` chunks
- both `bm25` and `faiss` backends
- embedding dimension `384`

which matches the chosen MiniLM sentence-transformer model.

## Typical commands

Pipeline:

```bash
PYTHONPATH=src python -m fakenews_nlp.cli run-all --config configs/pipeline.yaml
PYTHONPATH=src python -m fakenews_nlp.cli build-retriever --config configs/pipeline.yaml --backend all
PYTHONPATH=src python -m fakenews_nlp.cli query-retriever --config configs/pipeline.yaml --query "climate change is a hoax" --backend hybrid --top-k 3
```

Modeling:

```bash
python -m modeling.cli --config modeling/config.yaml train-baseline
python -m modeling.cli --config modeling/config.yaml predict-baseline --text "Breaking news article text goes here"
```

API:

```bash
uvicorn fakenews_nlp.api.app:app --host 0.0.0.0 --port 8000
```

Colab:

- `run_pipeline_and_modeling_colab.ipynb`

## Short summary

This project is best understood as:

- a multi-dataset fake-news preprocessing pipeline
- a corpus/chunk builder for RAG-style retrieval
- a retriever index builder using BM25 and sentence embeddings
- a local API that returns top-k relevant documents/chunks for a query
- a small baseline BERT classifier workspace built on top of the processed article-binary splits
