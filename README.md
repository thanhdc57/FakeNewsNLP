# FakeNewsNLP

Pipeline cho project fake news detection tieng Anh, hien gom 3 phan chinh:

- Data ingestion + preprocessing
- Tao corpus cho RAG
- Retriever service (BM25 + FAISS + hybrid) de lay top-k documents

## 1. Thanh phan da co

### Data & preprocessing
- Tai va tong hop du lieu `ISOT`, `LIAR`, `FakeNewsNet`
- Lam sach text, bo trung lap, chia `train/val/test`
- Tao file tong hop: `data/processed/all_datasets/all.parquet`

### RAG corpus
- Tao document va chunk tu toan bo du lieu da tong hop
- Dau ra:
  - `data/rag/documents.jsonl`
  - `data/rag/chunks.jsonl`

### Retriever (RAG phan 1)
- BM25 lexical retrieval
- FAISS dense retrieval
- Hybrid retrieval bang ket hop BM25 + FAISS
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- Dau vao: `query`
- Dau ra: `top-k documents` kem `best_chunk_text`

## 2. Cau truc project

```text
FakeNewsNLP/
|- configs/
|  \- pipeline.yaml
|- data/
|  |- processed/
|  \- rag/
|- artifacts/
|  |- tokenized/
|  \- retriever_index/
|- src/
|  \- fakenews_nlp/
|     |- api/
|     |  |- __init__.py
|     |  \- app.py
|     |- common/
|     |  |- __init__.py
|     |  |- text.py
|     |  \- utils.py
|     |- data/
|     |  |- __init__.py
|     |  |- datasets.py
|     |  |- rag.py
|     |  \- tokenization.py
|     |- retrieval/
|     |  |- __init__.py
|     |  \- store.py
|     |- __init__.py
|     \- cli.py
|- Dockerfile
|- docker-compose.yml
|- requirements.txt
\- README.md
```

Y nghia cach chia folder:
- `common/`: ham dung chung, text cleaning, utils
- `data/`: xu ly dataset, build RAG corpus, tokenization
- `retrieval/`: build index va truy van BM25/FAISS/hybrid
- `api/`: FastAPI service de deploy local hoac Docker

## 3. Relative paths duoc commit trong repo

De repo khong qua nang nhung van du demo, nhom chi commit cac duong dan relative path can thiet sau:

### Processed data cho classifier
- `data/processed/combined_binary/train.parquet`
- `data/processed/combined_binary/val.parquet`
- `data/processed/combined_binary/test.parquet`

### Processed data de build RAG
- `data/processed/all_datasets/all.parquet`

### RAG corpus
- `data/rag/documents.jsonl`
- `data/rag/chunks.jsonl`

### Vector database / retriever assets
- `artifacts/retriever_index/metadata.parquet`
- `artifacts/retriever_index/bm25.pkl`
- `artifacts/retriever_index/faiss.index`
- `artifacts/retriever_index/manifest.json`

### Khong commit
- `data/raw/`
- `artifacts/tokenized/`
- cac file tam va cache

## 4. Cai dat

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 5. Chay pipeline du lieu

### 5.1 Prepare data

```powershell
$env:PYTHONPATH = "src"
python -m fakenews_nlp.cli prepare-data --config configs/pipeline.yaml
```

### 5.2 Build RAG corpus

```powershell
$env:PYTHONPATH = "src"
python -m fakenews_nlp.cli build-rag --config configs/pipeline.yaml
```

### 5.3 Tokenization

```powershell
$env:PYTHONPATH = "src"
python -m fakenews_nlp.cli tokenize --config configs/pipeline.yaml
```

## 6. Build retriever index

Retriever su dung `data/rag/chunks.jsonl` lam corpus de build 2 loai index:

- `BM25`: lexical search
- `FAISS`: dense vector search bang Sentence-BERT

### 6.1 Build day du BM25 + FAISS

```powershell
$env:PYTHONPATH = "src"
python -m fakenews_nlp.cli build-retriever --config configs/pipeline.yaml --backend all
```

Dau ra duoc luu tai:
- `artifacts/retriever_index/metadata.parquet`
- `artifacts/retriever_index/bm25.pkl`
- `artifacts/retriever_index/faiss.index`
- `artifacts/retriever_index/manifest.json`

### 6.2 Build nhanh de smoke test

```powershell
$env:PYTHONPATH = "src"
python -m fakenews_nlp.cli build-retriever --config configs/pipeline.yaml --backend all --max-chunks 2000
```

Lenh nay rat huu ich khi ban muon demo nhanh hoac test code truoc khi build full index.

## 7. Query retriever tu CLI

### BM25

```powershell
$env:PYTHONPATH = "src"
python -m fakenews_nlp.cli query-retriever --config configs/pipeline.yaml --query "climate change is a hoax" --backend bm25 --top-k 3
```

### FAISS

```powershell
$env:PYTHONPATH = "src"
python -m fakenews_nlp.cli query-retriever --config configs/pipeline.yaml --query "climate change is a hoax" --backend faiss --top-k 3
```

### Hybrid

```powershell
$env:PYTHONPATH = "src"
python -m fakenews_nlp.cli query-retriever --config configs/pipeline.yaml --query "climate change is a hoax" --backend hybrid --top-k 3
```

Ket qua tra ve gom:
- `doc_id`
- `title`
- `source_name`
- `score`
- `best_chunk_text`
- `label_text`
- `url`

## 8. Chay API local

```powershell
$env:PYTHONPATH = "src"
uvicorn fakenews_nlp.api.app:app --host 0.0.0.0 --port 8000
```

### Endpoint
- `GET /health`
- `GET /backends`
- `POST /retrieve`

### Vi du request

```bash
curl -X POST http://localhost:8000/retrieve \
  -H "Content-Type: application/json" \
  -d '{
    "query": "climate change is a hoax",
    "top_k": 3,
    "backend": "hybrid"
  }'
```

## 9. Deploy bang Docker

### 9.1 Chay retriever API bang Docker Compose

```powershell
docker compose up --build retriever-api
```

Compose da duoc cau hinh de:
- mount toan bo project vao container
- dung `configs/pipeline.yaml`
- tu build retriever index neu chua ton tai
- expose API tai `http://localhost:8000`

### 9.2 Test nhanh sau khi container len

```bash
curl http://localhost:8000/health
```

```bash
curl -X POST http://localhost:8000/retrieve \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Donald Trump climate policy",
    "top_k": 5,
    "backend": "faiss"
  }'
```

## 10. Cau hinh retriever

File: `configs/pipeline.yaml`

Cac tham so quan trong:
- `retrieval.index_dir`: noi luu index
- `retrieval.default_backend`: `bm25`, `faiss`, hoac `hybrid`
- `retrieval.candidate_pool_multiplier`: so candidate chunks lay truoc khi gom thanh top-k docs
- `retrieval.embedding_batch_size`: batch size khi encode embedding
- `retrieval.max_chunks`: gioi han so chunk khi build index
- `retrieval.normalize_embeddings`: co normalize vector hay khong
- `retrieval.faiss_metric`: `inner_product` hoac `l2`
- `models.retriever.embedding_model_name`: Sentence-BERT model

## 11. Ghi chu quan trong

- Repo da duoc thiet ke de track mot phan data bang `git-lfs` vi cac file index va parquet lon hon gioi han thong thuong cua GitHub.
- Full FAISS build tren toan bo corpus co the mat kha nhieu thoi gian tren CPU.
- Neu ban can demo nhanh, nen dung `--max-chunks 2000` hoac tang dan len `10000`, `20000`.
- `FAISS` phu hop cho semantic retrieval.
- `BM25` phu hop cho exact keyword matching.
- `Hybrid` la lua chon mac dinh de demo vi ket hop duoc uu diem cua ca hai.

## 12. Claim + Evidence pipeline

Repo hien ho tro them mot flow claim verification:

1. Retrieve evidence article chunks cho claim
2. Build `(claim, evidence)` weakly supervised pairs tu LIAR claims
3. Train cross-encoder classifier tren pair data
4. Predict `fake/real` tu claim kem evidence, khong predict tu claim alone

Lenh chinh:

```bash
PYTHONPATH=src .venv/bin/python -m fakenews_nlp.cli build-retriever --config configs/pipeline.yaml --backend all

PYTHONPATH=src python -m fakenews_nlp.cli build-retriever --config configs/pipeline.yaml --backend all
PYTHONPATH=src python -m modeling.cli build-claim-pairs
PYTHONPATH=src python -m modeling.cli train-cross-encoder

```

Chi tiet them nam trong `modeling/README.md`.

## 13. Nguon du lieu

- ISOT: [UVic ISOT Fake News Dataset](https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/)
- FakeNewsNet: [KaiDMML/FakeNewsNet](https://github.com/KaiDMML/FakeNewsNet)
- LIAR mirror: [tfs4/liar_dataset](https://github.com/tfs4/liar_dataset)


```shell
uv venv
uv pip install -r requirements.txt
source .venv/bin/activate

PYTHONPATH=src uv run --with-requirements requirements.txt python -m fakenews_nlp.cli run-all --config configs/pipeline.yaml
PYTHONPATH=src uv run --with-requirements requirements.txt python -m fakenews_nlp.cli build-retriever --config configs/pipeline.yaml --backend all

PYTHONPATH=src python -m modeling.cli train-baseline
PYTHONPATH=src python -m modeling.cli build-claim-pairs
PYTHONPATH=src python -m modeling.cli train-cross-encoder
PYTHONPATH=src python -m modeling.cli predict-cross-encoder --claim "This is what President Obama said the jobless rate would be if we passed the stimulus: 5.6 percent." --backend hybrid
```
use data in artifacts/modeling/pairs/liar_claim_evidence to predict
