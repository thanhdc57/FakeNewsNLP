# FakeNewsNLP

Pipeline `Data & Preprocessing` cho project phat hien fake news tieng Anh, gom:

- Tai va tong hop du lieu `ISOT`, `LIAR`, `FakeNewsNet`
- Lam sach, chuan hoa text, bo trung lap, va chia `train/val/test`
- Tao corpus cho `RAG`
- Tokenization cho:
  - `BERT classifier`
  - `Retriever`

## Muc tieu hien tai

Ban demo hien tai duoc thiet ke theo huong:

- `Classifier dataset`: hoc tren cac tap da xu ly
- `RAG corpus`: lay truc tiep tu `toan bo data da tong hop`

Dieu nay giup retriever tim tren dung domain du lieu cua project, phu hop de demo.

## Dataset su dung

### 1. ISOT Fake News Dataset
- Tin that: Reuters
- Tin gia: cac website khong dang tin cay
- Cac cot chinh: `title`, `text`, `subject`, `date`
- Vai tro: dataset article-level binary classification chinh

### 2. LIAR Dataset
- Khoang `12.8k` cau phat bieu da fact-check
- Nhan goc: `true`, `mostly-true`, `half-true`, `barely-true`, `false`, `pants-fire`
- Vai tro: bo du lieu claim-level, bo sung cho bai toan kiem chung phat bieu ngan

### 3. FakeNewsNet
- Du lieu tu `PolitiFact` va `GossipCop`
- Ban pipeline hien tai dung file CSV toi gian tu repo chinh thuc
- Thuong co: `id`, `news_url`, `title`, `tweet_ids`
- Vai tro: bo du lieu bo sung cho article-level detection va demo retrieval

## Kien truc thu muc

```text
FakeNewsNLP/
|- configs/
|  \- pipeline.yaml
|- src/
|  \- fakenews_nlp/
|     |- cli.py
|     |- datasets_pipeline.py
|     |- rag_pipeline.py
|     |- text_processing.py
|     |- tokenization.py
|     \- utils.py
|- requirements.txt
\- README.md
```

Sau khi chay pipeline, du lieu va artifacts se duoc tao nhu sau:

```text
data/
|- raw/
|- processed/
|  |- isot/
|  |- liar/
|  |- fakenewsnet/
|  |- combined_binary/
|  \- all_datasets/
\- rag/
   |- documents.jsonl
   \- chunks.jsonl

artifacts/
\- tokenized/
   |- classifier/
   \- retriever/
```

## Cai dat

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Cach chay

### 1. Prepare data

```powershell
$env:PYTHONPATH = "src"
python -m fakenews_nlp.cli prepare-data --config configs/pipeline.yaml
```

Buoc nay se:
- tai dataset
- lam sach text
- tao `all.parquet`
- tao `train/val/test` cho binary article dataset
- giu official split cho `LIAR`

### 2. Build RAG corpus

```powershell
$env:PYTHONPATH = "src"
python -m fakenews_nlp.cli build-rag --config configs/pipeline.yaml
```

Mac dinh, RAG corpus duoc tao tu:
- `data/processed/all_datasets/all.parquet`

Co nghia la:
- moi dong du lieu sau khi tong hop se tro thanh 1 document retrieval
- `ISOT` va `FakeNewsNet`: dung `title + text`
- `LIAR`: dung `claim + speaker + subject + context`

### 3. Tokenization

```powershell
$env:PYTHONPATH = "src"
python -m fakenews_nlp.cli tokenize --config configs/pipeline.yaml
```

### 4. Chay toan bo pipeline

```powershell
$env:PYTHONPATH = "src"
python -m fakenews_nlp.cli run-all --config configs/pipeline.yaml
```

## Dau ra chinh

### Processed data
- `data/processed/combined_binary/train.parquet`
- `data/processed/combined_binary/val.parquet`
- `data/processed/combined_binary/test.parquet`
- `data/processed/liar/train.parquet`
- `data/processed/liar/validation.parquet`
- `data/processed/liar/test.parquet`
- `data/processed/all_datasets/all.parquet`

### RAG data
- `data/rag/documents.jsonl`
- `data/rag/chunks.jsonl`

### Tokenized artifacts
- `artifacts/tokenized/classifier/train.parquet`
- `artifacts/tokenized/classifier/val.parquet`
- `artifacts/tokenized/classifier/test.parquet`
- `artifacts/tokenized/retriever/corpus.parquet`
- `artifacts/tokenized/retriever/queries.parquet`

## Ghi chu quan trong

- `LIAR` duoc giu nhan goc 6 lop.
- Khi map sang binary, `half-true` mac dinh de `drop` de giam noise.
- `FakeNewsNet` ban toi gian co the khong co full article body; pipeline hien tai van hoat dong duoc voi `title`.
- RAG hien tai la `demo-oriented RAG`, nghia la retrieval tim tren chinh tong data da xu ly. Cach nay hop ly de demo, nhung khong phai setup danh gia hoc thuat nghiem ngat vi co kha nang overlap voi tap test.

## Nguon du lieu

- ISOT: [UVic ISOT Fake News Dataset](https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/)
- FakeNewsNet: [KaiDMML/FakeNewsNet](https://github.com/KaiDMML/FakeNewsNet)
- LIAR mirror: [tfs4/liar_dataset](https://github.com/tfs4/liar_dataset)

## Lenh huu ich

```powershell
# Chay lai toan bo pipeline
$env:PYTHONPATH = "src"
python -m fakenews_nlp.cli run-all --config configs/pipeline.yaml

# Chi build lai RAG
$env:PYTHONPATH = "src"
python -m fakenews_nlp.cli build-rag --config configs/pipeline.yaml
```
