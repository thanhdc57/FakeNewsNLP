# Modeling Workspace

Thư mục này hiện có 2 luồng modeling riêng:

1. `baseline`
   - Classify một bài báo / title thành `real` hoặc `fake`.
   - Dùng trực tiếp `data/processed/combined_binary/*.parquet`.
2. `cross-encoder`
   - Verify một `claim` bằng cách:
     - retrieve evidence article chunks
     - build `(claim, evidence)` pairs
     - train sequence classifier trên cặp input
     - predict `fake/real` từ claim kèm evidence

## Flow

```mermaid
flowchart TD
    A["LIAR binary claims"] --> B["build-claim-pairs"]
    C["Retriever index"] --> B
    B --> D["artifacts/modeling/pairs/liar_claim_evidence/*.parquet"]
    D --> E["train-cross-encoder"]
    E --> F["artifacts/modeling/runs/claim_evidence_cross_encoder/best_model"]
    G["User claim"] --> H["predict-cross-encoder"]
    C --> H
    F --> H
```

## Files chính

- `modeling/config.yaml`
  - Data paths, retrieval settings, baseline config, cross-encoder config.
- `modeling/pairs.py`
  - Generate weakly supervised claim-evidence pairs từ LIAR claims và retriever.
- `modeling/datasets.py`
  - Load single-text records cho baseline và pair records cho cross-encoder.
- `modeling/train.py`
  - Training loop chung cho baseline và cross-encoder.
- `modeling/infer.py`
  - Inference cho baseline và claim-evidence cross-encoder.
- `modeling/cli.py`
  - CLI riêng cho workspace modeling.

## Commands

Từ root project, nhớ thêm `PYTHONPATH=src`:

```bash
PYTHONPATH=src .venv/bin/python -m modeling.cli train-baseline
```

```bash
PYTHONPATH=src .venv/bin/python -m modeling.cli predict-baseline --text "Breaking news article text goes here"
```

Build claim-evidence pairs từ LIAR claims:

```bash
PYTHONPATH=src .venv/bin/python -m modeling.cli build-claim-pairs
```

Smoke test pair builder với ít claims:

```bash
PYTHONPATH=src .venv/bin/python -m modeling.cli build-claim-pairs --max-claims 20
```

Train cross-encoder trên pair data:

```bash
PYTHONPATH=src .venv/bin/python -m modeling.cli train-cross-encoder
```

Predict fake/real cho một claim bằng retriever + cross-encoder:

```bash
PYTHONPATH=src .venv/bin/python -m modeling.cli predict-cross-encoder --claim "Vaccines contain microchips for mind control."
```

## Lưu ý quan trọng

- `build-claim-pairs` cần retriever index đã được build trước.
- Pair data hiện là `weak supervision`: label đến từ claim trong LIAR, còn evidence được lấy bằng retrieval chứ không phải gold evidence annotation.
- Cross-encoder hiện chỉ dùng evidence có `source_type = article_binary` để tránh tự retrieve các claim khác từ LIAR.
- Baseline classifier cũ vẫn giữ lại để làm mốc so sánh, nhưng nó không phải pipeline fact-checking thực sự.
