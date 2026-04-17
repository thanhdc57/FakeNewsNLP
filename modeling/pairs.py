from __future__ import annotations

from pathlib import Path

import pandas as pd
from tqdm import tqdm

from fakenews_nlp.common.utils import load_config, stable_hash
from fakenews_nlp.retrieval.store import RetrieverStore

from .common import build_claim_text, ensure_dir, is_usable_evidence_text, load_yaml


SPLIT_CONFIG_KEYS = (
    ("train", "liar_train_path", "pair_train_path"),
    ("val", "liar_val_path", "pair_val_path"),
    ("test", "liar_test_path", "pair_test_path"),
)


def _save_pair_frame(frame: pd.DataFrame, output_path: str | Path) -> Path:
    path = Path(output_path)
    ensure_dir(path.parent)
    frame.to_parquet(path, index=False)
    frame.to_csv(path.with_suffix(".csv"), index=False)
    return path


def _iter_split_rows(frame: pd.DataFrame, max_claims: int | None):
    limit = len(frame) if max_claims is None else min(len(frame), max_claims)
    sampled = frame.head(limit).copy()
    return tqdm(sampled.iterrows(), total=len(sampled), desc="Retrieving evidence", leave=False)


def _select_evidence_hits(
    store: RetrieverStore,
    claim_text: str,
    evidence_config: dict,
    backend: str | None,
) -> list[dict]:
    retrieval_top_k = int(evidence_config.get("retrieval_top_k", 8))
    max_evidence_per_claim = int(evidence_config.get("max_evidence_per_claim", 3))
    min_evidence_chars = int(evidence_config.get("min_evidence_chars", 40))
    allow_title_only = bool(evidence_config.get("allow_title_only_evidence", False))
    allowed_source_types = {
        str(value) for value in evidence_config.get("allowed_source_types", ["article_binary"])
    }

    payload = store.retrieve(
        claim_text,
        top_k=retrieval_top_k,
        backend=backend or evidence_config.get("retrieval_backend"),
    )

    selected: list[dict] = []
    seen_doc_ids: set[str] = set()
    for hit in payload["results"]:
        source_type = str(hit.get("source_type", ""))
        if allowed_source_types and source_type not in allowed_source_types:
            continue

        doc_id = str(hit.get("doc_id", ""))
        if doc_id in seen_doc_ids:
            continue

        evidence_text = str(hit.get("best_chunk_text", "") or "").strip()
        evidence_title = str(hit.get("title", "") or "").strip()
        if not is_usable_evidence_text(
            evidence_text=evidence_text,
            evidence_title=evidence_title,
            min_chars=min_evidence_chars,
            allow_title_only=allow_title_only,
        ):
            continue

        seen_doc_ids.add(doc_id)
        selected.append(hit)
        if len(selected) >= max_evidence_per_claim:
            break

    return selected


def build_claim_evidence_pairs(
    modeling_config_path: str | Path,
    max_claims: int | None = None,
    backend: str | None = None,
) -> dict[str, object]:
    config = load_yaml(modeling_config_path)
    data_config = config["data"]
    evidence_config = config["evidence"]
    pipeline_config = load_config(evidence_config["pipeline_config_path"])
    store = RetrieverStore.from_config(pipeline_config)

    summaries: dict[str, dict[str, object]] = {}
    total_pairs = 0

    for split_name, input_key, output_key in SPLIT_CONFIG_KEYS:
        input_path = Path(data_config[input_key])
        output_path = Path(data_config[output_key])
        frame = pd.read_parquet(input_path).fillna("")

        pair_rows: list[dict[str, object]] = []
        kept_claims = 0
        skipped_claims = 0

        for _, row in _iter_split_rows(frame, max_claims=max_claims):
            claim_text = build_claim_text(row)
            if not claim_text:
                skipped_claims += 1
                continue

            evidence_hits = _select_evidence_hits(store, claim_text, evidence_config, backend=backend)
            if not evidence_hits:
                skipped_claims += 1
                continue

            kept_claims += 1
            for rank, hit in enumerate(evidence_hits, start=1):
                pair_rows.append(
                    {
                        "pair_id": stable_hash(
                            str(row.get("record_id", "")),
                            str(hit.get("doc_id", "")),
                            str(hit.get("chunk_id", "")),
                        ),
                        "record_id": str(row.get("record_id", "")),
                        "split": split_name,
                        "claim_text": claim_text,
                        "claim_dataset": str(row.get("dataset", "")),
                        "claim_label_text": str(row.get("label_text", "")),
                        "binary_label": int(float(row.get("binary_label", 0))),
                        "speaker": str(row.get("speaker", "")),
                        "subject": str(row.get("subject", "")),
                        "context": str(row.get("context", "")),
                        "evidence_rank": rank,
                        "retrieval_backend": str(hit.get("backend", backend or "")),
                        "retrieval_score": float(hit.get("score", 0.0)),
                        "evidence_doc_id": str(hit.get("doc_id", "")),
                        "evidence_chunk_id": str(hit.get("chunk_id", "")),
                        "evidence_title": str(hit.get("title", "")),
                        "evidence_text": str(hit.get("best_chunk_text", "") or "").strip(),
                        "evidence_source_name": str(hit.get("source_name", "")),
                        "evidence_source_type": str(hit.get("source_type", "")),
                        "evidence_url": str(hit.get("url", "")),
                    }
                )

        pair_frame = pd.DataFrame(pair_rows)
        saved_path = _save_pair_frame(pair_frame, output_path)
        total_pairs += len(pair_frame)

        summaries[split_name] = {
            "input_path": str(input_path),
            "output_path": str(saved_path),
            "claims_seen": int(len(frame) if max_claims is None else min(len(frame), max_claims)),
            "claims_with_evidence": kept_claims,
            "claims_skipped": skipped_claims,
            "pairs_built": int(len(pair_frame)),
        }

    return {
        "pipeline_config_path": str(evidence_config["pipeline_config_path"]),
        "retrieval_backend": backend or evidence_config.get("retrieval_backend"),
        "total_pairs": total_pairs,
        "splits": summaries,
    }
