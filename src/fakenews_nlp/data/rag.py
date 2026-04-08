from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..common.text import clean_text, join_title_and_text
from ..common.utils import chunk_words, ensure_dir, stable_hash, write_jsonl


def _optional_clean(value: object) -> str:
    return clean_text(value, lowercase=False, remove_urls=False)


def _build_dataset_document_text(row: pd.Series) -> tuple[str, str]:
    task_type = row.get("task_type", "")
    title = _optional_clean(row.get("clean_title", "") or row.get("title", ""))
    main_text = _optional_clean(row.get("clean_text", "") or row.get("text", ""))

    if task_type == "claim_veracity":
        speaker = _optional_clean(row.get("speaker", ""))
        subject = _optional_clean(row.get("subject", ""))
        context = _optional_clean(row.get("context", ""))

        parts = []
        if main_text:
            parts.append(f"Claim: {main_text}")
        if speaker:
            parts.append(f"Speaker: {speaker}")
        if subject:
            parts.append(f"Subject: {subject}")
        if context:
            parts.append(f"Context: {context}")
        return (main_text[:120] if main_text else "Claim"), " ".join(parts).strip()

    return title or "Article", join_title_and_text(title, main_text)


def build_rag_corpus(config: dict) -> dict[str, Path]:
    rag_config = config["rag"]
    rag_root = ensure_dir(config["paths"]["rag_dir"])
    min_document_chars = rag_config["min_document_chars"]
    chunk_size = rag_config["chunk_size_words"]
    overlap = rag_config["chunk_overlap_words"]
    processed_dataset_path = Path(rag_config["processed_dataset_path"])

    if not processed_dataset_path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at {processed_dataset_path}. Run prepare-data first."
        )

    frame = pd.read_parquet(processed_dataset_path).fillna("")
    documents: list[dict] = []

    for _, row in frame.iterrows():
        title, document_text = _build_dataset_document_text(row)
        document_text = document_text.strip()
        if len(document_text) < min_document_chars:
            continue

        documents.append(
            {
                "doc_id": row.get("record_id") or stable_hash(row.get("dataset", ""), title, document_text),
                "record_id": row.get("record_id", ""),
                "source_name": row.get("dataset", ""),
                "source_type": row.get("task_type", ""),
                "split": row.get("split", ""),
                "url": row.get("source_url", ""),
                "title": title,
                "label_text": row.get("label_text", ""),
                "binary_label": row.get("binary_label", ""),
                "published_at": row.get("date", ""),
                "text": document_text,
            }
        )

    chunks: list[dict] = []
    for document in documents:
        for chunk_index, chunk_text in enumerate(chunk_words(document["text"], chunk_size, overlap)):
            chunks.append(
                {
                    "chunk_id": stable_hash(document["doc_id"], str(chunk_index)),
                    "doc_id": document["doc_id"],
                    "record_id": document["record_id"],
                    "source_name": document["source_name"],
                    "source_type": document["source_type"],
                    "split": document["split"],
                    "url": document["url"],
                    "title": document["title"],
                    "label_text": document["label_text"],
                    "binary_label": document["binary_label"],
                    "published_at": document["published_at"],
                    "chunk_index": chunk_index,
                    "chunk_text": chunk_text,
                }
            )

    documents_path = rag_root / "documents.jsonl"
    chunks_path = rag_root / "chunks.jsonl"
    write_jsonl(documents, documents_path)
    write_jsonl(chunks, chunks_path)
    return {"documents": documents_path, "chunks": chunks_path}
