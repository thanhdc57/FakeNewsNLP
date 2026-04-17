from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

from .common import build_article_text, build_claim_text, load_split_frame


def _safe_int(value: object) -> int:
    return int(float(value))


def load_baseline_records(split_path: str | Path) -> list[dict]:
    frame = load_split_frame(split_path)
    records: list[dict] = []
    for _, row in frame.iterrows():
        text = build_article_text(row)
        if not text:
            continue
        records.append(
            {
                "example_id": str(row.get("record_id", "")),
                "text": text,
                "label": _safe_int(row.get("binary_label", 0)),
            }
        )
    return records


def load_cross_encoder_records(split_path: str | Path) -> list[dict]:
    frame = load_split_frame(split_path)
    records: list[dict] = []
    for _, row in frame.iterrows():
        claim_text = str(row.get("claim_text", "") or "").strip() or build_claim_text(row)
        evidence_text = str(row.get("evidence_text", "") or "").strip()
        if not claim_text or not evidence_text:
            continue
        records.append(
            {
                "example_id": str(row.get("pair_id", row.get("record_id", ""))),
                "text_a": claim_text,
                "text_b": evidence_text,
                "label": _safe_int(row.get("binary_label", 0)),
            }
        )
    return records


class RecordDataset(Dataset):
    def __init__(self, records: list[dict]) -> None:
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        return self.records[index]


@dataclass
class SingleTextCollator:
    tokenizer: PreTrainedTokenizerBase
    max_length: int

    def __call__(self, batch: list[dict]) -> dict:
        texts = [item["text"] for item in batch]
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)
        example_ids = [item["example_id"] for item in batch]
        return {"inputs": encoded, "labels": labels, "example_ids": example_ids}


@dataclass
class PairTextCollator:
    tokenizer: PreTrainedTokenizerBase
    max_length: int

    def __call__(self, batch: list[dict]) -> dict:
        left_texts = [item["text_a"] for item in batch]
        right_texts = [item["text_b"] for item in batch]
        encoded = self.tokenizer(
            left_texts,
            right_texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)
        example_ids = [item["example_id"] for item in batch]
        return {"inputs": encoded, "labels": labels, "example_ids": example_ids}
