from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
import yaml

from fakenews_nlp.common.text import join_title_and_text


def ensure_dir(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def load_yaml(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def write_json(payload: dict | list, output_path: str | Path) -> Path:
    path = Path(output_path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    return path


def write_jsonl(records: Iterable[dict], output_path: str | Path) -> Path:
    path = Path(output_path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path


def read_jsonl(input_path: str | Path) -> list[dict]:
    path = Path(input_path)
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def is_git_lfs_pointer(path: str | Path) -> bool:
    file_path = Path(path)
    if not file_path.exists() or file_path.stat().st_size == 0:
        return False
    with file_path.open("r", encoding="utf-8", errors="ignore") as handle:
        first_line = handle.readline().strip()
    return first_line == "version https://git-lfs.github.com/spec/v1"


def require_real_file(path: str | Path, description: str) -> Path:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"{description} not found at {file_path}")
    if is_git_lfs_pointer(file_path):
        raise FileNotFoundError(
            f"{description} at {file_path} is a Git LFS pointer, not the real artifact. "
            "Pull LFS files or regenerate the artifact before running this command."
        )
    return file_path


def load_split_frame(path: str | Path) -> pd.DataFrame:
    real_path = require_real_file(path, "Parquet split")
    return pd.read_parquet(real_path).fillna("")


def build_article_text(row: pd.Series | dict) -> str:
    getter = row.get

    combined_text = str(getter("combined_text", "") or "").strip()
    if combined_text:
        return combined_text

    clean_title = str(getter("clean_title", "") or "").strip()
    clean_text = str(getter("clean_text", "") or "").strip()
    cleaned = join_title_and_text(clean_title, clean_text).strip()
    if cleaned:
        return cleaned

    title = str(getter("title", "") or "").strip()
    text = str(getter("text", "") or "").strip()
    return join_title_and_text(title, text).strip()


def build_claim_text(row: pd.Series | dict) -> str:
    getter = row.get

    combined_text = str(getter("combined_text", "") or "").strip()
    if combined_text:
        return combined_text

    clean_text = str(getter("clean_text", "") or "").strip()
    if clean_text:
        return clean_text

    text = str(getter("text", "") or "").strip()
    if text:
        return text

    title = str(getter("title", "") or "").strip()
    return title


def is_usable_evidence_text(
    evidence_text: str,
    evidence_title: str = "",
    min_chars: int = 40,
    allow_title_only: bool = False,
) -> bool:
    normalized_text = str(evidence_text or "").strip()
    normalized_title = str(evidence_title or "").strip()
    if len(normalized_text) < min_chars:
        return False
    if not allow_title_only and normalized_title:
        if normalized_text.casefold() == normalized_title.casefold():
            return False
    return True


def truncate_text(text: str, max_chars: int | None) -> str:
    if max_chars is None or max_chars <= 0 or len(text) <= max_chars:
        return text
    clipped = text[: max_chars - 3].rstrip()
    return f"{clipped}..."


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(preferred: str = "auto") -> torch.device:
    normalized = preferred.lower()
    if normalized != "auto":
        return torch.device(normalized)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
