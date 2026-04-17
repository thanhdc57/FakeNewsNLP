from __future__ import annotations

import hashlib
import json
import os
import shutil
import zipfile
from pathlib import Path
from typing import Iterable

import requests
import yaml

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/123.0.0.0 Safari/537.36"
)


def ensure_dir(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def load_config(config_path: str | Path) -> dict:
    with Path(config_path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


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
            "Pull LFS files or rebuild the artifact before running this command."
        )
    return file_path


def download_file(
    url: str,
    destination: str | Path,
    overwrite: bool = False,
    timeout: int = 300,
) -> Path:
    destination_path = Path(destination)
    ensure_dir(destination_path.parent)

    if destination_path.exists() and not overwrite:
        return destination_path

    temp_path = destination_path.with_suffix(destination_path.suffix + ".part")
    headers = {"User-Agent": USER_AGENT}
    with requests.get(url, stream=True, timeout=timeout, headers=headers) as response:
        response.raise_for_status()
        with temp_path.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)

    shutil.move(str(temp_path), str(destination_path))
    return destination_path


def extract_zip(archive_path: str | Path, target_dir: str | Path) -> Path:
    archive_path = Path(archive_path)
    target_dir = ensure_dir(target_dir)
    with zipfile.ZipFile(archive_path, "r") as zip_file:
        zip_file.extractall(target_dir)
    return target_dir


def stable_hash(*parts: str) -> str:
    joined = "||".join(part or "" for part in parts)
    return hashlib.sha1(joined.encode("utf-8")).hexdigest()


def write_jsonl(records: Iterable[dict], output_path: str | Path) -> Path:
    output_path = Path(output_path)
    ensure_dir(output_path.parent)
    with output_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + os.linesep)
    return output_path


def read_jsonl(input_path: str | Path) -> list[dict]:
    input_path = Path(input_path)
    records: list[dict] = []
    with input_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def chunk_words(text: str, chunk_size: int, overlap: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    if overlap >= chunk_size:
        raise ValueError("chunk_overlap_words must be smaller than chunk_size_words")

    chunks: list[str] = []
    step = chunk_size - overlap
    for start in range(0, len(words), step):
        chunk = words[start : start + chunk_size]
        if not chunk:
            continue
        chunks.append(" ".join(chunk))
        if start + chunk_size >= len(words):
            break
    return chunks
