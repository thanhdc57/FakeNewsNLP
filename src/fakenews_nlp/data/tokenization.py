from __future__ import annotations

from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

from ..common.text import build_query_text, join_title_and_text
from ..common.utils import ensure_dir, read_jsonl


def _tokenize_texts(
    tokenizer_name: str,
    texts: list[str],
    max_length: int,
) -> dict:
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    encoded = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=max_length,
    )
    return encoded


def tokenize_classifier_inputs(config: dict) -> dict[str, Path]:
    processed_root = Path(config["paths"]["processed_data_dir"]) / "combined_binary"
    output_root = ensure_dir(Path(config["paths"]["artifacts_dir"]) / "tokenized" / "classifier")
    tokenizer_name = config["models"]["classifier"]["tokenizer_name"]
    max_length = config["models"]["classifier"]["max_length"]
    outputs: dict[str, Path] = {}

    for split_name in ["train", "val", "test"]:
        split_path = processed_root / f"{split_name}.parquet"
        frame = pd.read_parquet(split_path)
        texts = [
            join_title_and_text(title, text)
            for title, text in zip(frame["clean_title"].fillna(""), frame["clean_text"].fillna(""))
        ]
        encoded = _tokenize_texts(tokenizer_name, texts, max_length=max_length)
        tokenized_df = pd.DataFrame(
            {
                "record_id": frame["record_id"],
                "dataset": frame["dataset"],
                "binary_label": frame["binary_label"].astype("int64"),
                "model_text": texts,
                "input_ids": encoded["input_ids"],
                "attention_mask": encoded["attention_mask"],
            }
        )
        if "token_type_ids" in encoded:
            tokenized_df["token_type_ids"] = encoded["token_type_ids"]
        output_path = output_root / f"{split_name}.parquet"
        tokenized_df.to_parquet(output_path, index=False)
        outputs[split_name] = output_path

    return outputs


def tokenize_retriever_inputs(config: dict) -> dict[str, Path]:
    output_root = ensure_dir(Path(config["paths"]["artifacts_dir"]) / "tokenized" / "retriever")
    tokenizer_name = config["models"]["retriever"]["tokenizer_name"]
    max_length = config["models"]["retriever"]["max_length"]

    chunks = read_jsonl(Path(config["paths"]["rag_dir"]) / "chunks.jsonl")
    chunk_texts = [chunk["chunk_text"] for chunk in chunks]
    encoded_corpus = _tokenize_texts(tokenizer_name, chunk_texts, max_length=max_length)
    corpus_df = pd.DataFrame(
        {
            "chunk_id": [chunk["chunk_id"] for chunk in chunks],
            "doc_id": [chunk["doc_id"] for chunk in chunks],
            "source_name": [chunk["source_name"] for chunk in chunks],
            "source_type": [chunk["source_type"] for chunk in chunks],
            "title": [chunk["title"] for chunk in chunks],
            "url": [chunk["url"] for chunk in chunks],
            "chunk_text": chunk_texts,
            "input_ids": encoded_corpus["input_ids"],
            "attention_mask": encoded_corpus["attention_mask"],
        }
    )
    if "token_type_ids" in encoded_corpus:
        corpus_df["token_type_ids"] = encoded_corpus["token_type_ids"]
    corpus_path = output_root / "corpus.parquet"
    corpus_df.to_parquet(corpus_path, index=False)

    query_source = pd.read_parquet(Path(config["paths"]["processed_data_dir"]) / "all_datasets" / "all.parquet")
    query_source = query_source.copy()
    query_source["query_text"] = query_source.apply(
        lambda row: build_query_text(
            row.get("task_type", ""),
            row.get("clean_title", "") or "",
            row.get("clean_text", "") or "",
        ),
        axis=1,
    )
    query_source = query_source[query_source["query_text"].fillna("").str.len() > 0].reset_index(drop=True)
    encoded_queries = _tokenize_texts(
        tokenizer_name,
        query_source["query_text"].tolist(),
        max_length=max_length,
    )
    queries_df = pd.DataFrame(
        {
            "record_id": query_source["record_id"],
            "dataset": query_source["dataset"],
            "task_type": query_source["task_type"],
            "binary_label": query_source["binary_label"],
            "label_text": query_source["label_text"],
            "query_text": query_source["query_text"],
            "input_ids": encoded_queries["input_ids"],
            "attention_mask": encoded_queries["attention_mask"],
        }
    )
    if "token_type_ids" in encoded_queries:
        queries_df["token_type_ids"] = encoded_queries["token_type_ids"]
    queries_path = output_root / "queries.parquet"
    queries_df.to_parquet(queries_path, index=False)

    return {"corpus": corpus_path, "queries": queries_path}
