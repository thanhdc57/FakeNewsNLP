from __future__ import annotations

import argparse
import json

from .common.utils import load_config
from .data.datasets import prepare_datasets
from .data.rag import build_rag_corpus
from .data.tokenization import tokenize_classifier_inputs, tokenize_retriever_inputs
from .retrieval.store import RetrieverStore, build_retriever_indices


def _build_parser() -> argparse.ArgumentParser:
    common_parser = argparse.ArgumentParser(add_help=False)
    common_parser.add_argument("--config", default="configs/pipeline.yaml", help="Path to YAML config")

    parser = argparse.ArgumentParser(description="FakeNewsNLP data pipeline", parents=[common_parser])
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser(
        "prepare-data",
        parents=[common_parser],
        help="Download datasets and create processed train/val/test splits",
    )
    subparsers.add_parser(
        "build-rag",
        parents=[common_parser],
        help="Build RAG documents and chunks from the processed dataset",
    )
    subparsers.add_parser(
        "tokenize",
        parents=[common_parser],
        help="Tokenize classifier and retriever inputs",
    )
    subparsers.add_parser(
        "run-all",
        parents=[common_parser],
        help="Run prepare-data, build-rag, and tokenize in order",
    )

    build_retriever_parser = subparsers.add_parser(
        "build-retriever",
        parents=[common_parser],
        help="Build BM25 and FAISS retriever indices from data/rag/chunks.jsonl",
    )
    build_retriever_parser.add_argument(
        "--backend",
        choices=["all", "faiss", "bm25"],
        default="all",
        help="Which backend index to build",
    )
    build_retriever_parser.add_argument(
        "--max-chunks",
        type=int,
        default=None,
        help="Optional cap on number of chunks for faster smoke tests",
    )

    query_retriever_parser = subparsers.add_parser(
        "query-retriever",
        parents=[common_parser],
        help="Query the retriever and return top-k documents",
    )
    query_retriever_parser.add_argument("--query", required=True, help="User query or claim")
    query_retriever_parser.add_argument(
        "--backend",
        choices=["faiss", "bm25", "hybrid"],
        default=None,
        help="Retriever backend to use",
    )
    query_retriever_parser.add_argument("--top-k", type=int, default=5, help="Number of results to return")
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    config = load_config(args.config)

    outputs: dict[str, object] = {}
    if args.command == "prepare-data":
        outputs["prepare-data"] = prepare_datasets(config)
    elif args.command == "build-rag":
        outputs["build-rag"] = build_rag_corpus(config)
    elif args.command == "tokenize":
        outputs["classifier"] = tokenize_classifier_inputs(config)
        outputs["retriever"] = tokenize_retriever_inputs(config)
    elif args.command == "build-retriever":
        outputs["build-retriever"] = build_retriever_indices(
            config,
            backend=args.backend,
            max_chunks=args.max_chunks,
        )
    elif args.command == "query-retriever":
        store = RetrieverStore.from_config(config)
        outputs["query-retriever"] = store.retrieve(
            args.query,
            top_k=args.top_k,
            backend=args.backend,
        )
    elif args.command == "run-all":
        outputs["prepare-data"] = prepare_datasets(config)
        outputs["build-rag"] = build_rag_corpus(config)
        outputs["classifier"] = tokenize_classifier_inputs(config)
        outputs["retriever"] = tokenize_retriever_inputs(config)

    print(json.dumps(outputs, indent=2, default=str))


if __name__ == "__main__":
    main()
