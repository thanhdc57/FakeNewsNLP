from __future__ import annotations

import argparse
import json

from .datasets_pipeline import prepare_datasets
from .rag_pipeline import build_rag_corpus
from .tokenization import tokenize_classifier_inputs, tokenize_retriever_inputs
from .utils import load_config


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="FakeNewsNLP data pipeline")
    parser.add_argument("--config", default="configs/pipeline.yaml", help="Path to YAML config")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("prepare-data", help="Download datasets and create processed train/val/test splits")
    subparsers.add_parser("build-rag", help="Build RAG documents and chunks from trusted RSS feeds")
    subparsers.add_parser("tokenize", help="Tokenize classifier and retriever inputs")
    subparsers.add_parser("run-all", help="Run prepare-data, build-rag, and tokenize in order")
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
    elif args.command == "run-all":
        outputs["prepare-data"] = prepare_datasets(config)
        outputs["build-rag"] = build_rag_corpus(config)
        outputs["classifier"] = tokenize_classifier_inputs(config)
        outputs["retriever"] = tokenize_retriever_inputs(config)

    print(json.dumps(outputs, indent=2, default=str))


if __name__ == "__main__":
    main()
