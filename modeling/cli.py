from __future__ import annotations

import argparse
import json

from .infer import predict_baseline, predict_cross_encoder
from .pairs import build_claim_evidence_pairs
from .train import train_baseline, train_cross_encoder


def _build_parser() -> argparse.ArgumentParser:
    common_parser = argparse.ArgumentParser(add_help=False)
    common_parser.add_argument(
        "--config",
        default="modeling/config.yaml",
        help="Path to the modeling YAML config",
    )
    parser = argparse.ArgumentParser(
        description="Modeling workspace for FakeNewsNLP",
        parents=[common_parser],
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    train_baseline_parser = subparsers.add_parser(
        "train-baseline",
        parents=[common_parser],
        help="Train the baseline BERT classifier on article text only",
    )
    train_baseline_parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from artifacts/modeling/.../last_checkpoint instead of starting over",
    )
    build_pairs_parser = subparsers.add_parser(
        "build-claim-pairs",
        parents=[common_parser],
        help="Retrieve article evidence for LIAR claims and save claim-evidence training pairs",
    )
    build_pairs_parser.add_argument(
        "--max-claims",
        type=int,
        default=None,
        help="Optional cap on number of claims per split for quick smoke tests",
    )
    build_pairs_parser.add_argument(
        "--backend",
        default=None,
        help="Optional retrieval backend override (bm25, faiss, hybrid)",
    )
    train_cross_encoder_parser = subparsers.add_parser(
        "train-cross-encoder",
        parents=[common_parser],
        help="Train a claim-evidence cross-encoder on retrieved weakly supervised pairs",
    )
    train_cross_encoder_parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from artifacts/modeling/.../last_checkpoint instead of starting over",
    )
    predict_baseline_parser = subparsers.add_parser(
        "predict-baseline",
        parents=[common_parser],
        help="Run baseline BERT inference on one text or a text file",
    )
    predict_baseline_parser.add_argument("--text", default=None, help="Raw text to classify")
    predict_baseline_parser.add_argument(
        "--input-file",
        default=None,
        help="Optional UTF-8 text file to classify when --text is not provided",
    )
    predict_baseline_parser.add_argument(
        "--model-dir",
        default=None,
        help="Optional path to a trained baseline model directory; defaults to baseline output_dir/best_model",
    )
    predict_cross_encoder_parser = subparsers.add_parser(
        "predict-cross-encoder",
        parents=[common_parser],
        help="Retrieve evidence for a claim, score claim-evidence pairs, and return fake/real",
    )
    predict_cross_encoder_parser.add_argument("--claim", default=None, help="Raw claim text to verify")
    predict_cross_encoder_parser.add_argument(
        "--input-file",
        default=None,
        help="Optional UTF-8 text file containing a claim to verify when --claim is not provided",
    )
    predict_cross_encoder_parser.add_argument(
        "--model-dir",
        default=None,
        help="Optional path to a trained cross-encoder model directory; defaults to cross_encoder output_dir/best_model",
    )
    predict_cross_encoder_parser.add_argument(
        "--backend",
        default=None,
        help="Optional retrieval backend override (bm25, faiss, hybrid)",
    )
    predict_cross_encoder_parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Optional retrieval top-k override before evidence filtering",
    )
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    if args.command == "train-baseline":
        payload = train_baseline(args.config, resume=args.resume)
    elif args.command == "build-claim-pairs":
        payload = build_claim_evidence_pairs(
            args.config,
            max_claims=args.max_claims,
            backend=args.backend,
        )
    elif args.command == "train-cross-encoder":
        payload = train_cross_encoder(args.config, resume=args.resume)
    elif args.command == "predict-baseline":
        payload = predict_baseline(
            args.config,
            text=args.text,
            input_file=args.input_file,
            model_dir=args.model_dir,
        )
    elif args.command == "predict-cross-encoder":
        payload = predict_cross_encoder(
            args.config,
            claim=args.claim,
            input_file=args.input_file,
            model_dir=args.model_dir,
            backend=args.backend,
            top_k=args.top_k,
        )
    else:
        raise ValueError(f"Unsupported command: {args.command}")

    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
