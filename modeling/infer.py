from __future__ import annotations

from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from fakenews_nlp.common.utils import load_config
from fakenews_nlp.retrieval.store import RetrieverStore

from .common import is_usable_evidence_text, load_yaml, resolve_device


LABEL_NAMES = {
    0: "real",
    1: "fake",
}


def _load_text(input_text: str | None, input_file: str | Path | None) -> str:
    if input_text and input_text.strip():
        return input_text.strip()
    if input_file:
        return Path(input_file).read_text(encoding="utf-8").strip()
    raise ValueError("Provide either --text or --input-file.")


def _load_tokenizer(model_dir: Path, fallback_model_name: str):
    try:
        return AutoTokenizer.from_pretrained(model_dir)
    except OSError:
        return AutoTokenizer.from_pretrained(fallback_model_name)


def predict_baseline(
    modeling_config_path: str | Path,
    text: str | None = None,
    input_file: str | Path | None = None,
    model_dir: str | Path | None = None,
) -> dict[str, object]:
    config = load_yaml(modeling_config_path)
    baseline_config = config["baseline"]
    selected_model_dir = Path(model_dir or Path(baseline_config["output_dir"]) / "best_model")
    max_length = int(baseline_config.get("max_length", 256))
    device = resolve_device(str(config["training"].get("device", "auto")))
    payload_text = _load_text(text, input_file)

    tokenizer = _load_tokenizer(selected_model_dir, str(baseline_config["model_name"]))
    model = AutoModelForSequenceClassification.from_pretrained(selected_model_dir)
    model.to(device)
    model.eval()

    encoded = tokenizer(
        payload_text,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}

    with torch.no_grad():
        logits = model(**encoded).logits
        probabilities = torch.softmax(logits, dim=-1)[0].detach().cpu().tolist()

    predicted_id = int(torch.argmax(logits, dim=-1).detach().cpu().item())
    return {
        "model_dir": str(selected_model_dir),
        "device": str(device),
        "label_id": predicted_id,
        "label_name": LABEL_NAMES.get(predicted_id, str(predicted_id)),
        "probabilities": {
            LABEL_NAMES.get(index, str(index)): float(score)
            for index, score in enumerate(probabilities)
        },
        "text": payload_text,
    }


def predict_cross_encoder(
    modeling_config_path: str | Path,
    claim: str | None = None,
    input_file: str | Path | None = None,
    model_dir: str | Path | None = None,
    backend: str | None = None,
    top_k: int | None = None,
) -> dict[str, object]:
    config = load_yaml(modeling_config_path)
    experiment_config = config["cross_encoder"]
    evidence_config = config["evidence"]
    selected_model_dir = Path(model_dir or Path(experiment_config["output_dir"]) / "best_model")
    max_length = int(experiment_config.get("max_length", 384))
    device = resolve_device(str(config["training"].get("device", "auto")))
    claim_text = _load_text(claim, input_file)

    pipeline_config = load_config(evidence_config["pipeline_config_path"])
    store = RetrieverStore.from_config(pipeline_config)
    retrieval_top_k = int(top_k or evidence_config.get("retrieval_top_k", 8))
    allowed_source_types = {
        str(value) for value in evidence_config.get("allowed_source_types", ["article_binary"])
    }
    min_evidence_chars = int(evidence_config.get("min_evidence_chars", 40))
    allow_title_only = bool(evidence_config.get("allow_title_only_evidence", False))
    max_evidence_per_claim = int(evidence_config.get("max_evidence_per_claim", 3))

    retrieval_payload = store.retrieve(
        claim_text,
        top_k=retrieval_top_k,
        backend=backend or evidence_config.get("retrieval_backend"),
    )
    evidence_hits: list[dict[str, object]] = []
    for hit in retrieval_payload["results"]:
        source_type = str(hit.get("source_type", ""))
        evidence_text = str(hit.get("best_chunk_text", "") or "").strip()
        evidence_title = str(hit.get("title", "") or "").strip()
        if allowed_source_types and source_type not in allowed_source_types:
            continue
        if not is_usable_evidence_text(
            evidence_text=evidence_text,
            evidence_title=evidence_title,
            min_chars=min_evidence_chars,
            allow_title_only=allow_title_only,
        ):
            continue
        evidence_hits.append(hit)
        if len(evidence_hits) >= max_evidence_per_claim:
            break

    if not evidence_hits:
        raise ValueError("No article evidence was retrieved for this claim. Build the retriever or relax evidence filters.")

    tokenizer = _load_tokenizer(selected_model_dir, str(experiment_config["model_name"]))
    model = AutoModelForSequenceClassification.from_pretrained(selected_model_dir)
    model.to(device)
    model.eval()

    claim_batch = [claim_text] * len(evidence_hits)
    evidence_batch = [str(hit.get("best_chunk_text", "") or "").strip() for hit in evidence_hits]
    encoded = tokenizer(
        claim_batch,
        evidence_batch,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}

    with torch.no_grad():
        logits = model(**encoded).logits
        probability_rows = torch.softmax(logits, dim=-1).detach().cpu().tolist()

    evidence_results: list[dict[str, object]] = []
    for rank, (hit, probabilities) in enumerate(zip(evidence_hits, probability_rows), start=1):
        predicted_id = int(max(range(len(probabilities)), key=probabilities.__getitem__))
        confidence = float(max(probabilities))
        evidence_results.append(
            {
                "rank": rank,
                "doc_id": str(hit.get("doc_id", "")),
                "chunk_id": str(hit.get("chunk_id", "")),
                "title": str(hit.get("title", "")),
                "source_name": str(hit.get("source_name", "")),
                "source_type": str(hit.get("source_type", "")),
                "url": str(hit.get("url", "")),
                "retrieval_backend": str(hit.get("backend", "")),
                "retrieval_score": float(hit.get("score", 0.0)),
                "evidence_text": str(hit.get("best_chunk_text", "") or "").strip(),
                "label_id": predicted_id,
                "label_name": LABEL_NAMES.get(predicted_id, str(predicted_id)),
                "confidence": confidence,
                "probabilities": {
                    LABEL_NAMES.get(index, str(index)): float(score)
                    for index, score in enumerate(probabilities)
                },
            }
        )

    mean_real = sum(item["probabilities"]["real"] for item in evidence_results) / len(evidence_results)
    mean_fake = sum(item["probabilities"]["fake"] for item in evidence_results) / len(evidence_results)
    best_pair = max(evidence_results, key=lambda item: float(item["confidence"]))
    final_label_id = 1 if mean_fake > mean_real else 0

    return {
        "model_dir": str(selected_model_dir),
        "device": str(device),
        "claim": claim_text,
        "backend": backend or evidence_config.get("retrieval_backend") or retrieval_payload["backend"],
        "label_id": final_label_id,
        "label_name": LABEL_NAMES.get(final_label_id, str(final_label_id)),
        "probabilities": {
            "real": float(mean_real),
            "fake": float(mean_fake),
        },
        "selected_evidence": best_pair,
        "evidence_results": evidence_results,
    }
