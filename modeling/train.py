from __future__ import annotations

import math
import shutil
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from .common import ensure_dir, load_yaml, resolve_device, set_seed, write_json
from .datasets import PairTextCollator, RecordDataset, SingleTextCollator, load_baseline_records, load_cross_encoder_records


def _metrics_from_predictions(labels: np.ndarray, predictions: np.ndarray) -> dict[str, float]:
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        predictions,
        average="macro",
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
    }


def _prepare_dataloader(
    records: list[dict],
    collator,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
) -> DataLoader:
    dataset = RecordDataset(records)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collator,
    )


def _move_to_device(encoded_inputs: dict, device: torch.device) -> dict:
    return {key: value.to(device) for key, value in encoded_inputs.items()}


def _evaluate(
    model,
    dataloader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    losses: list[float] = []
    logits_rows: list[np.ndarray] = []
    labels_rows: list[int] = []

    with torch.no_grad():
        for batch in dataloader:
            labels = batch["labels"].to(device)
            inputs = _move_to_device(batch["inputs"], device)
            outputs = model(**inputs, labels=labels)
            losses.append(float(outputs.loss.detach().cpu().item()))
            logits_rows.append(outputs.logits.detach().cpu().numpy())
            labels_rows.extend(batch["labels"].cpu().numpy().tolist())

    if not logits_rows:
        return {
            "loss": float("nan"),
            "accuracy": 0.0,
            "macro_precision": 0.0,
            "macro_recall": 0.0,
            "macro_f1": 0.0,
        }

    logits = np.concatenate(logits_rows, axis=0)
    labels = np.asarray(labels_rows, dtype=np.int64)

    predictions = np.argmax(logits, axis=1)
    metrics = _metrics_from_predictions(labels, predictions)
    metrics["loss"] = float(np.mean(losses))
    return metrics


def _save_training_checkpoint(
    output_root: Path,
    model,
    tokenizer,
    optimizer,
    scheduler,
    epoch: int,
    history: list[dict[str, object]],
    best_metric_name: str,
    best_metric_value: float,
    best_epoch: int,
) -> None:
    checkpoint_root = ensure_dir(output_root / "last_checkpoint")
    model_dir = ensure_dir(checkpoint_root / "model")
    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    torch.save(
        {
            "epoch": epoch,
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "history": history,
            "best_metric_name": best_metric_name,
            "best_metric_value": best_metric_value,
            "best_epoch": best_epoch,
        },
        checkpoint_root / "trainer_state.pt",
    )


def _load_training_checkpoint(
    output_root: Path,
    device: torch.device,
) -> tuple[Path, dict[str, object]]:
    checkpoint_root = output_root / "last_checkpoint"
    model_dir = checkpoint_root / "model"
    state_path = checkpoint_root / "trainer_state.pt"
    if not model_dir.exists() or not state_path.exists():
        raise FileNotFoundError(
            f"Resume checkpoint not found under {checkpoint_root}. Train once first or remove --resume."
        )

    state = torch.load(state_path, map_location=device)
    return model_dir, state


def _train_model(
    model_name: str,
    output_dir: str | Path,
    train_records: list[dict],
    val_records: list[dict],
    test_records: list[dict],
    collator,
    training_config: dict,
    tokenizer,
    resume: bool = False,
) -> dict[str, object]:
    seed = int(training_config.get("seed", 42))
    set_seed(seed)

    device = resolve_device(str(training_config.get("device", "auto")))
    output_root = ensure_dir(output_dir)
    checkpoint_dir = ensure_dir(output_root / "best_model")

    train_loader = _prepare_dataloader(
        train_records,
        collator=collator,
        batch_size=int(training_config.get("train_batch_size", 8)),
        shuffle=True,
        num_workers=int(training_config.get("num_workers", 0)),
    )
    val_loader = _prepare_dataloader(
        val_records,
        collator=collator,
        batch_size=int(training_config.get("eval_batch_size", 16)),
        shuffle=False,
        num_workers=int(training_config.get("num_workers", 0)),
    )
    test_loader = _prepare_dataloader(
        test_records,
        collator=collator,
        batch_size=int(training_config.get("eval_batch_size", 16)),
        shuffle=False,
        num_workers=int(training_config.get("num_workers", 0)),
    )

    total_epochs = int(training_config.get("epochs", 2))
    learning_rate = float(training_config.get("learning_rate", 2e-5))
    weight_decay = float(training_config.get("weight_decay", 0.01))
    warmup_ratio = float(training_config.get("warmup_ratio", 0.1))
    max_grad_norm = float(training_config.get("max_grad_norm", 1.0))
    total_training_steps = max(1, total_epochs * len(train_loader))
    warmup_steps = int(math.ceil(total_training_steps * warmup_ratio))

    start_epoch = 1
    history: list[dict[str, object]] = []
    best_metric_name = str(training_config.get("monitor_metric", "macro_f1"))
    best_metric_value = float("-inf")
    best_epoch = 0
    model_source = model_name
    checkpoint_state: dict[str, object] | None = None

    if resume:
        model_source, checkpoint_state = _load_training_checkpoint(
            output_root=output_root,
            device=device,
        )
        start_epoch = int(checkpoint_state.get("epoch", 0)) + 1
        history = list(checkpoint_state.get("history", []))
        best_metric_name = str(checkpoint_state.get("best_metric_name", best_metric_name))
        best_metric_value = float(checkpoint_state.get("best_metric_value", best_metric_value))
        best_epoch = int(checkpoint_state.get("best_epoch", best_epoch))

    model = AutoModelForSequenceClassification.from_pretrained(
        model_source,
        num_labels=2,
        id2label={0: "real", 1: "fake"},
        label2id={"real": 0, "fake": 1},
    )
    model.to(device)

    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_training_steps,
    )

    if checkpoint_state is not None:
        optimizer.load_state_dict(checkpoint_state["optimizer_state"])
        scheduler.load_state_dict(checkpoint_state["scheduler_state"])

    if start_epoch > total_epochs:
        raise ValueError(
            f"Checkpoint is already at epoch {start_epoch - 1}, which is >= configured epochs {total_epochs}. "
            "Increase training.epochs to continue training."
        )

    for epoch in range(start_epoch, total_epochs + 1):
        model.train()
        running_losses: list[float] = []
        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{total_epochs}", leave=False)

        for batch in progress:
            labels = batch["labels"].to(device)
            inputs = _move_to_device(batch["inputs"], device)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(**inputs, labels=labels)
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            scheduler.step()

            running_losses.append(float(loss.detach().cpu().item()))
            progress.set_postfix(loss=f"{np.mean(running_losses):.4f}")

        val_metrics = _evaluate(
            model,
            val_loader,
            device=device,
        )
        epoch_summary = {
            "epoch": epoch,
            "train_loss": float(np.mean(running_losses)) if running_losses else float("nan"),
            "val_metrics": val_metrics,
        }
        history.append(epoch_summary)

        current_metric = float(val_metrics.get(best_metric_name, float("-inf")))
        if current_metric >= best_metric_value:
            best_metric_value = current_metric
            best_epoch = epoch
            if checkpoint_dir.exists():
                shutil.rmtree(checkpoint_dir)
            model.save_pretrained(checkpoint_dir)
            tokenizer.save_pretrained(checkpoint_dir)

        _save_training_checkpoint(
            output_root=output_root,
            model=model,
            tokenizer=tokenizer,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            history=history,
            best_metric_name=best_metric_name,
            best_metric_value=best_metric_value,
            best_epoch=best_epoch,
        )

    best_model = AutoModelForSequenceClassification.from_pretrained(checkpoint_dir)
    best_model.to(device)
    best_model.eval()

    best_val_metrics = _evaluate(
        best_model,
        val_loader,
        device=device,
    )
    test_metrics = _evaluate(
        best_model,
        test_loader,
        device=device,
    )

    summary = {
        "model_name": model_name,
        "device": str(device),
        "train_examples": len(train_records),
        "val_examples": len(val_records),
        "test_examples": len(test_records),
        "best_epoch": best_epoch,
        "monitor_metric": best_metric_name,
        "best_val_metrics": best_val_metrics,
        "test_metrics": test_metrics,
        "history": history,
    }
    write_json(summary, output_root / "metrics.json")
    return summary


def train_baseline(modeling_config_path: str | Path, resume: bool = False) -> dict[str, object]:
    config = load_yaml(modeling_config_path)
    experiment_config = config["baseline"]
    training_config = config["training"]

    train_records = load_baseline_records(config["data"]["train_path"])
    val_records = load_baseline_records(config["data"]["val_path"])
    test_records = load_baseline_records(config["data"]["test_path"])

    tokenizer = AutoTokenizer.from_pretrained(experiment_config["model_name"])
    collator = SingleTextCollator(tokenizer=tokenizer, max_length=int(experiment_config.get("max_length", 256)))

    return _train_model(
        model_name=experiment_config["model_name"],
        output_dir=experiment_config["output_dir"],
        train_records=train_records,
        val_records=val_records,
        test_records=test_records,
        collator=collator,
        training_config=training_config,
        tokenizer=tokenizer,
        resume=resume,
    )


def train_cross_encoder(modeling_config_path: str | Path, resume: bool = False) -> dict[str, object]:
    config = load_yaml(modeling_config_path)
    experiment_config = config["cross_encoder"]
    training_config = config["training"]

    train_records = load_cross_encoder_records(config["data"]["pair_train_path"])
    val_records = load_cross_encoder_records(config["data"]["pair_val_path"])
    test_records = load_cross_encoder_records(config["data"]["pair_test_path"])

    tokenizer = AutoTokenizer.from_pretrained(experiment_config["model_name"])
    collator = PairTextCollator(tokenizer=tokenizer, max_length=int(experiment_config.get("max_length", 384)))

    return _train_model(
        model_name=experiment_config["model_name"],
        output_dir=experiment_config["output_dir"],
        train_records=train_records,
        val_records=val_records,
        test_records=test_records,
        collator=collator,
        training_config=training_config,
        tokenizer=tokenizer,
        resume=resume,
    )
