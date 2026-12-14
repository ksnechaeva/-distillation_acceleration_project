from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    alpha: float,
    temperature: float,
) -> torch.Tensor:
    hard = F.cross_entropy(student_logits, labels)
    soft = F.kl_div(
        F.log_softmax(student_logits / temperature, dim=1),
        F.softmax(teacher_logits / temperature, dim=1),
        reduction="batchmean",
    ) * temperature**2
    return (1.0 - alpha) * hard + alpha * soft


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None = None,
    teacher: nn.Module | None = None,
    alpha: float = 0.0,
    temperature: float = 1.0,
) -> float:
    training = optimizer is not None
    model.train(training)
    if teacher is not None:
        teacher.eval()
    total_loss = 0.0
    total = 0
    for token_ids, labels in loader:
        if training:
            optimizer.zero_grad(set_to_none=True)
        logits = model(token_ids)
        if teacher is None:
            loss = F.cross_entropy(logits, labels)
        else:
            with torch.no_grad():
                teacher_logits = teacher(token_ids)
            loss = distillation_loss(
                logits, teacher_logits, labels, alpha, temperature
            )
        if training:
            loss.backward()
            optimizer.step()
        total_loss += loss.item() * labels.shape[0]
        total += labels.shape[0]
    return total_loss / max(total, 1)


@torch.no_grad()
def classification_metrics(model: nn.Module, loader: DataLoader) -> dict[str, float]:
    model.eval()
    predictions: list[int] = []
    targets: list[int] = []
    for token_ids, labels in loader:
        predictions.extend(model(token_ids).argmax(dim=1).tolist())
        targets.extend(labels.tolist())
    return metrics_from_predictions(targets, predictions)


def metrics_from_predictions(targets: list[int], predictions: list[int]) -> dict[str, float]:
    confusion = {(truth, pred): 0 for truth in (0, 1) for pred in (0, 1)}
    for truth, pred in zip(targets, predictions, strict=True):
        confusion[(truth, pred)] += 1
    f1_values: list[float] = []
    recalls: list[float] = []
    for label in (0, 1):
        tp = confusion[(label, label)]
        fp = sum(confusion[(other, label)] for other in (0, 1) if other != label)
        fn = sum(confusion[(label, other)] for other in (0, 1) if other != label)
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1_values.append(2 * precision * recall / max(precision + recall, 1e-12))
        recalls.append(recall)
    accuracy = sum(t == p for t, p in zip(targets, predictions, strict=True)) / max(
        len(targets), 1
    )
    return {
        "accuracy": accuracy,
        "macro_f1": sum(f1_values) / 2,
        "positive_recall": recalls[1],
    }


def save_json(payload: dict[str, object], path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")

