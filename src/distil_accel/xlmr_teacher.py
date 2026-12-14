from __future__ import annotations

import hashlib
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import Example


def default_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def text_key(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def _batches(examples: list[Example], batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(examples, batch_size=batch_size, shuffle=shuffle, collate_fn=lambda x: x)


def fine_tune_xlmr(
    train_examples: list[Example],
    validation_examples: list[Example],
    output_dir: str | Path,
    model_name: str = "FacebookAI/xlm-roberta-base",
    epochs: int = 2,
    batch_size: int = 2,
    gradient_accumulation: int = 16,
    learning_rate: float = 2e-5,
    max_length: int = 128,
    device: torch.device | None = None,
    trainable_layers: int | None = 1,
) -> list[dict[str, float]]:
    """Train the head and the last encoder blocks, or all weights with None."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if min(batch_size, epochs, gradient_accumulation) < 1:
        raise ValueError("batch_size, epochs and gradient_accumulation must be positive")
    if not train_examples or not validation_examples:
        raise ValueError("training and validation examples must be nonempty")
    device = device or default_device()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        id2label={0: "ham", 1: "phishing"},
        label2id={"ham": 0, "phishing": 1},
        # MPS scaled_dot_product_attention does not support training dropout.
        attn_implementation="eager" if device.type == "mps" else None,
    )
    if trainable_layers is not None:
        layers = model.roberta.encoder.layer
        if not 0 <= trainable_layers <= len(layers):
            raise ValueError(f"trainable_layers must be between 0 and {len(layers)}")
        model.roberta.requires_grad_(False)
        for layer in layers[len(layers) - trainable_layers :]:
            layer.requires_grad_(True)

    model.to(device)
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    print(
        f"Teacher: {device}, trainable weights: {sum(p.numel() for p in trainable_parameters):,}"
        f" / {model.num_parameters():,}, microbatch: {batch_size}, accumulation: {gradient_accumulation}",
        flush=True,
    )
    optimizer = torch.optim.AdamW(trainable_parameters, lr=learning_rate)
    class_counts = torch.tensor(
        [sum(example.label == label for example in train_examples) for label in (0, 1)],
        dtype=torch.float,
        device=device,
    )
    class_weights = class_counts.sum() / (2 * class_counts.clamp_min(1))
    history: list[dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss = torch.zeros((), device=device)
        total_weight = torch.zeros((), device=device)
        accumulated_weight = torch.zeros((), device=device)
        loader = _batches(train_examples, batch_size, shuffle=True)
        for step, batch in enumerate(loader, start=1):
            encoded = tokenizer(
                [example.text for example in batch],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            labels = torch.tensor([example.label for example in batch], device=device)
            logits = model(**encoded).logits
            # Normalize by the total class weight of the optimizer batch, including
            # when the last group is short or microbatches contain only one class.
            loss = F.cross_entropy(logits, labels, weight=class_weights, reduction="sum")
            loss.backward()
            batch_weight = class_weights[labels].sum()
            accumulated_weight.add_(batch_weight)
            if step % gradient_accumulation == 0 or step == len(loader):
                for parameter in trainable_parameters:
                    if parameter.grad is not None:
                        parameter.grad.div_(accumulated_weight)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                accumulated_weight.zero_()
            total_loss.add_(loss.detach())
            total_weight.add_(batch_weight)
            if step % 100 == 0:
                print(f"epoch={epoch} step={step}/{len(loader)}", flush=True)
        metrics = evaluate_xlmr(model, tokenizer, validation_examples, batch_size, max_length, device)
        history.append({"epoch": float(epoch), "loss": (total_loss / total_weight).item(), **metrics})
        print(f"epoch={epoch} loss={history[-1]['loss']:.4f} macro_f1={metrics['macro_f1']:.4f}", flush=True)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output, safe_serialization=True)
    tokenizer.save_pretrained(output)
    return history


@torch.no_grad()
def evaluate_xlmr(model, tokenizer, examples, batch_size, max_length, device) -> dict[str, float]:
    from .training import metrics_from_predictions

    model.eval()
    predictions: list[int] = []
    targets: list[int] = []
    for batch in _batches(examples, batch_size, shuffle=False):
        encoded = tokenizer(
            [example.text for example in batch], padding=True, truncation=True,
            max_length=max_length, return_tensors="pt"
        ).to(device)
        predictions.extend(model(**encoded).logits.argmax(dim=1).cpu().tolist())
        targets.extend(example.label for example in batch)
    return metrics_from_predictions(targets, predictions)


@torch.no_grad()
def cache_teacher_logits(
    examples: list[Example],
    model_dir: str | Path,
    output_path: str | Path,
    batch_size: int = 4,
    max_length: int = 128,
    device: torch.device | None = None,
) -> dict[str, torch.Tensor]:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = device or default_device()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()
    result: dict[str, torch.Tensor] = {}
    for batch in _batches(examples, batch_size, shuffle=False):
        encoded = tokenizer(
            [example.text for example in batch], padding=True, truncation=True,
            max_length=max_length, return_tensors="pt"
        ).to(device)
        logits = model(**encoded).logits.cpu()
        for example, row in zip(batch, logits, strict=True):
            result[text_key(example.text)] = row
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, output)
    return result

