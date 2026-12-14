#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from distil_accel.data import SMSDataset, load_tsv, stratified_split
from distil_accel.model import CharCNN, CharCNNConfig
from distil_accel.training import classification_metrics, run_epoch, save_json, seed_everything

ROOT = Path(__file__).resolve().parents[1]


def load_model(path: Path) -> CharCNN:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = CharCNN(CharCNNConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["state_dict"])
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw/SMSSpamCollection")
    parser.add_argument("--teacher", type=Path, default=ROOT / "artifacts/teacher.pt")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--alpha", type=float, default=0.7)
    parser.add_argument("--temperature", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0 <= args.alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")
    seed_everything(args.seed)
    train, validation = stratified_split(load_tsv(args.data), seed=args.seed)
    train_loader = DataLoader(SMSDataset(train), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(SMSDataset(validation), batch_size=args.batch_size)
    teacher = load_model(args.teacher)
    config = CharCNNConfig(embedding_dim=16, channels=32, hidden_dim=32)
    student = CharCNN(config)
    optimizer = torch.optim.AdamW(student.parameters(), lr=2e-3, weight_decay=1e-4)
    for epoch in range(1, args.epochs + 1):
        loss = run_epoch(
            student, train_loader, optimizer, teacher, args.alpha, args.temperature
        )
        metrics = classification_metrics(student, val_loader)
        print(f"epoch={epoch} loss={loss:.4f} macro_f1={metrics['macro_f1']:.4f}")
    output = ROOT / "artifacts/student.pt"
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": config.to_dict(), "state_dict": student.state_dict()}, output)
    scripted = torch.jit.trace(student.eval(), torch.zeros(1, config.max_length, dtype=torch.long))
    scripted.save(str(ROOT / "artifacts/student_torchscript.pt"))
    metrics = classification_metrics(student, val_loader)
    metrics.update({"parameters": student.parameter_count(), "alpha": args.alpha, "temperature": args.temperature})
    save_json(metrics, ROOT / "artifacts/student_metrics.json")
    print(f"saved {output} ({student.parameter_count():,} parameters)")


if __name__ == "__main__":
    main()

