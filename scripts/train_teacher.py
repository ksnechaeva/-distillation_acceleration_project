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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw/SMSSpamCollection")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    seed_everything(args.seed)
    train, validation = stratified_split(load_tsv(args.data), seed=args.seed)
    train_loader = DataLoader(SMSDataset(train), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(SMSDataset(validation), batch_size=args.batch_size)
    config = CharCNNConfig(embedding_dim=32, channels=128, hidden_dim=128)
    model = CharCNN(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    for epoch in range(1, args.epochs + 1):
        loss = run_epoch(model, train_loader, optimizer=optimizer)
        metrics = classification_metrics(model, val_loader)
        print(f"epoch={epoch} loss={loss:.4f} macro_f1={metrics['macro_f1']:.4f}")
    output = ROOT / "artifacts/teacher.pt"
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": config.to_dict(), "state_dict": model.state_dict()}, output)
    save_json(classification_metrics(model, val_loader), ROOT / "artifacts/teacher_metrics.json")
    print(f"saved {output} ({model.parameter_count():,} parameters)")


if __name__ == "__main__":
    main()

