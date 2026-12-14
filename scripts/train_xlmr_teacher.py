#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from distil_accel.data import load_tsv, stratified_split
from distil_accel.training import save_json, seed_everything
from distil_accel.xlmr_teacher import cache_teacher_logits, fine_tune_xlmr

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw/SMSSpamCollection")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation", type=int, default=16)
    parser.add_argument("--trainable-layers", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"))
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    seed_everything(args.seed)
    examples = load_tsv(args.data)
    train, validation = stratified_split(examples, seed=args.seed)
    model_dir = ROOT / "artifacts/xlmr_teacher"
    device = torch.device(args.device) if args.device else None
    history = fine_tune_xlmr(
        train, validation, model_dir, epochs=args.epochs,
        batch_size=args.batch_size, gradient_accumulation=args.gradient_accumulation,
        max_length=args.max_length, trainable_layers=args.trainable_layers, device=device,
    )
    save_json({"history": history}, ROOT / "artifacts/xlmr_history.json")
    cache_teacher_logits(
        examples, model_dir, ROOT / "artifacts/xlmr_logits.pt",
        max_length=args.max_length, device=device,
    )


if __name__ == "__main__":
    main()

