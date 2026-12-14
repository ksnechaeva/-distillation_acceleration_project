#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from distil_accel.activation_pruning import (
    collect_channel_activations,
    plot_activation_bars,
    plot_activation_heatmap,
    structured_prune_channels,
)
from distil_accel.data import load_tsv, stratified_split
from distil_accel.multi_student import (
    SpecialistDataset,
    create_students,
    ensemble_metrics,
    train_specialist,
)
from distil_accel.patterns import SPECIALISTS
from distil_accel.training import save_json, seed_everything

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw/SMSSpamCollection")
    parser.add_argument("--logits", type=Path, default=ROOT / "artifacts/xlmr_logits.pt")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--recovery-epochs", type=int, default=3)
    parser.add_argument("--alpha", type=float, default=0.7)
    parser.add_argument("--temperature", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    seed_everything(args.seed)
    examples = load_tsv(args.data)
    train, validation = stratified_split(examples, seed=args.seed)
    teacher_logits = torch.load(args.logits, map_location="cpu", weights_only=True)
    students = create_students()
    datasets: dict[str, SpecialistDataset] = {}
    activations = {}
    for name in SPECIALISTS:
        dataset = SpecialistDataset(train, teacher_logits, name)
        datasets[name] = dataset
        train_specialist(
            students[name], dataset, args.epochs, alpha=args.alpha,
            temperature=args.temperature
        )
        activations[name] = collect_channel_activations(
            students[name], DataLoader(dataset, batch_size=64)
        )
    plots = ROOT / "artifacts/plots"
    plot_activation_bars(activations, plots / "activation_bars.png")
    plot_activation_heatmap(activations, plots / "activation_heatmap.png")
    keep_ratios = {"url": 0.35, "obfuscation": 0.50, "numeric": 0.35, "semantic": 0.60}
    pruned = {}
    kept_channels = {}
    for name in SPECIALISTS:
        pruned[name], kept = structured_prune_channels(
            students[name], activations[name], keep_ratios[name]
        )
        kept_channels[name] = kept.tolist()
        train_specialist(
            pruned[name], datasets[name], args.recovery_epochs,
            alpha=args.alpha, temperature=args.temperature, learning_rate=8e-4
        )
    before_parameters = sum(model.parameter_count() for model in students.values())
    after_parameters = sum(model.parameter_count() for model in pruned.values())
    comparison = {
        "before": {
            "metrics": ensemble_metrics(students, validation),
            "parameters": before_parameters,
        },
        "after": {
            "metrics": ensemble_metrics(pruned, validation),
            "parameters": after_parameters,
        },
        "parameter_reduction": 1 - after_parameters / before_parameters,
        "keep_ratios": keep_ratios,
        "kept_channels": kept_channels,
    }
    save_json(comparison, ROOT / "artifacts/multistudent_pruning_comparison.json")
    torch.save(
        {
            name: {"config": model.config.to_dict(), "state_dict": model.state_dict()}
            for name, model in pruned.items()
        },
        ROOT / "artifacts/pruned_students.pt",
    )
    print(comparison)


if __name__ == "__main__":
    main()

