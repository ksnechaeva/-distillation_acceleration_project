from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Dataset

from .text import encode_utf8


@dataclass(frozen=True)
class Example:
    text: str
    label: int


def load_tsv(path: str | Path) -> list[Example]:
    examples: list[Example] = []
    with Path(path).open(encoding="utf-8") as stream:
        for row in csv.reader(stream, delimiter="\t"):
            if len(row) < 2:
                continue
            label = 1 if row[0].strip().lower() in {"spam", "phishing", "1"} else 0
            examples.append(Example(text="\t".join(row[1:]), label=label))
    if not examples:
        raise ValueError(f"no examples found in {path}")
    return examples


def stratified_split(
    examples: list[Example], seed: int = 42, train_fraction: float = 0.8
) -> tuple[list[Example], list[Example]]:
    rng = random.Random(seed)
    by_label: dict[int, list[Example]] = {}
    for example in examples:
        by_label.setdefault(example.label, []).append(example)
    train: list[Example] = []
    validation: list[Example] = []
    for group in by_label.values():
        rng.shuffle(group)
        cut = int(len(group) * train_fraction)
        train.extend(group[:cut])
        validation.extend(group[cut:])
    rng.shuffle(train)
    rng.shuffle(validation)
    return train, validation


class SMSDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self, examples: list[Example], max_length: int = 160) -> None:
        self.examples = examples
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        example = self.examples[index]
        return encode_utf8(example.text, self.max_length), torch.tensor(example.label)

