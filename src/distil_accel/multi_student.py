from __future__ import annotations

from collections.abc import Mapping

import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .data import Example
from .model import CharCNN, CharCNNConfig
from .patterns import SPECIALISTS, pattern_routes, routed_text
from .text import encode_utf8
from .training import distillation_loss, metrics_from_predictions
from .xlmr_teacher import text_key


class SpecialistDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        examples: list[Example],
        teacher_logits: Mapping[str, torch.Tensor],
        specialist: str,
        max_length: int = 160,
    ) -> None:
        if specialist not in SPECIALISTS:
            raise ValueError(f"unknown specialist: {specialist}")
        if specialist == "semantic":
            self.examples = examples
        else:
            self.examples = [e for e in examples if specialist in pattern_routes(e.text)]
        if not self.examples:
            raise ValueError(f"no routed examples for specialist {specialist}")
        self.teacher_logits = teacher_logits
        self.specialist = specialist
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.examples)

    def balanced_sampler(self) -> WeightedRandomSampler:
        counts = {
            label: sum(example.label == label for example in self.examples)
            for label in (0, 1)
        }
        if min(counts.values()) == 0:
            raise ValueError(
                f"specialist {self.specialist} has only one class: {counts}"
            )
        weights = [1.0 / counts[example.label] for example in self.examples]
        return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        example = self.examples[index]
        logits = self.teacher_logits[text_key(example.text)]
        return (
            encode_utf8(routed_text(example.text, self.specialist), self.max_length),
            torch.tensor(example.label),
            logits.float(),
        )


def create_students(
    channels: Mapping[str, int] | None = None,
    max_length: int = 160,
) -> dict[str, CharCNN]:
    channels = channels or {"url": 24, "obfuscation": 24, "numeric": 24, "semantic": 48}
    return {
        name: CharCNN(
            CharCNNConfig(
                max_length=max_length,
                embedding_dim=12 if name != "semantic" else 16,
                channels=channels[name],
                hidden_dim=16 if name != "semantic" else 32,
            )
        )
        for name in SPECIALISTS
    }


def train_specialist(
    model: CharCNN,
    dataset: SpecialistDataset,
    epochs: int = 8,
    batch_size: int = 64,
    alpha: float = 0.7,
    temperature: float = 4.0,
    learning_rate: float = 2e-3,
) -> list[float]:
    loader = DataLoader(
        dataset, batch_size=batch_size, sampler=dataset.balanced_sampler()
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    history: list[float] = []
    for _ in range(epochs):
        model.train()
        total_loss = 0.0
        total = 0
        for token_ids, labels, teacher_logits in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = distillation_loss(
                model(token_ids), teacher_logits, labels, alpha, temperature
            )
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)
            total += len(labels)
        history.append(total_loss / total)
    return history


@torch.no_grad()
def ensemble_probabilities(
    models: Mapping[str, CharCNN], examples: list[Example], max_length: int = 160
) -> torch.Tensor:
    """Use maximum phishing probability across active routes; semantic is fallback."""
    result = torch.zeros(len(examples))
    for index, example in enumerate(examples):
        probabilities: list[torch.Tensor] = []
        for specialist in pattern_routes(example.text):
            token_ids = encode_utf8(
                routed_text(example.text, specialist), max_length
            ).unsqueeze(0)
            model = models[specialist].eval()
            probabilities.append(model(token_ids).softmax(dim=1)[0, 1])
        result[index] = torch.stack(probabilities).amax()
    return result


def ensemble_metrics(
    models: Mapping[str, CharCNN], examples: list[Example], threshold: float = 0.5
) -> dict[str, float]:
    probabilities = ensemble_probabilities(models, examples)
    predictions = (probabilities >= threshold).long().tolist()
    return metrics_from_predictions([example.label for example in examples], predictions)


def route_coverage(examples: list[Example]) -> dict[str, dict[str, int]]:
    coverage = {name: {"total": 0, "positive": 0, "negative": 0} for name in SPECIALISTS}
    for example in examples:
        for name in pattern_routes(example.text):
            coverage[name]["total"] += 1
            coverage[name]["positive" if example.label else "negative"] += 1
    return coverage

