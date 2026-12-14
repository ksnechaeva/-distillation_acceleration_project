from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import torch
from torch import nn


@dataclass(frozen=True)
class CharCNNConfig:
    max_length: int = 160
    vocab_size: int = 257  # padding + all UTF-8 byte values
    embedding_dim: int = 16
    channels: int = 32
    hidden_dim: int = 32
    pool: str = "max"
    num_classes: int = 2

    def to_dict(self) -> dict[str, int | str]:
        return asdict(self)


class CharCNN(nn.Module):
    def __init__(self, config: CharCNNConfig) -> None:
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(
            config.vocab_size, config.embedding_dim, padding_idx=0
        )
        self.features = nn.Sequential(
            nn.Conv1d(config.embedding_dim, config.channels, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(config.channels, config.channels, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(config.channels, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, config.num_classes),
        )

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        x = self.embedding(token_ids).transpose(1, 2)
        x = self.features(x)
        if self.config.pool == "max":
            x = torch.amax(x, dim=2)
        elif self.config.pool == "mean":
            x = torch.mean(x, dim=2)
        else:
            raise ValueError(f"unsupported pool: {self.config.pool}")
        return self.classifier(x)

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


def closest_channel_config(
    config: CharCNNConfig, target_parameters: int, max_channels: int
) -> CharCNNConfig:
    """Match a parameter budget by varying only the number of Conv1d channels."""
    with torch.device("meta"):
        return min(
            (replace(config, channels=count) for count in range(1, max_channels + 1)),
            key=lambda candidate: abs(CharCNN(candidate).parameter_count() - target_parameters),
        )

