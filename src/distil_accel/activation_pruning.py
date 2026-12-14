from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from .model import CharCNN, CharCNNConfig


@torch.no_grad()
def collect_channel_activations(
    model: CharCNN, loader: DataLoader, max_batches: int | None = None
) -> dict[str, torch.Tensor]:
    """Mean absolute activation per Conv1D output channel."""
    sums: dict[str, torch.Tensor] = {}
    counts: dict[str, int] = {}
    handles = []

    def hook(name: str):
        def capture(_module, _inputs, output):
            value = output.detach().abs().sum(dim=(0, 2)).cpu()
            sums[name] = sums.get(name, torch.zeros_like(value)) + value
            counts[name] = counts.get(name, 0) + output.shape[0] * output.shape[2]
        return capture

    handles.append(model.features[0].register_forward_hook(hook("conv1")))
    handles.append(model.features[2].register_forward_hook(hook("conv2")))
    model.eval()
    try:
        for batch_index, batch in enumerate(loader):
            model(batch[0])
            if max_batches is not None and batch_index + 1 >= max_batches:
                break
    finally:
        for handle in handles:
            handle.remove()
    return {name: sums[name] / counts[name] for name in sums}


def combined_importance(activations: Mapping[str, torch.Tensor]) -> torch.Tensor:
    normalized = [values / values.mean().clamp_min(1e-12) for values in activations.values()]
    return torch.stack(normalized).mean(dim=0)


def structured_prune_channels(
    model: CharCNN, activations: Mapping[str, torch.Tensor], keep_ratio: float
) -> tuple[CharCNN, torch.Tensor]:
    """Physically remove shared Conv1D channels and shrink following dense tensors."""
    if not 0 < keep_ratio <= 1:
        raise ValueError("keep_ratio must be in (0, 1]")
    old_channels = model.config.channels
    keep_count = max(1, round(old_channels * keep_ratio))
    keep = combined_importance(activations).topk(keep_count).indices.sort().values
    config = CharCNNConfig(
        max_length=model.config.max_length,
        vocab_size=model.config.vocab_size,
        embedding_dim=model.config.embedding_dim,
        channels=keep_count,
        hidden_dim=model.config.hidden_dim,
        pool=model.config.pool,
        num_classes=model.config.num_classes,
    )
    pruned = CharCNN(config)
    with torch.no_grad():
        pruned.embedding.weight.copy_(model.embedding.weight)
        pruned.features[0].weight.copy_(model.features[0].weight[keep])
        pruned.features[0].bias.copy_(model.features[0].bias[keep])
        pruned.features[2].weight.copy_(model.features[2].weight[keep][:, keep, :])
        pruned.features[2].bias.copy_(model.features[2].bias[keep])
        pruned.classifier[0].weight.copy_(model.classifier[0].weight[:, keep])
        pruned.classifier[0].bias.copy_(model.classifier[0].bias)
        pruned.classifier[2].load_state_dict(model.classifier[2].state_dict())
    return pruned, keep


def plot_activation_bars(
    activations: Mapping[str, Mapping[str, torch.Tensor]], output_path: str | Path
) -> None:
    names = list(activations)
    figure, axes = plt.subplots(len(names), 1, figsize=(11, 2.7 * len(names)), squeeze=False)
    for axis, name in zip(axes[:, 0], names, strict=True):
        score = combined_importance(activations[name])
        axis.bar(range(len(score)), score.numpy(), width=0.8)
        axis.set(title=f"{name}: channel importance", xlabel="channel", ylabel="normalized |activation|")
        axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def plot_activation_heatmap(
    activations: Mapping[str, Mapping[str, torch.Tensor]], output_path: str | Path
) -> None:
    names = list(activations)
    width = max(len(combined_importance(activations[name])) for name in names)
    matrix = torch.full((len(names), width), float("nan"))
    for row, name in enumerate(names):
        score = combined_importance(activations[name])
        matrix[row, : len(score)] = score
    figure, axis = plt.subplots(figsize=(12, 1.1 + 0.65 * len(names)))
    image = axis.imshow(matrix.numpy(), aspect="auto", cmap="magma")
    axis.set(yticks=range(len(names)), yticklabels=names, xlabel="channel", title="Specialist activation importance")
    figure.colorbar(image, ax=axis, label="normalized |activation|")
    figure.tight_layout()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)

