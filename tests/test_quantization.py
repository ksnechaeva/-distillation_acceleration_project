import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from distil_accel.model import CharCNN, CharCNNConfig, closest_channel_config
from distil_accel.quantization import quantize_charcnn


def test_single_pruning_budget_matches_nearest_width() -> None:
    config = closest_channel_config(CharCNNConfig(channels=87), 22_441, max_channels=87)
    assert config.channels == 61
    assert CharCNN(config).parameter_count() == 22_327


@pytest.mark.parametrize("pool", ["max", "mean"])
def test_static_quantization_supports_charcnn_pooling(pool: str) -> None:
    engines = torch.backends.quantized.supported_engines
    backend = next((name for name in ("qnnpack", "x86") if name in engines), None)
    if backend is None:
        pytest.skip("No supported 8-bit CPU backend")
    model = CharCNN(CharCNNConfig(max_length=24, channels=8, hidden_dim=8, pool=pool))
    tokens = torch.randint(0, 257, (4, 24))
    calibration = DataLoader(TensorDataset(tokens), batch_size=2)
    quantized = quantize_charcnn(model, calibration, backend)

    assert model.features[0].weight.dtype == torch.float32
    assert quantized.features[0].weight().dtype == torch.qint8
    assert quantized.classifier[0].weight().dtype == torch.qint8
    assert quantized.embedding.weight().dtype == torch.quint8
    assert quantized(tokens[:1]).shape == (1, 2)
    assert torch.isfinite(quantized(tokens)).all()
