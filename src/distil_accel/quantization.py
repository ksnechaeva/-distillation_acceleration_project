"""Static 8-bit quantization of CharCNN for CPU evaluation."""

from collections.abc import Mapping
from copy import deepcopy
from io import BytesIO

import torch
from torch import nn
from torch.ao import quantization as aq
from torch.utils.data import DataLoader

from .model import CharCNN


class _PTQCharCNN(nn.Module):
    def __init__(self, source: CharCNN) -> None:
        super().__init__()
        model = deepcopy(source).cpu().eval()
        self.embedding = model.embedding
        self.quant = aq.QuantStub()
        self.features = model.features
        pooling = {"max": nn.MaxPool2d, "mean": nn.AvgPool2d}[model.config.pool]
        self.pool = pooling((1, model.config.max_length))
        self.classifier = model.classifier
        self.dequant = aq.DeQuantStub()

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        x = self.embedding(token_ids).transpose(1, 2).contiguous()
        x = self.features(self.quant(x))
        x = self.pool(x.unsqueeze(2)).flatten(1)
        return self.dequant(self.classifier(x))


@torch.no_grad()
def quantize_charcnn(model: CharCNN, calibration: DataLoader, backend: str) -> nn.Module:
    """Calibrate a copy on train data and convert its Conv1d and Linear layers."""
    if backend == "none" or backend not in torch.backends.quantized.supported_engines:
        raise ValueError(f"Quantized CPU backend unavailable: {backend}")
    if not len(calibration.dataset):
        raise ValueError("INT8 calibration requires training examples")
    torch.backends.quantized.engine = backend

    prepared = _PTQCharCNN(model).eval()
    aq.fuse_modules(
        prepared,
        [["features.0", "features.1"], ["features.2", "features.3"],
         ["classifier.0", "classifier.1"]],
        inplace=True,
    )
    prepared.qconfig = aq.get_default_qconfig(backend)
    # Byte lookup has integer indices, 8-bit weights, and FP32 output.
    prepared.embedding.qconfig = aq.float_qparams_weight_only_qconfig
    aq.prepare(prepared, inplace=True)
    for token_ids, *_ in calibration:
        prepared(token_ids.cpu())
    return aq.convert(prepared, inplace=True)


def state_dict_kib(models: Mapping[str, nn.Module]) -> float:
    """Measure a single archive containing the given models' state dicts."""
    buffer = BytesIO()
    torch.save({name: model.state_dict() for name, model in models.items()}, buffer)
    return buffer.getbuffer().nbytes / 1024
