#!/usr/bin/env python3
"""Export the pruned single-student checkpoint and its smoke tests for ESP32-S3."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import random

import torch
from torch import nn
from torch.utils.data import DataLoader

from distil_accel.data import load_tsv, stratified_split
from distil_accel.model import CharCNN, CharCNNConfig
from distil_accel.text import batch_encode
from distil_accel.training import metrics_from_predictions
from distil_accel.xlmr_teacher import text_key

ROOT = Path(__file__).resolve().parents[1]
CASES = (
    "Can you pick up milk on your way home?",
    "Your appointment has been moved to tomorrow morning.",
    "You won a cash prize. Reply to claim it today.",
    "Пожалуйста, перезвони, когда освободишься.",
    "",
    "A" * 159 + "я",
)


class EmbeddedCharCNN(nn.Module):
    """The CNN after the byte lookup, with 1-D kernels lifted to height 1."""

    def __init__(self, model: CharCNN) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        for layer in model.features:
            if isinstance(layer, nn.Conv1d):
                conv = nn.Conv2d(
                    layer.in_channels, layer.out_channels, (1, layer.kernel_size[0]),
                    padding=(0, layer.padding[0]),
                )
                with torch.no_grad():
                    conv.weight.copy_(layer.weight.unsqueeze(2))
                    conv.bias.copy_(layer.bias)
                layers.append(conv)
            else:
                layers.append(deepcopy(layer))
        self.features = nn.Sequential(*layers)
        pool = {"max": nn.MaxPool2d, "mean": nn.AvgPool2d}[model.config.pool]
        self.pool = pool((1, model.config.max_length))
        self.classifier = deepcopy(model.classifier)

    def forward(self, embedded: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(embedded)).flatten(1))


def write_smoke_cases(path: Path, logits: list[list[float]], config: CharCNNConfig) -> None:
    lines = [
        "#pragma once", "#include <cstddef>", "#include <cstdint>",
        f"inline constexpr size_t kMaxBytes = {config.max_length};",
        f"inline constexpr size_t kEmbeddingDim = {config.embedding_dim};",
        "struct SmokeCase { const uint8_t* bytes; size_t length; float expected[2]; };",
    ]
    for i, text in enumerate(CASES):
        byte_list = ", ".join(str(value) for value in text.encode("utf-8")) or "0"
        lines.append(f"inline constexpr uint8_t smoke_{i}[] = {{{byte_list}}};")
    lines.append("inline constexpr SmokeCase kSmokeCases[] = {")
    for i, (text, values) in enumerate(zip(CASES, logits, strict=True)):
        lines.append(
            f"    {{smoke_{i}, {len(text.encode('utf-8'))}, "
            f"{{{values[0]:.9e}f, {values[1]:.9e}f}}}},"
        )
    lines.extend(["};", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


@torch.no_grad()
def main() -> None:
    from esp_ppq.api import espdl_quantize_onnx
    from esp_ppq.executor import TorchExecutor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "artifacts/dedup_with_extra/pruned_single_student.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "firmware/generated")
    parser.add_argument("--calibration-count", type=int, default=128)
    args = parser.parse_args()
    if args.calibration_count < 8:
        parser.error("--calibration-count must be at least 8")
    torch.set_num_threads(2)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = CharCNNConfig(**state["config"])
    model = CharCNN(config).eval()
    model.load_state_dict(state["state_dict"])
    cnn = EmbeddedCharCNN(model).eval()

    def embedded(texts: list[str]) -> torch.Tensor:
        ids = batch_encode(texts, config.max_length)
        return model.embedding(ids).transpose(1, 2).unsqueeze(2).contiguous()

    cases = embedded(list(CASES))
    torch.testing.assert_close(cnn(cases), model(batch_encode(list(CASES), config.max_length)))
    train, raw_val = stratified_split(load_tsv(ROOT / "data/raw/SMSSpamCollection"))
    seen = {text_key(row.text) for row in train}
    val = []
    for row in raw_val:
        key = text_key(row.text)
        if key not in seen:
            val.append(row)
            seen.add(key)
    rng = random.Random(42)
    calibration = []
    for label in (0, 1):
        candidates = [row.text for row in train if row.label == label]
        calibration.extend(rng.sample(candidates, min(len(candidates), args.calibration_count // 2)))
    rng.shuffle(calibration)

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    onnx_path = output / "student.onnx"
    espdl_path = output / "student.espdl"
    torch.onnx.export(
        cnn, (cases[:1],), str(onnx_path), input_names=["embedding"],
        output_names=["logits"], opset_version=18, dynamo=False,
    )
    graph = espdl_quantize_onnx(
        onnx_import_file=str(onnx_path), espdl_export_file=str(espdl_path),
        calib_dataloader=DataLoader(embedded(calibration), batch_size=1),
        calib_steps=len(calibration), input_shape=list(cases[:1].shape), inputs=[cases[:1]],
        target="esp32s3", quant_type="w8a8", device="cpu", export_test_values=True,
        error_report=False, verbose=0,
    )

    executor = TorchExecutor(graph=graph, device="cpu")
    # ESP-PPQ can expose either layout at the exported input.
    input_shape = tuple(next(iter(graph.inputs.values())).shape)

    def predict(inputs: torch.Tensor) -> torch.Tensor:
        if input_shape == (1, 1, config.max_length, config.embedding_dim):
            inputs = inputs.permute(0, 2, 3, 1).contiguous()
        return executor.forward(inputs)[0].reshape(-1, config.num_classes)

    expected = [predict(row.unsqueeze(0))[0].tolist() for row in cases]
    write_smoke_cases(output / "smoke_cases.hpp", expected, config)
    embedding_path = output / "embedding.bin"
    embedding_path.write_bytes(model.embedding.weight.detach().numpy().astype("<f4").tobytes())

    labels = [row.label for row in val]
    preds = [int(predict(embedded([row.text])).argmax()) for row in val]
    metrics = metrics_from_predictions(labels, preds)
    teacher_logits = torch.load(ROOT / "artifacts/xlmr_logits.pt", map_location="cpu", weights_only=True)
    teacher_predictions = [int(teacher_logits[text_key(row.text)].argmax()) for row in val]
    teacher_metrics = metrics_from_predictions(labels, teacher_predictions)
    report = {
        "checkpoint": str(args.checkpoint), "target": "esp32s3", "quant_type": "w8a8",
        "espdl_bytes": espdl_path.stat().st_size, "embedding_bytes": embedding_path.stat().st_size,
        "calibration_sms": len(calibration), "validation_sms": len(val),
        "student_esp_ppq": metrics, "teacher": teacher_metrics,
        "macro_f1_drop_pp": 100 * (teacher_metrics["macro_f1"] - metrics["macro_f1"]),
    }
    (output / "export_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
