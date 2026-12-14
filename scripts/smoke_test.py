#!/usr/bin/env python3
from __future__ import annotations

import torch

from distil_accel.model import CharCNN, CharCNNConfig
from distil_accel.text import batch_encode
from distil_accel.training import distillation_loss


def main() -> None:
    texts = ["Your card is blocked. Verify: http://bad.example", "Dinner at 8?"]
    labels = torch.tensor([1, 0])
    tokens = batch_encode(texts)
    teacher = CharCNN(CharCNNConfig(channels=64, hidden_dim=64))
    student = CharCNN(CharCNNConfig(channels=16, hidden_dim=16))
    teacher_logits = teacher(tokens).detach()
    student_logits = student(tokens)
    loss = distillation_loss(student_logits, teacher_logits, labels, 0.7, 4.0)
    loss.backward()
    print(f"ok: loss={loss.item():.4f}, student_parameters={student.parameter_count():,}")


if __name__ == "__main__":
    main()

