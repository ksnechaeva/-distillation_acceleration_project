import torch

from distil_accel.data import Example, stratified_split
from distil_accel.model import CharCNN, CharCNNConfig
from distil_accel.text import batch_encode, encode_utf8
from distil_accel.training import distillation_loss


def test_encoding_has_fixed_length_and_utf8_bytes() -> None:
    encoded = encode_utf8("Привет", max_length=32)
    assert encoded.shape == (32,)
    assert encoded[0].item() != 0
    assert encoded[-1].item() == 0


def test_model_and_distillation_backward() -> None:
    tokens = batch_encode(["verify account at http://x", "hello"], max_length=40)
    labels = torch.tensor([1, 0])
    teacher = CharCNN(CharCNNConfig(max_length=40, channels=16, hidden_dim=16))
    student = CharCNN(CharCNNConfig(max_length=40, channels=8, hidden_dim=8))
    loss = distillation_loss(student(tokens), teacher(tokens).detach(), labels, 0.7, 4.0)
    loss.backward()
    assert torch.isfinite(loss)


def test_stratified_split_keeps_both_labels() -> None:
    examples = [Example(str(i), i % 2) for i in range(20)]
    train, validation = stratified_split(examples, seed=1)
    assert {item.label for item in train} == {0, 1}
    assert {item.label for item in validation} == {0, 1}

