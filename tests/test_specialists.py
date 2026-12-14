import torch
from torch.utils.data import DataLoader

from distil_accel.activation_pruning import collect_channel_activations, structured_prune_channels
from distil_accel.data import Example
from distil_accel.model import CharCNN, CharCNNConfig
from distil_accel.multi_student import SpecialistDataset, ensemble_metrics
from distil_accel.patterns import pattern_routes, routed_text
from distil_accel.xlmr_teacher import text_key


def test_pattern_router_and_extractors() -> None:
    text = "Срочно подтвердите k0d 123456: https://sber-check.ru"
    assert set(pattern_routes(text)) == {"url", "obfuscation", "numeric"}
    assert "https://" in routed_text(text, "url")
    assert "123456" in routed_text(text, "numeric")


def test_structured_pruning_reduces_real_model_shape() -> None:
    examples = [Example("visit https://bad.ru 12345", 1), Example("call 12345", 0)]
    logits = {text_key(e.text): torch.tensor([0.0, 1.0]) for e in examples}
    dataset = SpecialistDataset(examples, logits, "numeric", max_length=40)
    assert dataset.balanced_sampler().num_samples == len(dataset)
    loader = DataLoader(dataset, batch_size=2)
    model = CharCNN(CharCNNConfig(max_length=40, channels=8, hidden_dim=8))
    activations = collect_channel_activations(model, loader)
    pruned, kept = structured_prune_channels(model, activations, keep_ratio=0.5)
    assert len(kept) == 4
    assert pruned.features[0].out_channels == 4
    assert pruned.features[2].in_channels == 4
    assert pruned.parameter_count() < model.parameter_count()

