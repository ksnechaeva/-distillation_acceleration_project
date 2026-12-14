from __future__ import annotations

import torch


def encode_utf8(text: str, max_length: int = 160) -> torch.Tensor:
    """Encode text as byte IDs; zero is padding and byte values are shifted by 1."""
    raw = text.encode("utf-8", errors="replace")[:max_length]
    ids = [value + 1 for value in raw]
    ids.extend([0] * (max_length - len(ids)))
    return torch.tensor(ids, dtype=torch.long)


def batch_encode(texts: list[str], max_length: int = 160) -> torch.Tensor:
    return torch.stack([encode_utf8(text, max_length) for text in texts])

