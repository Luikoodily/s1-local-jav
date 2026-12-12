"""Frozen encoder pooling. The caller must not train this module."""

from __future__ import annotations

import torch


def mean_pool(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Masked mean of token states, then L2 normalize. Padding is ignored."""

    weights = attention_mask.unsqueeze(-1).to(dtype=hidden.dtype)
    summed = (hidden * weights).sum(dim=1)
    denom = weights.sum(dim=1).clamp(min=1.0)
    pooled = summed / denom
    return torch.nn.functional.normalize(pooled, p=2, dim=1)


@torch.no_grad()
def embed_texts(
    texts: list[str] | tuple[str, ...],
    tokenizer,
    model,
    *,
    batch_size: int,
    max_length: int,
    device: torch.device,
) -> torch.Tensor:
    """Embed texts with a frozen model. Gradients stay off."""

    if model.training:
        raise RuntimeError("encoder must be in eval mode")
    model.eval()
    pieces: list[torch.Tensor] = []
    for start in range(0, len(texts), batch_size):
        batch = list(texts[start : start + batch_size])
        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        hidden = model(**encoded).last_hidden_state
        pieces.append(mean_pool(hidden, encoded["attention_mask"]).cpu())
    if not pieces:
        raise RuntimeError("no texts to embed")
    return torch.cat(pieces, dim=0)
