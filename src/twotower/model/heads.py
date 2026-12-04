from __future__ import annotations

import contextlib

import torch
from torch import nn

from twotower.retrieval.similarity import max_prior_retrieval_score


def _fp32_autocast_off(device: torch.device) -> contextlib.AbstractContextManager[None]:
    if torch.amp.is_autocast_available(device.type):
        return torch.autocast(device_type=device.type, enabled=False)
    return contextlib.nullcontext()


class ClassificationHead(nn.Module):
    """Per-patch linear classification probe: LayerNorm(D) -> Linear(D, K) returning fp32 logits (R-HD-1)."""

    def __init__(self, dim: int, num_classes: int) -> None:
        super().__init__()
        if dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim}.")
        if num_classes < 1:
            raise ValueError(f"num_classes must be >= 1, got {num_classes}.")
        self.dim = dim
        self.num_classes = num_classes
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, num_classes)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Classify patch tokens `[B, M, D]` -> `[B, M, K]` fp32 logits."""
        if tokens.shape[-1] != self.dim:
            raise ValueError(
                f"ClassificationHead expects last dim {self.dim}, got shape {tuple(tokens.shape)}."
            )
        weight_dtype = self.norm.weight.dtype
        with _fp32_autocast_off(tokens.device):
            x = tokens.to(dtype=weight_dtype)
            return self.proj(self.norm(x)).float()


def compute_retrieval_scores(
    live_raw_features: torch.Tensor,
    prior_raw_features: torch.Tensor,
    prior_valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fixed, untrained fp32 retrieval score s_i = max_j <f_hat_i, g_hat_j> (R-HD-2, R-BE-6).

    Delegates directly to `twotower.retrieval.similarity.max_prior_retrieval_score` with
    autocast disabled so L2 normalization and cosine similarity matmul always execute in fp32.
    """
    with _fp32_autocast_off(live_raw_features.device):
        return max_prior_retrieval_score(
            live_features=live_raw_features,
            prior_features=prior_raw_features,
            prior_valid_mask=prior_valid_mask,
        ).float()


__all__ = [
    "ClassificationHead",
    "compute_retrieval_scores",
]
