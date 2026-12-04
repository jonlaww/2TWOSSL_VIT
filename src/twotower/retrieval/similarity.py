from __future__ import annotations

import torch

from twotower.backend.precision import fp32_cosine_similarity_matrix


def max_prior_retrieval_score(
    live_features: torch.Tensor,
    prior_features: torch.Tensor,
    prior_valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """R-HD-2: Fixed, untrained retrieval score s_i = max_j <f_hat_i, g_hat_j> in fp32.

    Args:
        live_features:    [B, M, D] raw SSL features from Tower 2
        prior_features:   [B, R, D] or [1, R, D] raw SSL features from Tower 1
        prior_valid_mask: [B, R] or [1, R] bool mask (True = valid prior token)
    Returns:
        scores:           [B, M] fp32 maximum cosine similarity per live patch
    """
    sim = fp32_cosine_similarity_matrix(live_features, prior_features)  # [B, M, R] fp32
    if prior_valid_mask is not None:
        # Guard all-False rows without a host sync (.item() / Python `if` are forbidden, R-BE-5)
        row_has_valid = prior_valid_mask.any(dim=-1, keepdim=True)  # [B, 1]
        safe_mask = torch.where(row_has_valid, prior_valid_mask, torch.ones_like(prior_valid_mask))
        sim = sim.masked_fill(~safe_mask[:, None, :], -float("inf"))
        max_scores = sim.max(dim=-1).values
        return torch.where(row_has_valid, max_scores, torch.zeros_like(max_scores))
    return sim.max(dim=-1).values


def squared_l2_from_unit_vectors(f_hat: torch.Tensor, g_hat: torch.Tensor) -> torch.Tensor:
    """Direct squared Euclidean distance ||f_hat - g_hat||_2^2 in fp32 for verification."""
    diff = f_hat.float() - g_hat.float()
    return (diff * diff).sum(dim=-1)


def cosine_to_squared_l2(cos_sim: torch.Tensor) -> torch.Tensor:
    """Algebraic identity 2 - 2 <f_hat, g_hat> on unit vectors."""
    return 2.0 - 2.0 * cos_sim.float()
