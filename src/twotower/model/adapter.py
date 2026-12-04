from __future__ import annotations

import contextlib
import math

import torch
import torch.nn.functional as F
from torch import nn


def _fp32_autocast_off(device: torch.device) -> contextlib.AbstractContextManager[None]:
    """Disable autocast in a device-agnostic manner so L2 norm and SDPA run in fp32 (R-BE-3, R-BE-6)."""
    if torch.amp.is_autocast_available(device.type):
        return torch.autocast(device_type=device.type, enabled=False)
    return contextlib.nullcontext()


class GatedCrossAttention(nn.Module):
    """Gated cross-attention adapter injecting Tower 1 priors into Tower 2 (§7.5.4, R-AD-1..3).

    Matches the §4 Stage 1 and §7.5.4 reference mathematics:
      - Pre-norm projections (`ln_q`, `ln_kv`) with geometry embeddings added pre-projection (R-T1-1).
      - Per-head fp32 L2 normalization of Q and K (R-BE-6).
      - Learned temperature `tau = exp(log_tau).clamp(tau_min, tau_max)` applied as `q = q / tau`
        so SDPA receives an explicit Python float `scale=1.0` (R-BE-4).
      - Safe-mask guard for all-False dummy rows without host sync (R-AD-2, R-BE-5).
      - Residual gate `tanh(alpha)` initialized at `alpha = 0` so the adapter starts as an exact identity (R-T2-1).
    """

    def __init__(
        self,
        dim: int,
        heads: int,
        tau_init: float = 0.1,
        tau_min: float = 0.01,
        tau_max: float = 1.0,
    ) -> None:
        super().__init__()
        if dim <= 0 or heads <= 0 or dim % heads != 0:
            raise ValueError(f"dim ({dim}) must be a positive multiple of heads ({heads}).")
        if tau_init <= 0.0 or tau_min <= 0.0 or tau_max < tau_min:
            raise ValueError(
                f"Invalid temperature bounds: tau_init={tau_init}, tau_min={tau_min}, tau_max={tau_max}."
            )
        self.h = heads
        self.dh = dim // heads
        self.ln_q = nn.LayerNorm(dim)
        self.ln_kv = nn.LayerNorm(dim)
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim)
        self.log_tau = nn.Parameter(torch.tensor(math.log(tau_init)))
        self.alpha = nn.Parameter(torch.zeros(()))  # tanh(0) = 0 -> identity at init
        self.tau_min = tau_min
        self.tau_max = tau_max

    def _heads(self, t: torch.Tensor) -> torch.Tensor:
        """Reshape `[B, T, D]` -> `[B, h, T, dh]`."""
        b, n, _ = t.shape
        return t.view(b, n, self.h, self.dh).transpose(1, 2)

    def project_kv(self, x1: torch.Tensor, g1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Project prior tokens `x1` and geometry `g1` (`[B, R, D]`) into multi-head `(K, V)`.

        Returns:
            `k`: `[B, h, R, dh]` fp32 unit-normalized keys.
            `v`: `[B, h, R, dh]` projected values.
        """
        kv_in = self.ln_kv(x1)
        k_proj = self._heads(self.wk(kv_in + g1))
        with _fp32_autocast_off(x1.device):
            k = F.normalize(k_proj.float(), dim=-1)
        v = self._heads(self.wv(kv_in))
        return k, v

    def forward(
        self,
        x2: torch.Tensor,
        g2: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        kv_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Apply gated cross-attention from live tokens `x2` to prior `(k, v)`.

        Args:
            x2:      `[B, M, D]` live patch tokens.
            g2:      `[B, M, D]` live geometry embeddings.
            k:       `[B, h, R, dh]` unit-normalized prior keys.
            v:       `[B, h, R, dh]` prior values.
            kv_mask: `[B, R]` bool mask (`True` = valid prior token).
        Returns:
            Updated live patch tokens `[B, M, D]`.
        """
        # Safe-mask guard: a padded dummy slice has no valid key. Attend to all keys, then zero the result.
        kv_mask_bool = kv_mask.to(dtype=torch.bool)
        row_has_valid = kv_mask_bool.any(dim=-1, keepdim=True)  # [B, 1]
        safe_mask = torch.where(row_has_valid, kv_mask_bool, torch.ones_like(kv_mask_bool))

        q_proj = self._heads(self.wq(self.ln_q(x2) + g2))
        with _fp32_autocast_off(x2.device):
            q = F.normalize(q_proj.float(), dim=-1)
            tau = self.log_tau.float().exp().clamp(self.tau_min, self.tau_max)
            q = q / tau  # learned temperature; SDPA `scale` must be a Python float (R-BE-4)
            out = F.scaled_dot_product_attention(
                q,
                k.float(),
                v.float(),
                attn_mask=safe_mask[:, None, None, :],
                scale=1.0,
            )
            out = out * row_has_valid[:, :, None, None].to(out.dtype)

        out = out.transpose(1, 2).reshape(x2.shape).to(x2.dtype)
        delta = self.wo(out)
        return x2 + torch.tanh(self.alpha).to(delta.dtype) * delta


def default_inject_layers(n_blocks: int) -> list[int]:
    """Return default adapter injection layer indices for a backbone of depth `n_blocks` (R-AD-3)."""
    if n_blocks <= 0:
        raise ValueError(f"n_blocks must be >= 1, got {n_blocks}.")
    if n_blocks == 12:
        return [4, 8]
    if n_blocks == 24:
        return [6, 12, 18]
    if n_blocks < 3:
        return [n_blocks - 1]
    return [n_blocks // 3, (2 * n_blocks) // 3]


def _broadcast_macro_kv(
    macro_k: torch.Tensor,
    macro_v: torch.Tensor,
    macro_mask: torch.Tensor,
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if macro_k.ndim != 4 or macro_v.ndim != 4:
        raise ValueError(
            f"macro_k and macro_v must be 4D [B_or_1, h, R_max, dh], "
            f"got {tuple(macro_k.shape)} and {tuple(macro_v.shape)}."
        )
    if macro_k.shape[0] == 1:
        k_b = macro_k.expand(batch_size, -1, -1, -1)
    elif macro_k.shape[0] == batch_size:
        k_b = macro_k
    else:
        raise ValueError(
            f"macro_k batch dim ({macro_k.shape[0]}) cannot broadcast to batch_size ({batch_size})."
        )

    if macro_v.shape[0] == 1:
        v_b = macro_v.expand(batch_size, -1, -1, -1)
    elif macro_v.shape[0] == batch_size:
        v_b = macro_v
    else:
        raise ValueError(
            f"macro_v batch dim ({macro_v.shape[0]}) cannot broadcast to batch_size ({batch_size})."
        )

    mask_2d = macro_mask.unsqueeze(0) if macro_mask.ndim == 1 else macro_mask
    if mask_2d.ndim != 2:
        raise ValueError(f"macro_mask must be 1D [R_max] or 2D [B_or_1, R_max], got {tuple(macro_mask.shape)}.")
    mask_bool = mask_2d.to(dtype=torch.bool)
    if mask_bool.shape[0] == 1:
        m_b = mask_bool.expand(batch_size, -1)
    elif mask_bool.shape[0] == batch_size:
        m_b = mask_bool
    else:
        raise ValueError(
            f"macro_mask batch dim ({mask_bool.shape[0]}) cannot broadcast to batch_size ({batch_size})."
        )
    return k_b, v_b, m_b


def concat_prior_kv(
    macro_k: torch.Tensor,
    macro_v: torch.Tensor,
    macro_mask: torch.Tensor,
    matched_k: torch.Tensor | None = None,
    matched_v: torch.Tensor | None = None,
    matched_mask: torch.Tensor | None = None,
    batch_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Assemble combined prior K/V tensors and validity mask for a slice micro-batch (R-AD-1).

    Broadcasts macro K/V `[1, h, R_max, dh]` (and `macro_mask` `[1, R_max]` or `[R_max]`)
    to batch size `B`, and concatenates per-slice matched-section K/V `[B, h, M, dh]` and
    `matched_mask` `[B, M]` along the token dimension when provided.
    """
    has_matched = (matched_k is not None, matched_v is not None, matched_mask is not None)
    if any(has_matched) and not all(has_matched):
        raise ValueError("matched_k, matched_v, and matched_mask must either all be provided or all be None.")

    if matched_k is not None and matched_v is not None and matched_mask is not None:
        if matched_k.ndim != 4 or matched_v.ndim != 4:
            raise ValueError(
                f"matched_k and matched_v must be 4D [B, h, M, dh], "
                f"got {tuple(matched_k.shape)} and {tuple(matched_v.shape)}."
            )
        if matched_mask.ndim != 2:
            raise ValueError(f"matched_mask must be 2D [B, M], got {tuple(matched_mask.shape)}.")
        b = matched_k.shape[0]
        if batch_size is not None and batch_size != b:
            raise ValueError(f"batch_size ({batch_size}) does not match matched_k batch dim ({b}).")
        mk, mv, mm = _broadcast_macro_kv(macro_k, macro_v, macro_mask, b)
        k = torch.cat((mk, matched_k), dim=2)
        v = torch.cat((mv, matched_v), dim=2)
        mask = torch.cat((mm, matched_mask.to(dtype=torch.bool)), dim=1)
        return k, v, mask

    target_b = batch_size if batch_size is not None else macro_k.shape[0]
    return _broadcast_macro_kv(macro_k, macro_v, macro_mask, target_b)


__all__ = [
    "GatedCrossAttention",
    "concat_prior_kv",
    "default_inject_layers",
]
