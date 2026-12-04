from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn

from twotower.model.adapter import GatedCrossAttention
from twotower.model.backbone import FrozenDINOBackbone
from twotower.model.tower1 import PriorKVProvider


def _normalize_adapter_map(
    adapters: Mapping[int, GatedCrossAttention] | Mapping[str, nn.Module] | nn.ModuleDict,
    n_blocks: int,
) -> dict[int, GatedCrossAttention]:
    """Normalize `dict[int, ...]` or `nn.ModuleDict` keyed by `str(l)` into `dict[int, ...]`."""
    out: dict[int, GatedCrossAttention] = {}
    for key, module in adapters.items():
        layer_idx = int(key)
        if layer_idx < 0 or layer_idx >= n_blocks:
            raise IndexError(
                f"Adapter injection layer {layer_idx} out of range for backbone with {n_blocks} blocks."
            )
        out[layer_idx] = module  # type: ignore[assignment]
    return out


def extract_prefix(
    bb: FrozenDINOBackbone,
    img: torch.Tensor,
    first_inject_layer: int,
    grid_size: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Compute frozen backbone prefix activations `[B, T_sp + M, D]` before block `first_inject_layer` (R-TR-2).

    Runs `bb.embed(img)` followed by frozen blocks `0 .. first_inject_layer - 1` under
    `torch.no_grad()` (R-BB-3), preserving special tokens (CLS + registers) so training can
    resume directly at block `first_inject_layer`.
    """
    if first_inject_layer < 0 or first_inject_layer > bb.n_blocks:
        raise IndexError(
            f"first_inject_layer={first_inject_layer} out of range for backbone with {bb.n_blocks} blocks."
        )
    if img.ndim != 4 or img.shape[1] != 3:
        raise ValueError(f"img must have shape [B, 3, H2, W2], got {tuple(img.shape)}.")
    gs = grid_size
    if gs is None:
        gs = (int(img.shape[-2]) // bb.patch_size, int(img.shape[-1]) // bb.patch_size)

    with torch.no_grad():
        x = bb.embed(img)
        for layer_idx in range(first_inject_layer):
            x = bb.block(layer_idx, x, grid_size=gs)
        return x


def tower2_forward(
    bb: FrozenDINOBackbone,
    adapters: Mapping[int, GatedCrossAttention] | Mapping[str, nn.Module] | nn.ModuleDict,
    img: torch.Tensor | None,
    g2: torch.Tensor,
    prior: PriorKVProvider | None,
    *,
    return_raw_retrieval: bool = False,
    retrieval_layer: str = "final",
    prefix_tokens: torch.Tensor | None = None,
    grid_size: tuple[int, int] | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Tower 2 live-stream forward pass with gated cross-attention adapters (§7.5.5, R-T2-1, R-HD-2, R-TR-2).

    Follows §7.5.5's exact block indexing: for each block `l` in `0 .. L - 1`, `bb.block(l, x)`
    runs first, and if `l in adapters`, patch tokens are split off, updated via
    `adapters[l](p, g2, k, v, mask)`, and rejoined with special tokens.

    - Prefix optimization (R-BB-3, R-TR-2): When `prefix_tokens is None`, `embed` and blocks
      `0 .. l1 - 1` run under `torch.no_grad()`. When `prefix_tokens` is provided, execution
      resumes directly at block `l1 = min(adapters.keys())`.
    - Empty `adapters` (No-Tower-1 ablation, T-12): Runs all frozen blocks without adapters.
    - Raw retrieval branch (R-HD-2): When `return_raw_retrieval=True`, captures unmodified
      backbone patch tokens right before the first adapter injection (`retrieval_layer='prefix'`)
      or runs remaining blocks `l1 + 1 .. L - 1` + `final_norm` without adapters under
      `torch.no_grad()` (`retrieval_layer='final'`).
    """
    if retrieval_layer not in ("final", "prefix"):
        raise ValueError(f"retrieval_layer must be 'final' or 'prefix', got {retrieval_layer!r}.")

    adapter_map = _normalize_adapter_map(adapters, bb.n_blocks)
    gs = grid_size
    if gs is None and img is not None:
        gs = (int(img.shape[-2]) // bb.patch_size, int(img.shape[-1]) // bb.patch_size)

    # No-Tower-1 ablation path (empty adapters)
    if not adapter_map:
        if prefix_tokens is not None:
            raise ValueError(
                "prefix_tokens cannot be used when adapters is empty because the prefix depth is undefined."
            )
        if img is None:
            raise ValueError("img must be provided when adapters is empty.")
        with torch.no_grad():
            x = bb.embed(img)
            for layer_idx in range(bb.n_blocks):
                x = bb.block(layer_idx, x, grid_size=gs)
            _, patch = bb.split(bb.final_norm(x))
        if return_raw_retrieval:
            return patch, patch
        return patch

    if prior is None:
        raise ValueError("prior (PriorKVProvider) must be provided when adapters is non-empty.")

    first_inject = min(adapter_map.keys())

    # 1. Shared frozen prefix: blocks 0 .. first_inject - 1 (R-BB-3, R-TR-2)
    if prefix_tokens is None:
        if img is None:
            raise ValueError("Either img or prefix_tokens must be provided to tower2_forward.")
        with torch.no_grad():
            x = bb.embed(img)
            for layer_idx in range(first_inject):
                x = bb.block(layer_idx, x, grid_size=gs)
    else:
        x = prefix_tokens

    # 2. First injection block: still has no upstream adapter, so block(first_inject) needs no grad
    #    unless caller explicitly supplied a requires_grad prefix_tokens tensor.
    if not x.requires_grad:
        with torch.no_grad():
            x = bb.block(first_inject, x, grid_size=gs)
    else:
        x = bb.block(first_inject, x, grid_size=gs)

    # 3. Raw retrieval branch captured right before the first adapter alters x (R-HD-2)
    raw_retrieval: torch.Tensor | None = None
    if return_raw_retrieval:
        if retrieval_layer == "prefix":
            _, raw_retrieval = bb.split(x.detach())
        else:
            with torch.no_grad():
                x_plain = x.detach()
                for rem_idx in range(first_inject + 1, bb.n_blocks):
                    x_plain = bb.block(rem_idx, x_plain, grid_size=gs)
                _, raw_retrieval = bb.split(bb.final_norm(x_plain))

    # 4. First adapter injection at layer `first_inject`
    special, patch = bb.split(x)
    k, v, mask = prior.kv(first_inject)
    patch = adapter_map[first_inject](patch, g2.to(dtype=patch.dtype), k, v, mask)
    x = bb.join(special, patch)

    # 5. Remaining blocks first_inject + 1 .. L - 1 (gradients flow through frozen blocks into adapters)
    for layer_idx in range(first_inject + 1, bb.n_blocks):
        x = bb.block(layer_idx, x, grid_size=gs)
        if layer_idx in adapter_map:
            special, patch = bb.split(x)
            k, v, mask = prior.kv(layer_idx)
            patch = adapter_map[layer_idx](patch, g2.to(dtype=patch.dtype), k, v, mask)
            x = bb.join(special, patch)

    _, out_patch = bb.split(bb.final_norm(x))
    if return_raw_retrieval:
        assert raw_retrieval is not None
        return out_patch, raw_retrieval
    return out_patch


__all__ = [
    "extract_prefix",
    "tower2_forward",
]
