from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import torch

from twotower.backend.precision import autocast_context, module_param_dtype
from twotower.config import TwoTowerConfig
from twotower.data.batching import pad_matched_sections, pad_stack, slice_batch_metadata
from twotower.data.intensity import apply_window_map, iter_slice_batches, pad_slice_batch
from twotower.data.schema import SliceStack, ViewSet
from twotower.model.tower1 import (
    PriorFeatures,
    PriorKVProvider,
    encode_tower1_macro,
    encode_tower1_matched,
)
from twotower.model.twotower import TwoTowerModel

logger = logging.getLogger("twotower.pipeline.stage1")


@dataclass(frozen=True)
class Stage1Output:
    """Outputs of Stage 1 dual-tower SSL encoding and correlation (§4 Stage 1, §7.4).

    Attributes:
        logits:             `[S, M, K]` float32 per-patch classification logits on CPU.
        retrieval:          `[S, M]` float32 per-patch cosine retrieval scores on CPU.
        grid_hw:            Patch grid dimensions `(gh, gw)` with `gh * gw == M`.
        bucket_size:        Static square size bucket `B_sz` used during inference (R-DT-3).
        orig_hw:            Original unpadded `(H2, W2)` slice spatial dimensions.
        prior_n_foreground: Foreground macro token count prior to capping at `R_max` (0 if unused).
    """

    logits: np.ndarray
    retrieval: np.ndarray
    grid_hw: tuple[int, int]
    bucket_size: int
    orig_hw: tuple[int, int]
    prior_n_foreground: int


def _prepare_view_set_3ch(view_set: ViewSet, cfg: TwoTowerConfig) -> ViewSet:
    """Ensure `ViewSet.images` has 3 window-mapped channels before Tower 1 encoding."""
    if view_set.images.shape[1] == 3:
        return view_set
    mapped = apply_window_map(
        view_set.images,
        cfg.intensity.windows,
        normalize_imagenet=True,
    )
    return ViewSet(
        images=mapped,
        geom=view_set.geom,
        alpha=view_set.alpha,
        raw_images=view_set.raw_images if view_set.raw_images is not None else view_set.images,
    )


def run_stage1(
    model: TwoTowerModel,
    stack: SliceStack,
    view_set: ViewSet | None,
    matched_sections: np.ndarray | None,
    cfg: TwoTowerConfig,
    device: torch.device | str,
    dtype: torch.dtype,
    backend: str = "cpu",
) -> Stage1Output:
    """Execute Stage 1 Dual-Tower SSL encoding over a calibrated `SliceStack` (§4 Stage 1, R-DT-3).

    Applies the configured 3-window physical intensity map to live slices, pads live (and
    optional matched-plane) slices to a static square size bucket, runs Tower 1 macro
    encoding + K/V projection caching once per part, and iterates fixed micro-batches of
    `cfg.runtime.slice_batch` through Tower 2 and task heads under `torch.no_grad()` and
    `autocast_context(backend, dtype)`.

    Args:
        model:            Configured `TwoTowerModel` instance.
        stack:            Calibrated physical-unit `SliceStack`.
        view_set:         Optional Tower 1 macro `ViewSet` (`None` in No-Tower-1 ablation).
        matched_sections: Optional `[S, 3, H2, W2]` (or `[S, 1, H2, W2]` raw) matched-plane
                          sections for Nominal-Prior Mode.
        cfg:              `TwoTowerConfig` specifying runtime buckets, batch size, windows,
                          prior mode, and retrieval layer.
        device:           Target `torch.device` for inference.
        dtype:            Target compute `torch.dtype` (e.g., `torch.bfloat16`, `torch.float32`).
        backend:          Resolved backend string passed to `autocast_context` (default `"cpu"`).

    Returns:
        `Stage1Output` containing CPU float32 `logits [S, M, K]` and `retrieval [S, M]`.
    """
    torch_device = torch.device(device)
    patch_size = model.backbone.patch_size
    slice_batch = cfg.runtime.slice_batch

    # Ensure model resides on the target device without touching device-specific branches (R-BE-3).
    first_param = next(model.parameters(), None)
    if first_param is not None and first_param.device != torch_device:
        model.to(torch_device)
    param_dtype = module_param_dtype(model.backbone)

    # 1. Window-map live slices and pad them to a static size bucket (R-DT-3, R-DT-4).
    padded = pad_stack(stack, cfg, patch_size)

    use_prior = bool(model.use_tower1 and view_set is not None)
    use_matched = bool(use_prior and matched_sections is not None and cfg.prior.mode == "nominal")

    padded_matched: torch.Tensor | None = None
    if use_matched:
        assert matched_sections is not None
        padded_matched = pad_matched_sections(matched_sections, stack, cfg, patch_size)

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad(), autocast_context(backend, dtype):
            # 2. Run Tower 1 macro pass once per part and cache projected macro K/V (R-T1-2..5).
            prior_features: PriorFeatures | None = None
            base_provider: PriorKVProvider | None = None
            prior_n_foreground = 0

            if use_prior:
                assert view_set is not None
                view_set_3ch = _prepare_view_set_3ch(view_set, cfg)
                prior_features = encode_tower1_macro(
                    model.backbone,
                    view_set_3ch,
                    model.inject_layers,
                    cfg.model.R_max,
                    device=torch_device,
                    dtype=dtype,
                )
                prior_n_foreground = prior_features.n_foreground

                if cfg.prior.mode == "self" and prior_n_foreground < 1:
                    raise ValueError(
                        "Self-Topology Mode requires at least one valid foreground Tower 1 token (R-AD-2)."
                    )
                if prior_n_foreground < 1 and not use_matched:
                    logger.warning(
                        "Tower 1 macro views contain 0 foreground tokens and no matched sections are provided."
                    )

                if len(model.adapters) > 0:
                    base_provider = model.build_prior_provider(
                        prior_features,
                        batch_size=slice_batch,
                        training=False,
                    )
                    base_provider.precompute_macro_kv(model.inject_layers)

            # 3. Iterate static micro-batches of slice_batch (D-3, R-DT-3).
            logits_chunks: list[np.ndarray] = []
            retrieval_chunks: list[np.ndarray] = []

            for batch_idx, (batch_live, _batch_valid, n_real) in enumerate(
                iter_slice_batches(padded.live, padded.valid, slice_batch)
            ):
                start = batch_idx * slice_batch
                end = start + n_real

                batch_z, slice_valid = slice_batch_metadata(
                    padded.z, start, n_real, slice_batch, torch_device
                )
                live_dev = batch_live.to(device=torch_device, dtype=param_dtype)

                batch_prior: PriorFeatures | PriorKVProvider | None
                if use_matched and padded_matched is not None:
                    matched_chunk = padded_matched[start:end]
                    valid_chunk = padded.valid[start:end]
                    batch_matched, batch_matched_valid, _ = pad_slice_batch(
                        matched_chunk,
                        valid_chunk,
                        slice_batch,
                    )
                    matched_dict = encode_tower1_matched(
                        model.backbone,
                        batch_matched,
                        batch_z,
                        batch_matched_valid,
                        model.inject_layers,
                        device=torch_device,
                        dtype=dtype,
                    )
                    if base_provider is not None:
                        batch_prior = base_provider.with_matched_batch(
                            matched_dict,
                            batch_size=slice_batch,
                            slice_valid=slice_valid,
                        )
                    elif prior_features is not None:
                        batch_prior = prior_features.with_matched(matched_dict)
                    else:
                        batch_prior = None
                elif base_provider is not None:
                    batch_prior = base_provider.with_matched_batch(
                        None,
                        batch_size=slice_batch,
                        slice_valid=slice_valid,
                    )
                else:
                    batch_prior = prior_features

                outputs = model.forward_slices(
                    live_dev,
                    batch_z,
                    batch_prior,
                    retrieval_layer=cfg.heads.retrieval_layer,
                    return_retrieval=True,
                    grid_size=padded.grid_hw,
                    slice_valid=slice_valid,
                )

                # Trim padded tail slices and transfer head outputs to CPU fp32 (§7.4).
                logits_chunks.append(
                    outputs["logits"][:n_real].detach().to(device="cpu", dtype=torch.float32).numpy()
                )
                retrieval_chunks.append(
                    outputs["retrieval"][:n_real].detach().to(device="cpu", dtype=torch.float32).numpy()
                )
    finally:
        if was_training:
            model.train()

    logits_all = np.ascontiguousarray(np.concatenate(logits_chunks, axis=0), dtype=np.float32)
    retrieval_all = np.ascontiguousarray(np.concatenate(retrieval_chunks, axis=0), dtype=np.float32)

    return Stage1Output(
        logits=logits_all,
        retrieval=retrieval_all,
        grid_hw=padded.grid_hw,
        bucket_size=padded.bucket_size,
        orig_hw=padded.orig_hw,
        prior_n_foreground=prior_n_foreground,
    )


__all__ = [
    "Stage1Output",
    "run_stage1",
]
