from __future__ import annotations

import math
import random
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from twotower.backend.precision import autocast_context, module_param_dtype
from twotower.config import TwoTowerConfig
from twotower.data.batching import PaddedStack, pad_matched_sections, pad_stack, slice_batch_metadata
from twotower.data.intensity import iter_slice_batches, pad_slice_batch
from twotower.data.render_prior import render_configured_prior
from twotower.data.synthetic import SyntheticPhantom
from twotower.metrics.segmentation import patch_targets
from twotower.model.tower1 import PriorFeatures, encode_tower1_macro, encode_tower1_matched
from twotower.model.twotower import TwoTowerModel


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically (R-TR-6)."""
    s = int(seed)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


@dataclass(frozen=True)
class PreparedPart:
    """One training part with padded inputs, patch targets, and frozen Tower 1 features, all on CPU."""

    phantom: SyntheticPhantom
    padded: PaddedStack
    soft_targets: torch.Tensor  # [S, M, K]
    patch_valid: torch.Tensor  # [S, M]
    macro_prior: PriorFeatures | None
    matched_batches: list[dict[str, Any] | None]  # `encode_tower1_matched` output per micro-batch

    def num_batches(self, slice_batch: int) -> int:
        return math.ceil(self.phantom.stack.num_slices / slice_batch)


@dataclass(frozen=True)
class TrainBatch:
    """One fixed-size slice micro-batch. `live` stays on CPU; the rest is on the training device."""

    index: int
    start: int
    n_real: int
    live: torch.Tensor
    z_mm: torch.Tensor
    slice_valid: torch.Tensor
    soft_targets: torch.Tensor
    cls_mask: torch.Tensor
    prior: PriorFeatures | None


def _move_matched(matched: dict[str, Any], device: torch.device, dtype: torch.dtype) -> dict[str, Any]:
    """Move matched-section fields to `device`, casting only the feature tensors to `dtype`."""
    return {
        "matched_tokens": {
            layer: tok.to(device=device, dtype=dtype) for layer, tok in matched["matched_tokens"].items()
        },
        "matched_geom": matched["matched_geom"].to(device=device, dtype=torch.float32),
        "matched_view_types": matched["matched_view_types"].to(device=device),
        "matched_mask": matched["matched_mask"].to(device=device),
        "matched_retrieval_tokens": matched["matched_retrieval_tokens"].to(device=device, dtype=dtype),
    }


def _encode_matched_batches(
    model: TwoTowerModel,
    padded: PaddedStack,
    padded_matched: torch.Tensor,
    slice_batch: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    backend: str,
) -> list[dict[str, Any] | None]:
    out: list[dict[str, Any] | None] = []
    num_slices = int(padded.live.shape[0])
    for start in range(0, num_slices, slice_batch):
        end = min(start + slice_batch, num_slices)
        batch_z, _ = slice_batch_metadata(padded.z, start, end - start, slice_batch, device)
        images, valid, _ = pad_slice_batch(padded_matched[start:end], padded.valid[start:end], slice_batch)
        with torch.no_grad(), autocast_context(backend, dtype):
            matched = encode_tower1_matched(
                model.backbone,
                images,
                batch_z,
                valid,
                model.inject_layers,
                device=device,
                dtype=dtype,
            )
        # Frozen features are kept on CPU so multi-part training stays memory-safe.
        out.append(_move_matched(matched, torch.device("cpu"), torch.float32))
    return out


def prepare_part(
    phantom: SyntheticPhantom,
    model: TwoTowerModel,
    cfg: TwoTowerConfig,
    *,
    device: torch.device,
    dtype: torch.dtype,
    backend: str,
) -> PreparedPart:
    """Pad inputs, build patch targets, and precompute frozen Tower 1 features for a part (R-T1-5)."""
    stack = phantom.stack
    patch_size = model.backbone.patch_size
    padded = pad_stack(stack, cfg, patch_size)
    soft_targets, patch_valid = patch_targets(
        phantom.gt_mask, stack.valid, padded.bucket_size, patch_size, cfg.model.num_classes
    )

    macro_prior: PriorFeatures | None = None
    matched_batches: list[dict[str, Any] | None] = [None] * math.ceil(
        stack.num_slices / cfg.runtime.slice_batch
    )
    if model.use_tower1 and len(model.inject_layers) > 0:
        view_set, matched_sections = render_configured_prior(stack, cfg, phantom.nominal_volume)
        with torch.no_grad(), autocast_context(backend, dtype):
            macro_prior = encode_tower1_macro(
                model.backbone,
                view_set,
                model.inject_layers,
                cfg.model.R_max,
                device=device,
                dtype=dtype,
            ).to(device="cpu", dtype=torch.float32)
        if matched_sections is not None:
            matched_batches = _encode_matched_batches(
                model,
                padded,
                pad_matched_sections(matched_sections, stack, cfg, patch_size),
                cfg.runtime.slice_batch,
                device=device,
                dtype=dtype,
                backend=backend,
            )

    return PreparedPart(
        phantom=phantom,
        padded=padded,
        soft_targets=soft_targets,
        patch_valid=patch_valid,
        macro_prior=macro_prior,
        matched_batches=matched_batches,
    )


def iter_train_batches(
    part: PreparedPart,
    model: TwoTowerModel,
    slice_batch: int,
    device: torch.device,
) -> Iterator[TrainBatch]:
    """Yield fixed-size training micro-batches for `part`, zero-padding the tail batch (D-3)."""
    param_dtype = module_param_dtype(model.backbone)
    macro_dev = (
        part.macro_prior.to(device=device, dtype=param_dtype) if part.macro_prior is not None else None
    )
    _, num_patches, num_classes = part.soft_targets.shape

    for index, (live, _valid, n_real) in enumerate(
        iter_slice_batches(part.padded.live, part.padded.valid, slice_batch)
    ):
        start = index * slice_batch
        end = start + n_real
        z_mm, slice_valid = slice_batch_metadata(part.padded.z, start, n_real, slice_batch, device)
        soft = torch.zeros((slice_batch, num_patches, num_classes), dtype=torch.float32, device=device)
        soft[:n_real] = part.soft_targets[start:end].to(device=device)
        cls_mask = torch.zeros((slice_batch, num_patches), dtype=torch.bool, device=device)
        cls_mask[:n_real] = part.patch_valid[start:end].to(device=device)

        matched = part.matched_batches[index]
        yield TrainBatch(
            index=index,
            start=start,
            n_real=n_real,
            live=live,
            z_mm=z_mm,
            slice_valid=slice_valid,
            soft_targets=soft,
            cls_mask=cls_mask,
            prior=(
                macro_dev.with_matched(_move_matched(matched, device, param_dtype))
                if macro_dev is not None and matched is not None
                else macro_dev
            ),
        )


__all__ = [
    "PreparedPart",
    "TrainBatch",
    "iter_train_batches",
    "prepare_part",
    "set_seed",
]
