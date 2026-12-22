from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from twotower.config import TwoTowerConfig
from twotower.data.intensity import apply_window_map, pad_to_bucket
from twotower.data.schema import SliceStack


@dataclass(frozen=True)
class PaddedStack:
    """Window-mapped live slices padded to a static square size bucket on CPU (R-DT-3, R-DT-4).

    Attributes:
        live:        `[S, 3, B, B]` float32 window-mapped slices.
        valid:       `[S, B, B]` bool validity mask (`False` in padding).
        z:           `[S]` float32 slice positions in mm.
        orig_hw:     Unpadded `(H2, W2)`.
        bucket_size: Side length `B`.
        grid_hw:     Patch grid `(gh, gw)`.
    """

    live: torch.Tensor
    valid: torch.Tensor
    z: torch.Tensor
    orig_hw: tuple[int, int]
    bucket_size: int
    grid_hw: tuple[int, int]


def _valid_tensor(stack: SliceStack) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(stack.valid, dtype=np.bool_))


def pad_stack(stack: SliceStack, cfg: TwoTowerConfig, patch_size: int) -> PaddedStack:
    """Apply the 3-window intensity map to `stack` and pad it to its size bucket."""
    mapped = apply_window_map(stack.values, cfg.intensity.windows, normalize_imagenet=True)
    live, valid, orig_hw = pad_to_bucket(
        torch.from_numpy(np.ascontiguousarray(mapped, dtype=np.float32)),
        _valid_tensor(stack),
        cfg.runtime.size_buckets,
        patch_size,
    )
    bucket_size = int(live.shape[-1])
    side = bucket_size // patch_size
    return PaddedStack(
        live=live,
        valid=valid,
        z=torch.from_numpy(np.ascontiguousarray(stack.z, dtype=np.float32)),
        orig_hw=orig_hw,
        bucket_size=bucket_size,
        grid_hw=(side, side),
    )


def pad_matched_sections(
    matched_sections: np.ndarray,
    stack: SliceStack,
    cfg: TwoTowerConfig,
    patch_size: int,
) -> torch.Tensor:
    """Validate `[S, 3|1, H2, W2]` matched sections and pad them to the live size bucket.

    Single-channel (raw) sections are window-mapped first.
    """
    arr = np.asarray(matched_sections, dtype=np.float32)
    num_slices, height, width = stack.shape
    if arr.ndim != 4 or arr.shape[0] != num_slices or arr.shape[2:] != (height, width):
        raise ValueError(
            f"matched_sections must have shape [{num_slices}, 3|1, {height}, {width}], got {arr.shape}."
        )
    if arr.shape[1] == 1:
        arr = apply_window_map(arr, cfg.intensity.windows, normalize_imagenet=True)
    elif arr.shape[1] != 3:
        raise ValueError(f"matched_sections channel dim must be 3 (or 1 raw), got shape {arr.shape}.")
    padded, _, _ = pad_to_bucket(
        torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)),
        _valid_tensor(stack),
        cfg.runtime.size_buckets,
        patch_size,
    )
    return padded


def slice_batch_metadata(
    z: torch.Tensor,
    start: int,
    n_real: int,
    slice_batch: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return zero-padded `(z_mm [B], slice_valid [B])` on `device` for one fixed-size micro-batch."""
    batch_z = torch.zeros((slice_batch,), dtype=torch.float32, device=device)
    batch_z[:n_real] = z[start : start + n_real].to(device=device)
    slice_valid = torch.zeros((slice_batch,), dtype=torch.bool, device=device)
    slice_valid[:n_real] = True
    return batch_z, slice_valid


__all__ = [
    "PaddedStack",
    "pad_matched_sections",
    "pad_stack",
    "slice_batch_metadata",
]
