from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from typing import overload

import numpy as np
import torch
import torch.nn.functional as F

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


def _validate_windows(
    windows: Sequence[tuple[float, float]],
    normalize_imagenet: bool,
) -> tuple[list[float], list[float]]:
    if not windows:
        raise ValueError("windows must contain at least one (center, width) pair.")
    if normalize_imagenet and len(windows) != 3:
        raise ValueError(
            f"ImageNet normalization requires 3 windows, got {len(windows)}."
        )
    centers: list[float] = []
    widths: list[float] = []
    for idx, pair in enumerate(windows):
        if len(pair) != 2:
            raise ValueError(f"windows[{idx}] must be a (center, width) pair, got {pair!r}.")
        c, w = float(pair[0]), float(pair[1])
        if not (math.isfinite(c) and math.isfinite(w)) or w <= 0.0:
            raise ValueError(
                f"windows[{idx}] must have finite center and width > 0, got ({c}, {w})."
            )
        centers.append(c)
        widths.append(w)
    return centers, widths


def _normalize_input_ndim(shape: tuple[int, ...]) -> bool:
    """Return True if an explicit singleton channel axis already exists at dim -3."""
    ndim = len(shape)
    if ndim < 2:
        raise ValueError(f"values must have at least 2 dimensions ([..., H, W]), got shape {shape}.")
    if ndim == 2:
        return False
    if ndim == 3:
        return shape[0] == 1
    if shape[-3] != 1:
        raise ValueError(
            f"values with ndim >= 4 must have channel dim == 1 at axis -3 ([..., 1, H, W]), got {shape}."
        )
    return True


@overload
def apply_window_map(
    values: np.ndarray,
    windows: Sequence[tuple[float, float]],
    normalize_imagenet: bool = True,
) -> np.ndarray: ...


@overload
def apply_window_map(
    values: torch.Tensor,
    windows: Sequence[tuple[float, float]],
    normalize_imagenet: bool = True,
) -> torch.Tensor: ...


def apply_window_map(
    values: np.ndarray | torch.Tensor,
    windows: Sequence[tuple[float, float]],
    normalize_imagenet: bool = True,
) -> np.ndarray | torch.Tensor:
    """Map single-channel physical intensities to multi-window float32 images (R-DT-4).

    Applies `ch_c = clip((v - c_c + w_c / 2) / w_c, 0, 1)` for each `(c_c, w_c)` window,
    followed by ImageNet mean/std normalization when `normalize_imagenet=True`.

    Accepts `[..., 1, H, W]` (e.g. `[S, 1, H, W]`, `[1, H, W]`) or un-channeled
    `[..., H, W]` (e.g. `[H, W]`, `[S, H, W]`), returning `[..., len(windows), H, W]`
    in float32 on the input's device (no host sync on accelerator tensors).
    """
    centers, widths = _validate_windows(windows, normalize_imagenet)
    has_channel_dim = _normalize_input_ndim(tuple(values.shape))
    num_channels = len(centers)

    if isinstance(values, torch.Tensor):
        v = values.to(dtype=torch.float32)
        if not has_channel_dim:
            v = v.unsqueeze(-3)  # [..., 1, H, W]
        c_t = torch.tensor(centers, dtype=torch.float32, device=v.device).view(num_channels, 1, 1)
        w_t = torch.tensor(widths, dtype=torch.float32, device=v.device).view(num_channels, 1, 1)
        mapped = torch.clamp((v - c_t + 0.5 * w_t) / w_t, min=0.0, max=1.0)
        if normalize_imagenet:
            mean_t = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=v.device).view(3, 1, 1)
            std_t = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=v.device).view(3, 1, 1)
            mapped = (mapped - mean_t) / std_t
        return mapped

    if isinstance(values, np.ndarray):
        v_np = np.asarray(values, dtype=np.float32)
        if not has_channel_dim:
            v_np = np.expand_dims(v_np, axis=-3)  # [..., 1, H, W]
        c_np = np.asarray(centers, dtype=np.float32).reshape(num_channels, 1, 1)
        w_np = np.asarray(widths, dtype=np.float32).reshape(num_channels, 1, 1)
        mapped_np = np.clip((v_np - c_np + np.float32(0.5) * w_np) / w_np, np.float32(0.0), np.float32(1.0))
        if normalize_imagenet:
            mean_np = np.asarray(IMAGENET_MEAN, dtype=np.float32).reshape(3, 1, 1)
            std_np = np.asarray(IMAGENET_STD, dtype=np.float32).reshape(3, 1, 1)
            mapped_np = (mapped_np - mean_np) / std_np
        return mapped_np.astype(np.float32, copy=False)

    raise TypeError(f"values must be a numpy.ndarray or torch.Tensor, got {type(values).__name__}.")


def select_size_bucket(h: int, w: int, buckets: Sequence[int], patch_size: int) -> int:
    """Choose the smallest size bucket >= max(h, w) divisible by `patch_size` (R-DT-3).

    If `max(h, w)` exceeds all valid buckets (or none are divisible by `patch_size`),
    rounds `max(h, w)` up to the next multiple of `patch_size`.
    """
    if h <= 0 or w <= 0:
        raise ValueError(f"Spatial dimensions (h, w) must be > 0, got ({h}, {w}).")
    if patch_size <= 0:
        raise ValueError(f"patch_size must be > 0, got {patch_size}.")

    target = max(h, w)
    valid_buckets = sorted(b for b in buckets if b > 0 and b % patch_size == 0)
    for bucket in valid_buckets:
        if bucket >= target:
            return int(bucket)
    return ((target + patch_size - 1) // patch_size) * patch_size


def pad_to_bucket(
    img: torch.Tensor,
    valid: torch.Tensor | None,
    buckets: Sequence[int],
    patch_size: int,
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int]]:
    """Zero-pad `[S, C, H, W]` on bottom/right to a static square size bucket (R-DT-3).

    Returns:
        (padded_img, padded_valid, (orig_h, orig_w))
        where `padded_img` has shape `[S, C, B_sz, B_sz]` and `padded_valid` is a
        bool tensor of shape `[S, B_sz, B_sz]` (False in padded regions).
    """
    if img.ndim != 4:
        raise ValueError(f"img must have shape [S, C, H, W], got {tuple(img.shape)}.")
    num_slices, _, orig_h, orig_w = img.shape
    bucket = select_size_bucket(orig_h, orig_w, buckets, patch_size)
    pad_h = bucket - orig_h
    pad_w = bucket - orig_w

    if pad_h > 0 or pad_w > 0:
        padded_img = F.pad(img, (0, pad_w, 0, pad_h), mode="constant", value=0.0)
    else:
        padded_img = img

    if valid is None:
        padded_valid = torch.zeros((num_slices, bucket, bucket), dtype=torch.bool, device=img.device)
        padded_valid[:, :orig_h, :orig_w] = True
    else:
        if valid.ndim != 3 or tuple(valid.shape) != (num_slices, orig_h, orig_w):
            raise ValueError(
                f"valid must have shape [{num_slices}, {orig_h}, {orig_w}], got {tuple(valid.shape)}."
            )
        valid_bool = valid.to(dtype=torch.bool, device=img.device)
        if pad_h > 0 or pad_w > 0:
            padded_valid = F.pad(valid_bool, (0, pad_w, 0, pad_h), mode="constant", value=False)
        else:
            padded_valid = valid_bool

    return padded_img, padded_valid, (orig_h, orig_w)


def pad_slice_batch(
    img: torch.Tensor,
    valid: torch.Tensor | None,
    slice_batch: int,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Pad a micro-batch `[n, C, H, W]` along dim 0 to fixed `slice_batch` (D-3, R-DT-3).

    Tail dummy slices are zero-filled in `img` and all-False in `valid`.

    Returns:
        (padded_img, padded_valid, n_real)
    """
    if slice_batch <= 0:
        raise ValueError(f"slice_batch must be >= 1, got {slice_batch}.")
    if img.ndim != 4:
        raise ValueError(f"img must have shape [n, C, H, W], got {tuple(img.shape)}.")
    n_real, channels, height, width = img.shape
    if n_real <= 0 or n_real > slice_batch:
        raise ValueError(
            f"Micro-batch slice count must satisfy 1 <= n <= slice_batch ({slice_batch}), got {n_real}."
        )

    if valid is None:
        valid_bool = torch.ones((n_real, height, width), dtype=torch.bool, device=img.device)
    else:
        if valid.ndim != 3 or tuple(valid.shape) != (n_real, height, width):
            raise ValueError(
                f"valid must have shape [{n_real}, {height}, {width}], got {tuple(valid.shape)}."
            )
        valid_bool = valid.to(dtype=torch.bool, device=img.device)

    pad_s = slice_batch - n_real
    if pad_s == 0:
        return img, valid_bool, n_real

    img_pad = torch.zeros((pad_s, channels, height, width), dtype=img.dtype, device=img.device)
    valid_pad = torch.zeros((pad_s, height, width), dtype=torch.bool, device=img.device)
    return torch.cat((img, img_pad), dim=0), torch.cat((valid_bool, valid_pad), dim=0), n_real


def iter_slice_batches(
    img: torch.Tensor,
    valid: torch.Tensor | None,
    slice_batch: int,
) -> Iterator[tuple[torch.Tensor, torch.Tensor, int]]:
    """Yield fixed-size micro-batches `[slice_batch, C, H, W]` across a slice stack (D-3, R-DT-3).

    Each yielded tuple is `(batch_img, batch_valid, n_real)`, where the final micro-batch
    is zero-padded to `slice_batch` with all-False `batch_valid` entries for padded tail slices.
    """
    if slice_batch <= 0:
        raise ValueError(f"slice_batch must be >= 1, got {slice_batch}.")
    if img.ndim != 4:
        raise ValueError(f"img must have shape [S, C, H, W], got {tuple(img.shape)}.")
    num_slices, _, height, width = img.shape
    if valid is not None and (valid.ndim != 3 or tuple(valid.shape) != (num_slices, height, width)):
        raise ValueError(
            f"valid must have shape [{num_slices}, {height}, {width}], got {tuple(valid.shape)}."
        )

    for start in range(0, num_slices, slice_batch):
        end = min(start + slice_batch, num_slices)
        chunk_img = img[start:end]
        chunk_valid = valid[start:end] if valid is not None else None
        yield pad_slice_batch(chunk_img, chunk_valid, slice_batch)


__all__ = [
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "apply_window_map",
    "iter_slice_batches",
    "pad_slice_batch",
    "pad_to_bucket",
    "select_size_bucket",
]
