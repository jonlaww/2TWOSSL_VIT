from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from scipy import ndimage
from torch import nn


class Stride1CNNRefiner(nn.Module):
    """Stride-1 dilated 2D CNN spatial boundary refiner (R-S3-2).

    Architecture:
        6 x [Conv2d(in_ch, 32, kernel_size=3, stride=1, padding=d, dilation=d),
             GroupNorm(8, 32), GELU]
        with dilations (1, 1, 2, 4, 1, 1), followed by Conv2d(32, 1, kernel_size=1).

    The effective receptive field is `1 + sum(2 * d) = 21` pixels, which exceeds
    one ViT patch (`p <= 16`) so the refiner can repair patch-grid seams at native
    resolution without spatial downsampling.
    """

    def __init__(
        self,
        in_channels: int = 4,
        channels: int = 32,
        num_groups: int = 8,
        dilations: tuple[int, ...] = (1, 1, 2, 4, 1, 1),
    ) -> None:
        super().__init__()
        if in_channels < 1:
            raise ValueError(f"in_channels must be >= 1, got {in_channels}.")
        if channels < 1 or channels % num_groups != 0:
            raise ValueError(f"channels ({channels}) must be a positive multiple of num_groups ({num_groups}).")
        if not dilations or any(d < 1 for d in dilations):
            raise ValueError(f"dilations must contain positive integers, got {dilations!r}.")

        self.in_channels = in_channels
        self.channels = channels
        self.num_groups = num_groups
        self.dilations = tuple(int(d) for d in dilations)

        layers: list[nn.Module] = []
        cur_in = in_channels
        for dilation in self.dilations:
            layers.append(
                nn.Conv2d(
                    cur_in,
                    channels,
                    kernel_size=3,
                    stride=1,
                    padding=dilation,
                    dilation=dilation,
                )
            )
            layers.append(nn.GroupNorm(num_groups, channels))
            layers.append(nn.GELU())
            cur_in = channels

        self.backbone = nn.Sequential(*layers)
        self.head = nn.Conv2d(channels, 1, kernel_size=1)

    @property
    def receptive_field(self) -> int:
        """Theoretical receptive field in pixels for stride-1 3x3 dilated convolutions."""
        return 1 + sum(2 * d for d in self.dilations)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Refine native-resolution ROI crops `[B, 4, H, W]` -> `[B, 1, H, W]` logits."""
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError(
                f"Stride1CNNRefiner expects input [B, {self.in_channels}, H, W], got {tuple(x.shape)}."
            )
        return self.head(self.backbone(x))


def sobel_gradient_magnitude(raw_slice: np.ndarray) -> np.ndarray:
    """Compute 2D Sobel gradient magnitude on CPU via SciPy (D-4, R-S3-1).

    Args:
        raw_slice: 2D array `[H, W]` of raw physical intensities.
    Returns:
        2D float32 array `[H, W]` of gradient magnitudes `sqrt(gx^2 + gy^2)`.
    """
    arr = np.asarray(raw_slice, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"raw_slice must be 2D [H, W], got shape {arr.shape}.")
    gy = ndimage.sobel(arr, axis=0, mode="reflect")
    gx = ndimage.sobel(arr, axis=1, mode="reflect")
    return np.hypot(gx, gy).astype(np.float32, copy=False)


def _select_crop_bucket(hc: int, wc: int, crop_buckets: Sequence[int]) -> int:
    valid_buckets = sorted(int(b) for b in crop_buckets if b > 0)
    if not valid_buckets:
        raise ValueError("crop_buckets must contain at least one positive integer.")
    target = max(hc, wc)
    for bucket in valid_buckets:
        if bucket >= target:
            return bucket
    return ((target + 63) // 64) * 64


def build_refiner_crop(
    raw_slice: np.ndarray,
    prob_slice: np.ndarray,
    retrieval_slice: np.ndarray,
    bbox_px: tuple[int, int, int, int],
    crop_buckets: Sequence[int] = (64, 128, 256, 512),
) -> tuple[np.ndarray, tuple[int, int]]:
    """Extract and static-bucket-pad a 4-channel refiner input crop on CPU (R-S3-1, D-3, D-4).

    Channels:
        0: Z-score normalized raw intensity within the ROI crop.
        1: Scale-normalized Sobel gradient magnitude computed from `raw_slice` (with 1-px halo).
        2: Upsampled class probability map.
        3: Upsampled retrieval similarity map.

    Args:
        raw_slice:       2D `[H, W]` physical raw slice.
        prob_slice:      2D `[H, W]` upsampled class probability slice.
        retrieval_slice: 2D `[H, W]` upsampled retrieval score slice.
        bbox_px:         `(y0, x0, y1, x1)` half-open pixel crop bounds.
        crop_buckets:    Static square bucket sizes for zero-padding.
    Returns:
        `(padded_crop, (Hc, Wc))` where `padded_crop` has shape `[4, B, B]` (`float32`).
    """
    raw_arr = np.asarray(raw_slice, dtype=np.float32)
    prob_arr = np.asarray(prob_slice, dtype=np.float32)
    ret_arr = np.asarray(retrieval_slice, dtype=np.float32)

    if raw_arr.ndim != 2 or prob_arr.ndim != 2 or ret_arr.ndim != 2:
        raise ValueError(
            f"raw_slice, prob_slice, and retrieval_slice must all be 2D, got "
            f"{raw_arr.shape}, {prob_arr.shape}, {ret_arr.shape}."
        )
    if raw_arr.shape != prob_arr.shape or raw_arr.shape != ret_arr.shape:
        raise ValueError(
            f"Slice shapes must match, got raw={raw_arr.shape}, prob={prob_arr.shape}, ret={ret_arr.shape}."
        )

    h, w = raw_arr.shape
    y0, x0, y1, x1 = (int(v) for v in bbox_px)
    if y0 < 0 or x0 < 0 or y1 > h or x1 > w or y1 <= y0 or x1 <= x0:
        raise ValueError(
            f"bbox_px={(y0, x0, y1, x1)} is invalid for slice shape {(h, w)}; "
            "expected 0 <= y0 < y1 <= H and 0 <= x0 < x1 <= W."
        )

    hc, wc = y1 - y0, x1 - x0

    # Channel 0: per-crop z-score normalized raw intensity
    raw_crop = raw_arr[y0:y1, x0:x1]
    raw_mean = float(raw_crop.mean())
    raw_std = float(raw_crop.std())
    raw_norm = (raw_crop - raw_mean) / (raw_std + 1e-6) if raw_std > 0.0 else np.zeros_like(raw_crop)

    # Channel 1: Sobel gradient magnitude computed with a 1-px halo to avoid crop-border artifacts
    hy0, hy1 = max(0, y0 - 1), min(h, y1 + 1)
    hx0, hx1 = max(0, x0 - 1), min(w, x1 + 1)
    halo_grad = sobel_gradient_magnitude(raw_arr[hy0:hy1, hx0:hx1])
    grad_crop = halo_grad[y0 - hy0 : y1 - hy0, x0 - hx0 : x1 - hx0]
    grad_max = float(grad_crop.max())
    grad_norm = grad_crop / grad_max if grad_max > 0.0 else np.zeros_like(grad_crop)

    # Channels 2 & 3: upsampled class probability and retrieval score
    prob_crop = prob_arr[y0:y1, x0:x1]
    ret_crop = ret_arr[y0:y1, x0:x1]

    bucket = _select_crop_bucket(hc, wc, crop_buckets)
    padded = np.zeros((4, bucket, bucket), dtype=np.float32)
    padded[0, :hc, :wc] = raw_norm
    padded[1, :hc, :wc] = grad_norm
    padded[2, :hc, :wc] = prob_crop
    padded[3, :hc, :wc] = ret_crop
    return padded, (hc, wc)


__all__ = [
    "Stride1CNNRefiner",
    "build_refiner_crop",
    "sobel_gradient_magnitude",
]
