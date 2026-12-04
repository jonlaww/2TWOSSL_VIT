from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


def _validate_segmentation_pair(
    pred: np.ndarray,
    target: np.ndarray,
    eps: float,
) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    if p.shape != t.shape:
        raise ValueError(f"pred and target must have identical shapes, got {p.shape} vs {t.shape}.")
    if not math.isfinite(eps) or eps < 0.0:
        raise ValueError(f"eps must be finite and >= 0, got {eps}.")
    return p, t


def dice_score(pred: np.ndarray, target: np.ndarray, eps: float = 1e-6) -> float:
    """Compute binary or soft Dice coefficient between ``pred`` and ``target`` masks."""
    p, t = _validate_segmentation_pair(pred, target, eps)
    intersection = float(np.sum(p * t))
    denom = float(np.sum(p) + np.sum(t))
    if denom == 0.0 and eps == 0.0:
        return 1.0
    return float((2.0 * intersection + eps) / (denom + eps))


def iou_score(pred: np.ndarray, target: np.ndarray, eps: float = 1e-6) -> float:
    """Compute binary or soft Intersection-over-Union (Jaccard) between ``pred`` and ``target``."""
    p, t = _validate_segmentation_pair(pred, target, eps)
    intersection = float(np.sum(p * t))
    union = float(np.sum(p) + np.sum(t) - intersection)
    if union == 0.0 and eps == 0.0:
        return 1.0
    return float((intersection + eps) / (union + eps))


def compute_patch_soft_targets(
    gt_mask: np.ndarray | torch.Tensor,
    patch_size: int,
) -> torch.Tensor:
    """R-TR-3: Average-pool pixel ground-truth mask ``[S, K, H, W]`` to ``[S, M, K]`` patch coverage.

    Each patch target equals the fraction of positive pixels inside that ``patch_size x patch_size``
    patch, clamped to ``[0.0, 1.0]`` in fp32.
    """
    if patch_size < 1:
        raise ValueError(f"patch_size must be >= 1, got {patch_size}.")

    if isinstance(gt_mask, torch.Tensor):
        mask_t = gt_mask.to(dtype=torch.float32)
    else:
        mask_t = torch.as_tensor(np.asarray(gt_mask), dtype=torch.float32)

    if mask_t.ndim != 4:
        raise ValueError(
            f"gt_mask must have shape [S, K, H, W], got {tuple(mask_t.shape)}."
        )

    height, width = int(mask_t.shape[2]), int(mask_t.shape[3])
    if height == 0 or width == 0:
        raise ValueError(f"gt_mask spatial dimensions must be > 0, got {(height, width)}.")
    if height % patch_size != 0 or width % patch_size != 0:
        raise ValueError(
            f"gt_mask spatial dimensions {(height, width)} must be divisible by patch_size={patch_size}."
        )

    pooled = F.avg_pool2d(mask_t, kernel_size=patch_size, stride=patch_size)
    return pooled.flatten(2).transpose(1, 2).clamp(0.0, 1.0).contiguous()


__all__ = [
    "compute_patch_soft_targets",
    "dice_score",
    "iou_score",
]
