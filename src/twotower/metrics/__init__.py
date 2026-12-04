"""Evaluation metrics for detection, segmentation, and 3D metrology."""

from __future__ import annotations

from twotower.metrics.detection import (
    evaluate_3d_roi_detection,
    patch_auroc,
    recall_at_fpr,
)
from twotower.metrics.metrology import (
    evaluate_volume_uncertainty_coverage,
    in_plane_and_through_plane_errors,
)
from twotower.metrics.segmentation import (
    compute_patch_soft_targets,
    dice_score,
    iou_score,
)

__all__ = [
    "compute_patch_soft_targets",
    "dice_score",
    "evaluate_3d_roi_detection",
    "evaluate_volume_uncertainty_coverage",
    "in_plane_and_through_plane_errors",
    "iou_score",
    "patch_auroc",
    "recall_at_fpr",
]
