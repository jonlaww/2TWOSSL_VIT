from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from twotower.data.schema import MeasurementRecord

BBox3D = Sequence[Sequence[float]]


def _validate_bbox_3d(bbox_mm: BBox3D, name: str) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(bbox_mm, dtype=np.float64)
    if arr.shape != (2, 3) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must have shape (2, 3) with finite values, got {bbox_mm!r}.")
    lo, hi = arr[0], arr[1]
    if np.any(lo > hi):
        raise ValueError(f"{name} lower bounds must be <= upper bounds, got {bbox_mm!r}.")
    return lo, hi


def evaluate_volume_uncertainty_coverage(
    records: Sequence[MeasurementRecord],
    true_volumes_mm3: Sequence[float],
    k_sigma: float = 2.0,
) -> dict[str, float]:
    """Evaluate T-10 volume uncertainty coverage and signed/absolute/RMS volume errors.

    Checks ``|V_pred - V_true| <= k_sigma * sigma_V_stat`` across targets and reports
    ``mean_signed_error_mm3`` beside coverage so any coherent bias is visible.
    """
    if len(records) != len(true_volumes_mm3):
        raise ValueError(
            f"records and true_volumes_mm3 must have the same length, "
            f"got {len(records)} vs {len(true_volumes_mm3)}."
        )
    if not math.isfinite(k_sigma) or k_sigma < 0.0:
        raise ValueError(f"k_sigma must be finite and >= 0, got {k_sigma}.")

    n_targets = len(records)
    if n_targets == 0:
        return {
            "coverage_fraction": float("nan"),
            "mean_signed_error_mm3": float("nan"),
            "mean_abs_error_mm3": float("nan"),
            "rms_error_mm3": float("nan"),
            "n_targets": 0.0,
        }

    v_true = np.asarray(true_volumes_mm3, dtype=np.float64)
    if v_true.ndim != 1 or not np.all(np.isfinite(v_true)):
        raise ValueError("true_volumes_mm3 must be a 1D sequence of finite floats.")

    v_pred = np.array([rec.volume_mm3.value for rec in records], dtype=np.float64)
    sigma_stat = np.array([rec.volume_mm3.sigma_stat for rec in records], dtype=np.float64)

    signed_err = v_pred - v_true
    abs_err = np.abs(signed_err)
    covered = abs_err <= (k_sigma * sigma_stat)

    return {
        "coverage_fraction": float(np.mean(covered)),
        "mean_signed_error_mm3": float(np.mean(signed_err)),
        "mean_abs_error_mm3": float(np.mean(abs_err)),
        "rms_error_mm3": float(np.sqrt(np.mean(signed_err * signed_err))),
        "n_targets": float(n_targets),
    }


def in_plane_and_through_plane_errors(
    pred_bbox_mm: BBox3D,
    true_bbox_mm: BBox3D,
    slice_thickness_mm: float | None = None,
) -> dict[str, float]:
    """Report in-plane (xy) and through-plane (z) 3D boundary errors separately (§6.5).

    Expects bounding boxes formatted as ``((x0, y0, z0), (x1, y1, z1))`` in mm.
    """
    pred_lo, pred_hi = _validate_bbox_3d(pred_bbox_mm, "pred_bbox_mm")
    true_lo, true_hi = _validate_bbox_3d(true_bbox_mm, "true_bbox_mm")

    if slice_thickness_mm is not None and (
        not math.isfinite(slice_thickness_mm) or slice_thickness_mm <= 0.0
    ):
        raise ValueError(
            f"slice_thickness_mm must be finite and strictly positive, got {slice_thickness_mm}."
        )

    xy_face_errors = np.array(
        [
            abs(pred_lo[0] - true_lo[0]),
            abs(pred_hi[0] - true_hi[0]),
            abs(pred_lo[1] - true_lo[1]),
            abs(pred_hi[1] - true_hi[1]),
        ],
        dtype=np.float64,
    )
    z_face_errors = np.array(
        [
            abs(pred_lo[2] - true_lo[2]),
            abs(pred_hi[2] - true_hi[2]),
        ],
        dtype=np.float64,
    )

    pred_center = 0.5 * (pred_lo + pred_hi)
    true_center = 0.5 * (true_lo + true_hi)
    pred_extent = pred_hi - pred_lo
    true_extent = true_hi - true_lo

    result: dict[str, float] = {
        "in_plane_mean_error_mm": float(np.mean(xy_face_errors)),
        "in_plane_max_error_mm": float(np.max(xy_face_errors)),
        "in_plane_rms_error_mm": float(np.sqrt(np.mean(xy_face_errors * xy_face_errors))),
        "in_plane_center_error_mm": float(
            math.hypot(pred_center[0] - true_center[0], pred_center[1] - true_center[1])
        ),
        "in_plane_extent_error_mm": float(
            0.5 * (abs(pred_extent[0] - true_extent[0]) + abs(pred_extent[1] - true_extent[1]))
        ),
        "through_plane_mean_error_mm": float(np.mean(z_face_errors)),
        "through_plane_max_error_mm": float(np.max(z_face_errors)),
        "through_plane_rms_error_mm": float(np.sqrt(np.mean(z_face_errors * z_face_errors))),
        "through_plane_center_error_mm": float(abs(pred_center[2] - true_center[2])),
        "through_plane_extent_error_mm": float(abs(pred_extent[2] - true_extent[2])),
    }

    if slice_thickness_mm is not None:
        result["through_plane_error_in_slices"] = float(
            result["through_plane_mean_error_mm"] / slice_thickness_mm
        )
        result["through_plane_within_slice_thickness"] = float(
            result["through_plane_max_error_mm"] <= slice_thickness_mm
        )

    return result


__all__ = [
    "evaluate_volume_uncertainty_coverage",
    "in_plane_and_through_plane_errors",
]
