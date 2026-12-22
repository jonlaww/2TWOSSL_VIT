from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from twotower.data.schema import ROI


def _validate_binary_scores_targets(
    scores: np.ndarray,
    targets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Flatten and validate score and binary target arrays for ROC metrics."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    t_raw = np.asarray(targets).ravel()

    if s.size != t_raw.size:
        raise ValueError(f"scores and targets must have equal size, got {s.size} vs {t_raw.size}.")
    if s.size == 0:
        raise ValueError("scores and targets must be non-empty.")
    if not np.all(np.isfinite(s)):
        raise ValueError("scores must contain only finite values.")

    if t_raw.dtype == np.bool_:
        y = t_raw
    else:
        t_num = np.asarray(t_raw, dtype=np.float64)
        if not np.all(np.isfinite(t_num)):
            raise ValueError("targets must contain only finite values.")
        if np.any(t_num < 0.0):
            raise ValueError("targets must be non-negative binary or coverage labels.")
        y = t_num > 0.0

    return s, y


def _exact_roc_curve(scores: np.ndarray, y_true: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact (fpr, tpr) ROC operating points with proper tie grouping in pure NumPy."""
    n_pos = int(np.count_nonzero(y_true))
    n_neg = int(y_true.size - n_pos)

    order = np.argsort(-scores, kind="mergesort")
    s_sorted = scores[order]
    y_sorted = y_true[order]

    tps_all = np.cumsum(y_sorted, dtype=np.float64)
    fps_all = np.cumsum(~y_sorted, dtype=np.float64)

    distinct_idx = np.flatnonzero(np.diff(s_sorted) != 0.0)
    threshold_idxs = np.concatenate((distinct_idx, np.array([s_sorted.size - 1], dtype=np.intp)))

    tps = np.concatenate((np.array([0.0], dtype=np.float64), tps_all[threshold_idxs]))
    fps = np.concatenate((np.array([0.0], dtype=np.float64), fps_all[threshold_idxs]))

    tpr = tps / float(n_pos)
    fpr = fps / float(n_neg)
    return fpr, tpr


def patch_auroc(scores: np.ndarray, targets: np.ndarray) -> float:
    """Compute exact ROC AUC in pure NumPy using grouped-tie trapezoidal integration.

    Returns ``float('nan')`` if ``targets`` contains only one class (all positive or all negative).
    Constant scores with both classes present yield ``0.5``.
    """
    s, y = _validate_binary_scores_targets(scores, targets)
    n_pos = int(np.count_nonzero(y))
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    fpr, tpr = _exact_roc_curve(s, y)
    auc = float(np.sum(np.diff(fpr) * (tpr[:-1] + tpr[1:]) * 0.5))
    return float(np.clip(auc, 0.0, 1.0))


def recall_at_fpr(scores: np.ndarray, targets: np.ndarray, max_fpr: float = 0.01) -> float:
    """Compute maximum achievable recall (TPR) at FPR <= ``max_fpr`` (M2/M3 stop gates).

    Returns ``float('nan')`` if ``targets`` contains only one class.
    """
    if not math.isfinite(max_fpr) or max_fpr < 0.0 or max_fpr > 1.0:
        raise ValueError(f"max_fpr must be finite and in [0, 1], got {max_fpr}.")

    s, y = _validate_binary_scores_targets(scores, targets)
    n_pos = int(np.count_nonzero(y))
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    fpr, tpr = _exact_roc_curve(s, y)
    valid = fpr <= (max_fpr + 1e-12)
    return float(np.max(tpr[valid]))


def _parse_bbox_mm(bbox: Any) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(bbox, dtype=np.float64)
    if arr.shape != (2, 3) or not np.all(np.isfinite(arr)):
        raise ValueError(f"3D bbox_mm must have shape (2, 3) with finite values, got {bbox!r}.")
    lo, hi = arr[0], arr[1]
    if np.any(lo > hi):
        raise ValueError(f"3D bbox_mm lower bounds must be <= upper bounds, got {bbox!r}.")
    return lo, hi


def _bbox_3d_iou(
    lo1: np.ndarray,
    hi1: np.ndarray,
    lo2: np.ndarray,
    hi2: np.ndarray,
) -> float:
    inter_lo = np.maximum(lo1, lo2)
    inter_hi = np.minimum(hi1, hi2)
    inter_dims = np.maximum(0.0, inter_hi - inter_lo)
    inter_vol = float(np.prod(inter_dims))
    vol1 = float(np.prod(np.maximum(0.0, hi1 - lo1)))
    vol2 = float(np.prod(np.maximum(0.0, hi2 - lo2)))
    union = vol1 + vol2 - inter_vol
    if union <= 0.0:
        return 0.0
    return inter_vol / union


def _parse_gt_target(gt: Mapping[str, Any]) -> dict[str, Any]:
    """Parse a ground-truth target dictionary (3D bbox, sphere, or center point)."""
    has_bbox = "bbox_mm" in gt or "bbox" in gt
    bbox_key = "bbox_mm" if "bbox_mm" in gt else ("bbox" if "bbox" in gt else None)

    center_key = "center_mm" if "center_mm" in gt else ("center" if "center" in gt else None)
    radius_key = "radius_mm" if "radius_mm" in gt else ("radius" if "radius" in gt else None)

    lo: np.ndarray | None = None
    hi: np.ndarray | None = None
    center: np.ndarray | None = None
    radius: float | None = None

    if bbox_key is not None:
        lo, hi = _parse_bbox_mm(gt[bbox_key])
        center = 0.5 * (lo + hi)

    if center_key is not None:
        c_arr = np.asarray(gt[center_key], dtype=np.float64)
        if c_arr.shape != (3,) or not np.all(np.isfinite(c_arr)):
            raise ValueError(f"GT center must have shape (3,) with finite values, got {gt[center_key]!r}.")
        center = c_arr

    if radius_key is not None and gt[radius_key] is not None:
        r_val = float(gt[radius_key])
        if not math.isfinite(r_val) or r_val < 0.0:
            raise ValueError(f"GT radius must be finite and >= 0, got {r_val}.")
        radius = r_val
        if lo is None and center is not None:
            lo = center - r_val
            hi = center + r_val

    if center is None:
        raise ValueError(
            "Each ground-truth entry must contain 'bbox_mm'/'bbox' or 'center_mm'/'center'."
        )

    class_id = int(gt["class_id"]) if gt.get("class_id") is not None else None
    class_name_raw = gt.get("class_name", gt.get("class"))
    class_name = str(class_name_raw) if class_name_raw is not None and str(class_name_raw) != "" else None

    return {
        "has_explicit_bbox": has_bbox,
        "lo": lo,
        "hi": hi,
        "center": center,
        "radius": radius,
        "class_id": class_id,
        "class_name": class_name,
    }


def _classes_compatible(roi: ROI, gt_parsed: Mapping[str, Any]) -> bool:
    if gt_parsed["class_id"] is not None:
        return roi.class_id == gt_parsed["class_id"]
    if gt_parsed["class_name"] is not None and roi.class_name != "":
        return roi.class_name == gt_parsed["class_name"]
    return True


def _pair_match_quality(
    pred_lo: np.ndarray,
    pred_hi: np.ndarray,
    gt_parsed: Mapping[str, Any],
    match_dist_mm: float | None,
    iou_threshold: float,
) -> tuple[bool, float, float]:
    """Evaluate whether a predicted ROI bbox matches a parsed GT target.

    Returns ``(is_match, iou, center_dist_mm)``.
    """
    pred_center = 0.5 * (pred_lo + pred_hi)
    gt_center: np.ndarray = gt_parsed["center"]
    dist_mm = float(np.linalg.norm(pred_center - gt_center))

    gt_lo: np.ndarray | None = gt_parsed["lo"]
    gt_hi: np.ndarray | None = gt_parsed["hi"]
    iou = _bbox_3d_iou(pred_lo, pred_hi, gt_lo, gt_hi) if (gt_lo is not None and gt_hi is not None) else 0.0
    center_inside_pred = bool(np.all(gt_center >= pred_lo) and np.all(gt_center <= pred_hi))

    if gt_parsed["has_explicit_bbox"]:
        is_match = iou >= iou_threshold
        if match_dist_mm is not None:
            is_match = is_match or (dist_mm <= match_dist_mm)
        return is_match, iou, dist_mm

    radius: float | None = gt_parsed["radius"]
    if match_dist_mm is not None:
        is_match = dist_mm <= match_dist_mm
        if radius is not None:
            is_match = is_match or (iou >= iou_threshold)
        return is_match, iou, dist_mm

    if radius is not None:
        is_match = (iou >= iou_threshold) or (center_inside_pred and dist_mm <= radius)
        return is_match, iou, dist_mm

    return center_inside_pred, iou, dist_mm


def evaluate_3d_roi_detection(
    pred_rois: Sequence[ROI],
    gt_boxes_or_centers: Sequence[dict[str, Any]],
    match_dist_mm: float | None = None,
    iou_threshold: float = 0.05,
    n_parts: int | None = None,
) -> dict[str, float]:
    """Evaluate 3D ROI detection performance against ground-truth boxes or sphere/point centers (T-9).

    Greedy one-to-one matching is performed in descending ``ROI.score`` order.

    Args:
        pred_rois:           Predicted 3D ``ROI`` instances.
        gt_boxes_or_centers: Sequence of ground-truth dicts containing ``bbox_mm``/``bbox``
                             and/or ``center_mm``/``center`` (with optional ``radius_mm``/``radius``,
                             ``class_id``, ``class_name``, ``part_id``).
        match_dist_mm:       Optional center-to-center distance threshold in mm.
        iou_threshold:       3D bounding-box IoU threshold for box/sphere matching.
        n_parts:             Optional number of evaluated parts for ``false_positives_per_part``.
                             Defaults to distinct ``part_id`` entries in GT if present, else 1.

    Returns:
        Dictionary with ``recall``, ``precision``, ``true_positives``, ``false_positives``,
        ``false_negatives``, ``false_positives_per_part``, ``n_pred``, ``n_gt``, and ``n_parts``.
    """
    if match_dist_mm is not None and (not math.isfinite(match_dist_mm) or match_dist_mm < 0.0):
        raise ValueError(f"match_dist_mm must be finite and >= 0, got {match_dist_mm}.")
    if not math.isfinite(iou_threshold) or iou_threshold < 0.0 or iou_threshold > 1.0:
        raise ValueError(f"iou_threshold must be finite and in [0, 1], got {iou_threshold}.")

    if n_parts is None:
        part_ids = {gt["part_id"] for gt in gt_boxes_or_centers if "part_id" in gt and gt["part_id"] is not None}
        resolved_parts = max(1, len(part_ids))
    else:
        if n_parts < 1:
            raise ValueError(f"n_parts must be >= 1, got {n_parts}.")
        resolved_parts = int(n_parts)

    parsed_gts = [_parse_gt_target(gt) for gt in gt_boxes_or_centers]
    sorted_rois = sorted(pred_rois, key=lambda r: r.score, reverse=True)

    matched_gt: set[int] = set()
    tp = 0
    fp = 0

    for roi in sorted_rois:
        pred_lo, pred_hi = _parse_bbox_mm(roi.bbox_mm)
        best_idx: int | None = None
        best_key: tuple[float, float] | None = None

        for gt_idx, gt_parsed in enumerate(parsed_gts):
            if gt_idx in matched_gt:
                continue
            if not _classes_compatible(roi, gt_parsed):
                continue
            is_match, iou, dist_mm = _pair_match_quality(
                pred_lo,
                pred_hi,
                gt_parsed,
                match_dist_mm=match_dist_mm,
                iou_threshold=iou_threshold,
            )
            if not is_match:
                continue
            candidate_key = (iou, -dist_mm)
            if best_key is None or candidate_key > best_key:
                best_key = candidate_key
                best_idx = gt_idx

        if best_idx is not None:
            matched_gt.add(best_idx)
            tp += 1
        else:
            fp += 1

    return _detection_summary(tp, fp, n_gt=len(parsed_gts), n_parts=resolved_parts)


def _detection_summary(tp: int, fp: int, *, n_gt: int, n_parts: int) -> dict[str, float]:
    n_pred = tp + fp
    recall = float(tp / n_gt) if n_gt > 0 else 1.0
    if n_pred > 0:
        precision = float(tp / n_pred)
    else:
        precision = 1.0 if n_gt == 0 else 0.0

    return {
        "recall": recall,
        "precision": precision,
        "true_positives": float(tp),
        "false_positives": float(fp),
        "false_negatives": float(n_gt - tp),
        "false_positives_per_part": float(fp / n_parts),
        "n_pred": float(n_pred),
        "n_gt": float(n_gt),
        "n_parts": float(n_parts),
    }


def evaluate_3d_roi_detection_by_part(
    parts: Sequence[tuple[Sequence[ROI], Sequence[dict[str, Any]]]],
    match_dist_mm: float | None = None,
    iou_threshold: float = 0.05,
) -> dict[str, float]:
    """Evaluate `(pred_rois, ground_truth)` pairs part by part and pool the counts.

    `ROI` carries no part ID and every part has its own coordinate frame, so ROIs from several
    parts must not be matched in a single `evaluate_3d_roi_detection` call.
    """
    if not parts:
        raise ValueError("parts must be non-empty.")
    results = [
        evaluate_3d_roi_detection(rois, gts, match_dist_mm, iou_threshold, n_parts=1) for rois, gts in parts
    ]
    return _detection_summary(
        sum(int(r["true_positives"]) for r in results),
        sum(int(r["false_positives"]) for r in results),
        n_gt=sum(int(r["n_gt"]) for r in results),
        n_parts=len(parts),
    )


__all__ = [
    "evaluate_3d_roi_detection",
    "evaluate_3d_roi_detection_by_part",
    "patch_auroc",
    "recall_at_fpr",
]
