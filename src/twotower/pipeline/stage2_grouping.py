from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from twotower.data.schema import (
    ROI,
    STATUS_ACCEPT,
    STATUS_COLLECT_DIFFERENT_DATA,
    SliceStack,
)

try:
    import cc3d as _cc3d
except ImportError:  # pragma: no cover - optional accelerator dependency
    _cc3d = None

_STRUCT_26 = np.ones((3, 3, 3), dtype=np.int32)
_DEFAULT_CLASS_NAMES: tuple[str, ...] = ("pore", "inclusion", "surface_deviation")


def _to_cpu_fp32_tensor(arr: torch.Tensor | np.ndarray, name: str) -> torch.Tensor:
    if isinstance(arr, torch.Tensor):
        return arr.detach().to(device="cpu", dtype=torch.float32)
    if isinstance(arr, np.ndarray):
        return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
    raise TypeError(f"{name} must be a torch.Tensor or numpy.ndarray, got {type(arr).__name__}.")


def _label_3d_components_26(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Label 3D binary mask with 26-connectivity using cc3d when installed, else SciPy."""
    if not np.any(mask):
        return np.zeros(mask.shape, dtype=np.int32), 0
    if _cc3d is not None:
        labeled, num_features = _cc3d.connected_components(
            np.ascontiguousarray(mask, dtype=np.uint8),
            connectivity=26,
            return_N=True,
        )
        return np.asarray(labeled, dtype=np.int32), int(num_features)
    labeled, num_features = ndimage.label(mask, structure=_STRUCT_26)
    return np.asarray(labeled, dtype=np.int32), int(num_features)


def upsample_dense_maps(
    logits_or_probs: torch.Tensor | np.ndarray,
    retrieval: torch.Tensor | np.ndarray,
    valid: np.ndarray,
    grid_hw: tuple[int, int],
    apply_sigmoid: bool = True,
    *,
    orig_hw: tuple[int, int] | None = None,
    padded_hw: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Bilinearly upsample patch-grid head outputs to dense CPU fp32 slice maps (R-S2-1).

    Upsamples classification outputs `[S, M, K]` -> `[S, K, H2, W2]` and retrieval scores
    `[S, M]` -> `[S, 1, H2, W2]` in fp32 (R-BE-6), crops to the valid `(orig_H, orig_W)`
    region, and masks invalid pixels to zero.

    Args:
        logits_or_probs: Patch logits or probabilities of shape `[S, M, K]`.
        retrieval:       Patch retrieval scores of shape `[S, M]` (or `[S, M, 1]`).
        valid:           Boolean mask `[S, H_v, W_v]` indicating valid (unpadded) pixels.
        grid_hw:         Patch grid dimensions `(gh, gw)` with `gh * gw == M`.
        apply_sigmoid:   If True, apply fp32 sigmoid to `logits_or_probs` before upsampling.
        orig_hw:         Optional unpadded spatial size `(orig_H, orig_W)` to crop from
                         a bucket-padded `valid` mask `[S, H_pad, W_pad]`.
        padded_hw:       Optional bucket-padded spatial size `(H_pad, W_pad)` to upsample
                         into prior to cropping to `orig_hw` (or `valid.shape[-2:]`).

    Returns:
        `(probs, retrieval_map)` as contiguous `np.float32` CPU arrays with shapes
        `[S, K, out_H, out_W]` and `[S, 1, out_H, out_W]`.
    """
    gh, gw = int(grid_hw[0]), int(grid_hw[1])
    if gh < 1 or gw < 1:
        raise ValueError(f"grid_hw dimensions must be >= 1, got {grid_hw}.")
    m_expected = gh * gw

    cls_t = _to_cpu_fp32_tensor(logits_or_probs, "logits_or_probs")
    if cls_t.ndim != 3:
        raise ValueError(
            f"logits_or_probs must have shape [S, M, K], got {tuple(cls_t.shape)}."
        )
    num_slices, m_cls, num_classes = cls_t.shape
    if m_cls != m_expected:
        raise ValueError(
            f"logits_or_probs token count M={m_cls} does not match grid_hw={grid_hw} (M={m_expected})."
        )
    if num_classes < 1:
        raise ValueError(f"logits_or_probs must have K >= 1 classes, got {num_classes}.")

    ret_t = _to_cpu_fp32_tensor(retrieval, "retrieval")
    if ret_t.ndim == 3 and ret_t.shape[2] == 1:
        ret_t = ret_t.squeeze(-1)
    if ret_t.ndim != 2 or tuple(ret_t.shape) != (num_slices, m_expected):
        raise ValueError(
            f"retrieval must have shape [{num_slices}, {m_expected}], got {tuple(ret_t.shape)}."
        )

    valid_np = np.asarray(valid, dtype=np.bool_)
    if valid_np.ndim != 3 or valid_np.shape[0] != num_slices:
        raise ValueError(
            f"valid must have shape [{num_slices}, H, W], got {valid_np.shape}."
        )
    vh, vw = int(valid_np.shape[1]), int(valid_np.shape[2])
    if vh < 1 or vw < 1:
        raise ValueError(f"valid spatial dimensions must be >= 1, got {(vh, vw)}.")

    if padded_hw is not None:
        up_h, up_w = int(padded_hw[0]), int(padded_hw[1])
        if up_h < 1 or up_w < 1:
            raise ValueError(f"padded_hw dimensions must be >= 1, got {padded_hw}.")
    else:
        up_h, up_w = vh, vw

    if orig_hw is not None:
        out_h, out_w = int(orig_hw[0]), int(orig_hw[1])
        if out_h < 1 or out_w < 1 or out_h > up_h or out_w > up_w:
            raise ValueError(
                f"orig_hw={orig_hw} must satisfy 1 <= orig_h <= {up_h} and 1 <= orig_w <= {up_w}."
            )
        if out_h > vh or out_w > vw:
            raise ValueError(
                f"orig_hw={orig_hw} exceeds valid spatial shape {(vh, vw)}."
            )
    else:
        out_h, out_w = vh, vw
        if out_h > up_h or out_w > up_w:
            raise ValueError(
                f"valid spatial shape {(vh, vw)} exceeds padded_hw={(up_h, up_w)}."
            )

    if apply_sigmoid:
        cls_t = torch.sigmoid(cls_t)

    cls_grid = cls_t.reshape(num_slices, gh, gw, num_classes).permute(0, 3, 1, 2).contiguous()
    ret_grid = ret_t.reshape(num_slices, 1, gh, gw).contiguous()

    probs_up = F.interpolate(cls_grid, size=(up_h, up_w), mode="bilinear", align_corners=False)
    ret_up = F.interpolate(ret_grid, size=(up_h, up_w), mode="bilinear", align_corners=False)

    probs_np = np.ascontiguousarray(probs_up[:, :, :out_h, :out_w].numpy(), dtype=np.float32)
    ret_np = np.ascontiguousarray(ret_up[:, :, :out_h, :out_w].numpy(), dtype=np.float32)

    valid_crop = valid_np[:, :out_h, :out_w]
    valid_bc = valid_crop[:, None, :, :]
    probs_np = np.where(valid_bc, probs_np, np.float32(0.0)).astype(np.float32, copy=False)
    ret_np = np.where(valid_bc, ret_np, np.float32(0.0)).astype(np.float32, copy=False)

    return probs_np, ret_np


def group_3d_candidates(
    probs: np.ndarray,
    retrieval: np.ndarray,
    stack: SliceStack,
    *,
    threshold: float = 0.5,
    min_slices: int = 2,
    margin_mm: float = 2.0,
    retrieval_anomaly_threshold: float | None = None,
    mode: str = "nominal",
    class_names: Sequence[str] = _DEFAULT_CLASS_NAMES,
) -> list[ROI]:
    """Group dense 2D per-slice predictions into coherent 3D candidate ROIs (R-S2-2..4).

    Args:
        probs:                       Dense class probabilities `[S, K, H2, W2]`.
        retrieval:                   Dense retrieval similarity `[S, 1, H2, W2]` or `[S, H2, W2]`.
        stack:                       Calibrated `SliceStack` providing physical geometry and `valid`.
        threshold:                   Probability threshold applied per class `k in 0..K-1`.
        min_slices:                  Minimum slice span to accept a 3D component (R-S2-3).
        margin_mm:                   Physical bounding-box padding in mm (R-S2-4).
        retrieval_anomaly_threshold: Optional threshold on `(1 - retrieval)` for unseen-anomaly
                                     channel `class_id = K` (Nominal-Prior Mode only, R-S2-2).
        mode:                        Prior conditioning mode (`"nominal"` or `"self"`).
        class_names:                 Human-readable names for classes `0..K-1`.

    Returns:
        List of `ROI` objects sorted by descending detection score.
    """
    if mode not in ("nominal", "self"):
        raise ValueError(f"mode must be 'nominal' or 'self', got {mode!r}.")
    if not math.isfinite(threshold) or threshold < 0.0 or threshold > 1.0:
        raise ValueError(f"threshold must be finite and in [0, 1], got {threshold}.")
    if min_slices < 1:
        raise ValueError(f"min_slices must be >= 1, got {min_slices}.")
    if not math.isfinite(margin_mm) or margin_mm < 0.0:
        raise ValueError(f"margin_mm must be finite and >= 0, got {margin_mm}.")
    if retrieval_anomaly_threshold is not None and (
        not math.isfinite(retrieval_anomaly_threshold) or retrieval_anomaly_threshold < 0.0
    ):
        raise ValueError(
            f"retrieval_anomaly_threshold must be finite and >= 0, got {retrieval_anomaly_threshold}."
        )

    probs_arr = np.asarray(probs, dtype=np.float32)
    num_slices, height, width = stack.shape
    if probs_arr.ndim != 4 or (probs_arr.shape[0], probs_arr.shape[2], probs_arr.shape[3]) != (
        num_slices,
        height,
        width,
    ):
        raise ValueError(
            f"probs must have shape [{num_slices}, K, {height}, {width}], got {probs_arr.shape}."
        )
    num_classes = int(probs_arr.shape[1])
    if num_classes < 1:
        raise ValueError(f"probs must have K >= 1 classes, got {num_classes}.")

    ret_arr = np.asarray(retrieval, dtype=np.float32)
    if ret_arr.ndim == 4 and ret_arr.shape[1] == 1:
        ret_3d = ret_arr[:, 0, :, :]
    elif ret_arr.ndim == 3:
        ret_3d = ret_arr
    else:
        raise ValueError(
            f"retrieval must have shape [{num_slices}, 1, {height}, {width}] or "
            f"[{num_slices}, {height}, {width}], got {ret_arr.shape}."
        )
    if ret_3d.shape != (num_slices, height, width):
        raise ValueError(
            f"retrieval spatial/slice shape {ret_3d.shape} does not match SliceStack {stack.shape}."
        )

    dy, dx = stack.spacing
    dz_step = (
        float(np.median(np.abs(np.diff(stack.z))))
        if num_slices > 1
        else float(np.median(stack.thickness))
    )
    z_min_fov = float(np.min(stack.z))
    z_max_fov = float(np.max(stack.z))
    x_max_fov = float(width) * dx
    y_max_fov = float(height) * dy

    pad_y_px = math.ceil(margin_mm / dy) if margin_mm > 0.0 else 0
    pad_x_px = math.ceil(margin_mm / dx) if margin_mm > 0.0 else 0

    # Build list of (class_id, class_name, binary_mask, score_volume) channels (R-S2-2)
    channels: list[tuple[int, str, np.ndarray, np.ndarray]] = []
    for k in range(num_classes):
        cname = str(class_names[k]) if k < len(class_names) else f"class_{k}"
        score_vol = probs_arr[:, k, :, :]
        mask_vol = (score_vol > threshold) & stack.valid
        channels.append((k, cname, mask_vol, score_vol))

    if retrieval_anomaly_threshold is not None and mode == "nominal":
        anom_vol = (1.0 - ret_3d).astype(np.float32, copy=False)
        anom_mask = (anom_vol > retrieval_anomaly_threshold) & stack.valid
        channels.append((num_classes, "unseen_anomaly", anom_mask, anom_vol))

    rois: list[ROI] = []
    for class_id, class_name, binary_mask, score_vol in channels:
        labeled, num_features = _label_3d_components_26(binary_mask)
        if num_features == 0:
            continue

        slices_per_comp = ndimage.find_objects(labeled)
        for comp_id, bbox_slices in enumerate(slices_per_comp, start=1):
            if bbox_slices is None:
                continue
            sl_z, sl_y, sl_x = bbox_slices
            s_start, s_end = int(sl_z.start), int(sl_z.stop)
            cy0, cy1 = int(sl_y.start), int(sl_y.stop)
            cx0, cx1 = int(sl_x.start), int(sl_x.stop)

            n_slices = s_end - s_start
            in_plane_extent_mm = max((cy1 - cy0) * dy, (cx1 - cx0) * dx)
            slice_thickness_mm = float(np.median(stack.thickness[s_start:s_end]))

            status = STATUS_ACCEPT
            reason = ""
            if n_slices < min_slices:
                if in_plane_extent_mm < slice_thickness_mm:
                    status = STATUS_COLLECT_DIFFERENT_DATA
                    reason = "target thinner than slice; thinner slices needed"
                else:
                    continue

            comp_sub = labeled[sl_z, sl_y, sl_x] == comp_id
            comp_scores = score_vol[sl_z, sl_y, sl_x][comp_sub]
            score = float(np.max(comp_scores))

            # Unpadded physical box centered on voxel centers: [(c0 - 0.5)*d, (c1 - 0.5)*d]
            z_comp = stack.z[s_start:s_end]
            z_lo_raw = float(np.min(z_comp))
            z_hi_raw = float(np.max(z_comp))

            x0_mm = max(0.0, (cx0 - 0.5) * dx - margin_mm)
            x1_mm = min(x_max_fov, (cx1 - 0.5) * dx + margin_mm)
            y0_mm = max(0.0, (cy0 - 0.5) * dy - margin_mm)
            y1_mm = min(y_max_fov, (cy1 - 0.5) * dy + margin_mm)
            z0_mm = max(z_min_fov, z_lo_raw - 0.5 * dz_step - margin_mm)
            z1_mm = min(z_max_fov, z_hi_raw + 0.5 * dz_step + margin_mm)

            # Guarantee lo <= hi even on degenerate single-slice stacks
            if x1_mm < x0_mm:
                x0_mm = x1_mm = min(max(0.0, cx0 * dx), x_max_fov)
            if y1_mm < y0_mm:
                y0_mm = y1_mm = min(max(0.0, cy0 * dy), y_max_fov)
            if z1_mm < z0_mm:
                z0_mm = z1_mm = z_lo_raw

            py0 = max(0, cy0 - pad_y_px)
            px0 = max(0, cx0 - pad_x_px)
            py1 = min(height, cy1 + pad_y_px)
            px1 = min(width, cx1 + pad_x_px)

            rois.append(
                ROI(
                    bbox_mm=((x0_mm, y0_mm, z0_mm), (x1_mm, y1_mm, z1_mm)),
                    slice_range=(s_start, s_end),
                    class_id=class_id,
                    score=score,
                    class_name=class_name,
                    status=status,
                    reason=reason,
                    bbox_px=(py0, px0, py1, px1),
                )
            )

    rois.sort(key=lambda r: (-r.score, r.class_id, r.slice_range, r.bbox_mm))
    return rois


__all__ = [
    "group_3d_candidates",
    "upsample_dense_maps",
]
