from __future__ import annotations

import math

import numpy as np

from twotower.data.schema import SliceStack


def extract_displacement_mm(positions_mm: np.ndarray) -> np.ndarray:
    """Convert 1D encoder displacements `[T]` or 6-DoF SE(3) poses `[T, 4, 4]` to 1D positions (mm).

    For 6-DoF pose sequences `[T, 4, 4]`, extracts the translation trajectory `t = poses[:, :3, 3]`
    and projects it onto the primary axis of translation oriented with positive canonical sign on
    its dominant coordinate (so pure Z-axis sweeps yield `t[:, 2]` directly and reversed sweeps
    decrease monotonically and are caught by the monotonicity audit).
    """
    arr = np.asarray(positions_mm, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("positions_mm must contain only finite values.")

    if arr.ndim == 1:
        if arr.shape[0] < 1:
            raise ValueError("positions_mm must contain at least one position.")
        return arr.copy()

    if arr.ndim == 3 and arr.shape[1:] == (4, 4):
        num_frames = arr.shape[0]
        if num_frames < 1:
            raise ValueError("positions_mm pose sequence must contain at least one pose.")
        translations = arr[:, :3, 3]  # [T, 3]
        if num_frames == 1:
            return np.array([float(translations[0, 2])], dtype=np.float64)

        centered = translations - translations.mean(axis=0, keepdims=True)
        spans = np.ptp(translations, axis=0)
        if float(np.max(spans)) < 1e-12:
            return translations[:, 2].copy()

        # Primary translation direction via SVD; fix canonical sign by dominant axis.
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        axis_dir = vh[0].astype(np.float64)
        dominant_idx = int(np.argmax(np.abs(axis_dir)))
        if axis_dir[dominant_idx] < 0.0:
            axis_dir = -axis_dir
        return (translations @ axis_dir).astype(np.float64)

    raise ValueError(
        f"positions_mm must have shape [T] or [T, 4, 4], got shape {arr.shape}."
    )


def _collapse_jitter_and_duplicates(
    pos: np.ndarray,
    frames: np.ndarray,
    eps: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray]:
    """Sort minor within-tolerance jitter and average frames sharing duplicate positions."""
    order = np.argsort(pos, kind="mergesort")
    pos_sorted = pos[order]
    frames_sorted = frames[order]

    unique_positions: list[float] = []
    unique_frames: list[np.ndarray] = []

    start = 0
    total = pos_sorted.shape[0]
    while start < total:
        end = start + 1
        while end < total and (pos_sorted[end] - pos_sorted[start]) <= eps:
            end += 1
        unique_positions.append(float(np.mean(pos_sorted[start:end])))
        if end - start == 1:
            unique_frames.append(frames_sorted[start])
        else:
            unique_frames.append(np.mean(frames_sorted[start:end], axis=0, dtype=np.float64))
        start = end

    return (
        np.asarray(unique_positions, dtype=np.float64),
        np.asarray(unique_frames, dtype=np.float32),
    )


def load_sequence_path_b(
    frames: np.ndarray,
    positions_mm: np.ndarray,
    spacing_mm: tuple[float, float],
    slice_thickness_mm: float,
    resample_mm: float = 0.5,
    max_backtrack_mm: float = 0.05,
    part_id: str = "part000",
) -> SliceStack:
    """Ingest a sequential 2D scan stream with monotonicity auditing and uniform resampling (R-IN-2).

    Args:
        frames:             2D frame sequence of shape `[T, H, W]` or `[T, 1, H, W]`.
        positions_mm:       1D encoder displacements `[T]` in mm, or 6-DoF SE(3) poses `[T, 4, 4]`.
        spacing_mm:         In-plane pixel spacing `(dy, dx)` in mm/px.
        slice_thickness_mm: Slice sensitivity profile FWHM in mm (> 0).
        resample_mm:        Uniform output slice spacing along displacement in mm (> 0).
        max_backtrack_mm:   Maximum tolerated negative displacement step / backtrack in mm (>= 0).
                            Any reversal exceeding this threshold raises `ValueError`.
        part_id:            Part identifier stored in the returned `SliceStack`.

    Returns:
        A validated `SliceStack` identical in schema to Path A (R-DT-2).
    """
    frame_arr = np.asarray(frames, dtype=np.float32)
    if frame_arr.ndim == 4 and frame_arr.shape[1] == 1:
        frame_arr = frame_arr[:, 0, :, :]
    elif frame_arr.ndim != 3:
        raise ValueError(
            f"Path B frames must have shape [T, H, W] or [T, 1, H, W], got {frame_arr.shape}."
        )

    num_frames, height, width = frame_arr.shape
    if num_frames < 1 or height < 1 or width < 1:
        raise ValueError(f"Path B frames dimensions must all be >= 1, got {frame_arr.shape}.")

    pos = extract_displacement_mm(positions_mm)
    if pos.shape[0] != num_frames:
        raise ValueError(
            f"positions_mm length ({pos.shape[0]}) must match number of frames ({num_frames})."
        )

    if len(spacing_mm) != 2:
        raise ValueError(f"spacing_mm must be a (dy, dx) pair, got {spacing_mm!r}.")
    dy, dx = float(spacing_mm[0]), float(spacing_mm[1])
    if not (math.isfinite(dy) and math.isfinite(dx)) or dy <= 0.0 or dx <= 0.0:
        raise ValueError(f"spacing_mm must contain strictly positive finite values, got {(dy, dx)}.")

    thickness_val = float(slice_thickness_mm)
    if not math.isfinite(thickness_val) or thickness_val <= 0.0:
        raise ValueError(f"slice_thickness_mm must be finite and > 0, got {slice_thickness_mm}.")

    step_mm = float(resample_mm)
    if not math.isfinite(step_mm) or step_mm <= 0.0:
        raise ValueError(f"resample_mm must be finite and > 0, got {resample_mm}.")

    backtrack_lim = float(max_backtrack_mm)
    if not math.isfinite(backtrack_lim) or backtrack_lim < 0.0:
        raise ValueError(f"max_backtrack_mm must be finite and >= 0, got {max_backtrack_mm}.")

    # Audit displacement monotonicity (reject single-step or cumulative reversals > max_backtrack_mm).
    if num_frames >= 2:
        diffs = np.diff(pos)
        min_diff = float(np.min(diffs))
        if min_diff < -backtrack_lim - 1e-12:
            raise ValueError(
                f"Non-monotonic displacement: reversal of {-min_diff:.6f} mm exceeds "
                f"max_backtrack_mm={backtrack_lim:.6f} mm."
            )
        running_max = np.maximum.accumulate(pos)
        max_cum_backtrack = float(np.max(running_max - pos))
        if max_cum_backtrack > backtrack_lim + 1e-12:
            raise ValueError(
                f"Non-monotonic displacement: cumulative backtrack of {max_cum_backtrack:.6f} mm "
                f"exceeds max_backtrack_mm={backtrack_lim:.6f} mm."
            )

    pos_unique, frames_unique = _collapse_jitter_and_duplicates(pos, frame_arr)

    if pos_unique.shape[0] == 1 or float(pos_unique[-1] - pos_unique[0]) <= 1e-12:
        z_grid = np.array([float(pos_unique[0])], dtype=np.float64)
        resampled = frames_unique[:1, None, :, :].astype(np.float32, copy=True)
    else:
        z_start = float(pos_unique[0])
        z_end = float(pos_unique[-1])
        span = z_end - z_start
        n_intervals = math.floor(span / step_mm + 1e-9)
        z_grid = z_start + np.arange(n_intervals + 1, dtype=np.float64) * step_mm
        z_grid = np.minimum(z_grid, z_end)

        idx_hi = np.searchsorted(pos_unique, z_grid, side="right")
        idx_hi = np.clip(idx_hi, 1, pos_unique.shape[0] - 1)
        idx_lo = idx_hi - 1

        z_lo = pos_unique[idx_lo]
        z_hi = pos_unique[idx_hi]
        denom = np.maximum(z_hi - z_lo, 1e-12)
        alpha = np.clip((z_grid - z_lo) / denom, 0.0, 1.0).astype(np.float32)
        w_hi = alpha[:, None, None]
        w_lo = np.float32(1.0) - w_hi

        interp = w_lo * frames_unique[idx_lo] + w_hi * frames_unique[idx_hi]
        resampled = np.ascontiguousarray(interp[:, None, :, :], dtype=np.float32)

    num_out = resampled.shape[0]
    thickness = np.full((num_out,), thickness_val, dtype=np.float64)
    valid = np.ones((num_out, height, width), dtype=np.bool_)

    return SliceStack(
        values=resampled,
        z=z_grid,
        thickness=thickness,
        spacing=(dy, dx),
        valid=valid,
        part_id=part_id,
    )


__all__ = [
    "extract_displacement_mm",
    "load_sequence_path_b",
]
