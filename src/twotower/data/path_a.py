from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from twotower.data.schema import SliceStack


def _validate_positive_spacing_3d(spacing_mm: tuple[float, float, float]) -> tuple[float, float, float]:
    if len(spacing_mm) != 3:
        raise ValueError(f"spacing_mm must have 3 elements (s0, s1, s2), got {spacing_mm!r}.")
    vals = (float(spacing_mm[0]), float(spacing_mm[1]), float(spacing_mm[2]))
    if any(not math.isfinite(v) or v <= 0.0 for v in vals):
        raise ValueError(f"spacing_mm entries must be finite and strictly positive, got {vals}.")
    return vals


def _resolve_thickness(slice_thickness_mm: float | np.ndarray, num_slices: int) -> np.ndarray:
    arr = np.asarray(slice_thickness_mm, dtype=np.float64)
    if arr.ndim == 0:
        val = float(arr.item())
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"slice_thickness_mm must be finite and > 0, got {val}.")
        return np.full((num_slices,), val, dtype=np.float64)
    if arr.ndim == 1 and arr.shape == (num_slices,):
        if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
            raise ValueError("slice_thickness_mm array must be finite and strictly positive.")
        return arr.copy()
    raise ValueError(
        f"slice_thickness_mm must be a scalar or 1D array of length {num_slices}, got shape {arr.shape}."
    )


def load_volume_path_a(
    volume: np.ndarray,
    spacing_mm: tuple[float, float, float],
    slice_thickness_mm: float | np.ndarray,
    axis: int = 0,
    z_origin_mm: float = 0.0,
    part_id: str = "part000",
) -> SliceStack:
    """Ingest a calibrated 3D volumetric grid along a configured slice axis (R-IN-1).

    Args:
        volume:             3D array of physical intensities (e.g. attenuation), shape `(D0, D1, D2)`.
        spacing_mm:         Voxel spacing `(s0, s1, s2)` in mm corresponding to axes `(0, 1, 2)` of `volume`.
        slice_thickness_mm: Slice sensitivity profile FWHM in mm (scalar or `[S]` array).
        axis:               Axis of `volume` to extract slices along (`0`, `1`, or `2`; negative allowed).
        z_origin_mm:        Physical position in mm of slice index 0 along the slice axis.
        part_id:            Part identifier stored in the returned `SliceStack`.

    Returns:
        A validated `SliceStack` with `values` of shape `[S, 1, H, W]` (float32), `z` of shape `[S]`
        (float64), `thickness` of shape `[S]` (float64), `spacing=(dy, dx)`, and all-True `valid`.
    """
    vol_arr = np.asarray(volume)
    if vol_arr.ndim != 3:
        raise ValueError(f"Path A volume must be a 3D array, got shape {vol_arr.shape}.")
    if not np.issubdtype(vol_arr.dtype, np.number):
        raise ValueError(f"Path A volume must have numeric dtype, got {vol_arr.dtype}.")

    if axis < -3 or axis > 2:
        raise ValueError(f"axis must be in [-3, 2] for a 3D volume, got {axis}.")
    norm_axis = axis % 3

    s0, s1, s2 = _validate_positive_spacing_3d(spacing_mm)
    spacings = (s0, s1, s2)

    z_origin = float(z_origin_mm)
    if not math.isfinite(z_origin):
        raise ValueError(f"z_origin_mm must be finite, got {z_origin_mm}.")

    # Move the slice axis to dim 0 while preserving the relative order of the remaining 2 axes.
    reordered = np.moveaxis(vol_arr, norm_axis, 0)
    num_slices, height, width = reordered.shape
    remaining_axes = [idx for idx in range(3) if idx != norm_axis]

    dz = spacings[norm_axis]
    dy = spacings[remaining_axes[0]]
    dx = spacings[remaining_axes[1]]

    values = np.ascontiguousarray(reordered[:, None, :, :], dtype=np.float32)
    z = z_origin + np.arange(num_slices, dtype=np.float64) * dz
    thickness = _resolve_thickness(slice_thickness_mm, num_slices)
    valid = np.ones((num_slices, height, width), dtype=np.bool_)

    return SliceStack(
        values=values,
        z=z,
        thickness=thickness,
        spacing=(dy, dx),
        valid=valid,
        part_id=part_id,
    )


def _load_metadata_dict(metadata: str | Path | dict[str, Any] | None) -> dict[str, Any]:
    if metadata is None:
        return {}
    if isinstance(metadata, dict):
        return dict(metadata)
    meta_path = Path(metadata)
    if not meta_path.is_file():
        raise FileNotFoundError(f"Metadata file not found: {meta_path}")
    with meta_path.open("r", encoding="utf-8") as handle:
        loaded = json.load(handle)
    if not isinstance(loaded, dict):
        raise TypeError(f"Expected JSON object in {meta_path}, got {type(loaded).__name__}.")
    return loaded


def _extract_npz_scalar(arr: np.ndarray) -> Any:
    if arr.ndim == 0:
        return arr.item()
    return arr


def load_path_a_file(
    path: str | Path,
    metadata: str | Path | dict[str, Any] | None = None,
    spacing_mm: tuple[float, float, float] | None = None,
    slice_thickness_mm: float | np.ndarray | None = None,
    axis: int | None = None,
    z_origin_mm: float | None = None,
    part_id: str | None = None,
    volume_key: str = "volume",
) -> SliceStack:
    """Load a Path A 3D volume from `.npz` or `.npy` plus optional JSON/dict metadata (R-IN-1).

    Explicit keyword arguments override metadata loaded from the `.npz` archive or JSON sidecar.
    For `.npy` files, if `metadata` is None and a sibling `<stem>.json` file exists, it is loaded
    automatically.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Volume file not found: {file_path}")

    suffix = file_path.suffix.lower()
    meta: dict[str, Any] = {}

    if suffix == ".npz":
        with np.load(file_path, allow_pickle=False) as archive:
            keys = list(archive.files)
            if volume_key in archive:
                vol = archive[volume_key]
            elif "values" in archive:
                vol = archive["values"]
            else:
                three_d_keys = [k for k in keys if archive[k].ndim == 3]
                if len(three_d_keys) == 1:
                    vol = archive[three_d_keys[0]]
                else:
                    raise KeyError(
                        f"Could not find volume key {volume_key!r} in {file_path}; available keys: {keys}."
                    )

            if "metadata" in archive:
                raw_meta = _extract_npz_scalar(archive["metadata"])
                if isinstance(raw_meta, bytes):
                    raw_meta = raw_meta.decode("utf-8")
                if isinstance(raw_meta, str):
                    parsed = json.loads(raw_meta)
                    if isinstance(parsed, dict):
                        meta.update(parsed)

            for key in (
                "spacing_mm",
                "spacing",
                "slice_thickness_mm",
                "thickness",
                "axis",
                "z_origin_mm",
                "part_id",
            ):
                if key in archive:
                    meta[key] = _extract_npz_scalar(archive[key])
    elif suffix == ".npy":
        vol = np.load(file_path, allow_pickle=False)
        if metadata is None:
            sidecar = file_path.with_suffix(".json")
            if sidecar.is_file():
                meta.update(_load_metadata_dict(sidecar))
    else:
        raise ValueError(f"Unsupported Path A file format {suffix!r}; expected '.npz' or '.npy'.")

    meta.update(_load_metadata_dict(metadata))

    resolved_spacing = spacing_mm
    if resolved_spacing is None:
        raw_sp = meta.get("spacing_mm", meta.get("spacing"))
        if raw_sp is None:
            raise ValueError(f"spacing_mm must be provided via argument or metadata for {file_path}.")
        sp_seq = tuple(float(x) for x in raw_sp)
        if len(sp_seq) != 3:
            raise ValueError(f"spacing_mm must have length 3, got {sp_seq}.")
        resolved_spacing = (sp_seq[0], sp_seq[1], sp_seq[2])

    resolved_thickness = slice_thickness_mm
    if resolved_thickness is None:
        raw_th = meta.get("slice_thickness_mm", meta.get("thickness"))
        if raw_th is None:
            raise ValueError(f"slice_thickness_mm must be provided via argument or metadata for {file_path}.")
        resolved_thickness = np.asarray(raw_th, dtype=np.float64) if np.ndim(raw_th) > 0 else float(raw_th)

    resolved_axis = int(axis if axis is not None else meta.get("axis", 0))
    resolved_z_origin = float(z_origin_mm if z_origin_mm is not None else meta.get("z_origin_mm", 0.0))

    raw_part_id = part_id if part_id is not None else meta.get("part_id", file_path.stem)
    if isinstance(raw_part_id, bytes):
        raw_part_id = raw_part_id.decode("utf-8")
    resolved_part_id = str(raw_part_id)

    return load_volume_path_a(
        volume=vol,
        spacing_mm=resolved_spacing,
        slice_thickness_mm=resolved_thickness,
        axis=resolved_axis,
        z_origin_mm=resolved_z_origin,
        part_id=resolved_part_id,
    )


__all__ = [
    "load_path_a_file",
    "load_volume_path_a",
]
