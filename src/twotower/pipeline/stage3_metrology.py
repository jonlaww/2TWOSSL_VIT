from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch
import trimesh
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.feature import canny
from skimage.measure import find_contours, marching_cubes, mesh_surface_area

from twotower.backend.precision import autocast_context
from twotower.config import Stage3Config
from twotower.data.schema import (
    ROI,
    STATUS_ACCEPT,
    STATUS_COLLECT_DIFFERENT_DATA,
    STATUS_REPEAT_CAPTURE,
    MeasurementRecord,
    ScalarEstimate,
    SliceStack,
    VolumeEstimate,
)
from twotower.model.refiner import Stride1CNNRefiner, build_refiner_crop

_STRUCT_26 = np.ones((3, 3, 3), dtype=np.int32)
_STRUCT_2D_DILATE = np.ones((1, 3, 3), dtype=bool)
_IDENTITY_AXES: list[list[float]] = [
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
]


def extract_subpixel_contours(prob_2d: np.ndarray, level: float = 0.5) -> list[np.ndarray]:
    """Extract sub-pixel iso-contours `(y, x)` from a 2D probability crop (R-S3-3).

    Args:
        prob_2d: 2D array `[H, W]` of probabilities.
        level:   Iso-contour level (default `0.5`).

    Returns:
        List of `[P, 2]` float64 arrays containing `(y, x)` pixel coordinates.
    """
    arr = np.asarray(prob_2d, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"prob_2d must be 2D [H, W], got shape {arr.shape}.")
    if not math.isfinite(level):
        raise ValueError(f"level must be finite, got {level}.")
    if arr.shape[0] < 2 or arr.shape[1] < 2:
        return []
    contours = find_contours(arr, level=level)
    return [np.asarray(c, dtype=np.float64) for c in contours]


def _extract_subpixel_canny_edges(raw_crop: np.ndarray, canny_sigma: float) -> np.ndarray:
    """Extract Canny edges from `raw_crop` and refine locations to sub-pixel precision (R-S3-4).

    Uses 1D parabolic peak fitting of the Gaussian gradient magnitude along the local
    gradient normal direction, clamped to `[-0.5, 0.5]` pixels for stability.
    """
    arr = np.asarray(raw_crop, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"raw_crop must be 2D [H, W], got shape {arr.shape}.")
    if not math.isfinite(canny_sigma) or canny_sigma <= 0.0:
        raise ValueError(f"canny_sigma must be finite and > 0, got {canny_sigma}.")

    h, w = arr.shape
    if h < 2 or w < 2 or not np.all(np.isfinite(arr)):
        return np.empty((0, 2), dtype=np.float64)

    edges = canny(arr, sigma=canny_sigma)
    ey, ex = np.nonzero(edges)
    if ey.size == 0:
        return np.empty((0, 2), dtype=np.float64)

    pts = np.column_stack((ey.astype(np.float64), ex.astype(np.float64)))

    gy = ndimage.gaussian_filter(arr, sigma=canny_sigma, order=(1, 0), mode="reflect")
    gx = ndimage.gaussian_filter(arr, sigma=canny_sigma, order=(0, 1), mode="reflect")
    mag = np.hypot(gx, gy)

    interior = (ey >= 1) & (ey < h - 1) & (ex >= 1) & (ex < w - 1)
    m0 = mag[ey, ex]
    valid = interior & (m0 > 1e-12)
    if np.any(valid):
        vy = ey[valid].astype(np.float64)
        vx = ex[valid].astype(np.float64)
        m_cur = m0[valid]
        ny = gy[ey[valid], ex[valid]] / m_cur
        nx = gx[ey[valid], ex[valid]] / m_cur

        m_minus = ndimage.map_coordinates(mag, [vy - ny, vx - nx], order=1, mode="nearest")
        m_plus = ndimage.map_coordinates(mag, [vy + ny, vx + nx], order=1, mode="nearest")
        denom = m_minus - 2.0 * m_cur + m_plus
        concave = denom < -1e-12

        offset = np.zeros_like(denom)
        offset[concave] = np.clip(
            0.5 * (m_minus[concave] - m_plus[concave]) / denom[concave],
            -0.5,
            0.5,
        )
        pts[valid, 0] += offset * ny
        pts[valid, 1] += offset * nx

    return pts


def _reciprocal_match_points(
    contour_px: np.ndarray,
    edge_pts: np.ndarray,
    match_radius_px: float,
) -> tuple[np.ndarray, int, int, np.ndarray]:
    """Perform mutual nearest-neighbor matching between contour and Canny edge points.

    Returns:
        `(snapped_contour_px, n_matched, n_unique_contour, matched_deltas_yx)` where
        `matched_deltas_yx` has shape `[n_matched, 2]` in pixel units `(dy_px, dx_px)`.
    """
    contour = np.asarray(contour_px, dtype=np.float64)
    if contour.ndim != 2 or contour.shape[1] != 2:
        raise ValueError(f"contour_px must have shape [P, 2], got {contour.shape}.")
    if not math.isfinite(match_radius_px) or match_radius_px <= 0.0:
        raise ValueError(f"match_radius_px must be finite and > 0, got {match_radius_px}.")

    n_pts = contour.shape[0]
    if n_pts == 0:
        return contour.copy(), 0, 0, np.empty((0, 2), dtype=np.float64)

    is_closed = n_pts >= 2 and bool(np.allclose(contour[0], contour[-1], atol=1e-9))
    work = contour[:-1] if is_closed else contour
    n_unique = work.shape[0]
    if n_unique == 0 or edge_pts.shape[0] == 0:
        return contour.copy(), 0, n_unique, np.empty((0, 2), dtype=np.float64)

    tree_e = cKDTree(edge_pts)
    tree_c = cKDTree(work)

    d_c2e, idx_c2e = tree_e.query(work)
    _d_e2c, idx_e2c = tree_c.query(edge_pts)

    contour_indices = np.arange(n_unique, dtype=np.intp)
    is_reciprocal = (idx_e2c[idx_c2e] == contour_indices) & (d_c2e <= match_radius_px)

    snapped_work = work.copy()
    matched_deltas = np.empty((0, 2), dtype=np.float64)
    n_matched = int(np.count_nonzero(is_reciprocal))
    if n_matched > 0:
        matched_edges = edge_pts[idx_c2e[is_reciprocal]]
        matched_deltas = work[is_reciprocal] - matched_edges
        snapped_work[is_reciprocal] = matched_edges

    if is_closed:
        snapped = np.vstack((snapped_work, snapped_work[0:1]))
    else:
        snapped = snapped_work

    return snapped, n_matched, n_unique, matched_deltas


def reciprocal_edge_matching(
    contour_px: np.ndarray,
    raw_crop: np.ndarray,
    canny_sigma: float = 1.0,
    match_radius_px: float = 2.0,
) -> tuple[np.ndarray, float, float]:
    """Snap refined contour points to raw Canny edges via mutual nearest-neighbor matching (R-S3-4).

    A pair `(c_i, e_j)` is accepted if and only if `e_j` is `c_i`'s nearest edge point,
    `c_i` is `e_j`'s nearest contour point, and `||c_i - e_j|| <= match_radius_px`.
    Matched contour points are snapped to `e_j`; unmatched points keep their refined positions.

    Args:
        contour_px:      `[P, 2]` contour pixel coordinates `(y, x)` in crop frame.
        raw_crop:        2D `[H, W]` native-resolution raw intensity crop.
        canny_sigma:     Gaussian sigma for Canny edge detection (`> 0`).
        match_radius_px: Maximum Euclidean match radius in pixels (`> 0`).

    Returns:
        `(snapped_contour_px, match_fraction, rms_residual_px)`.
    """
    edge_pts = _extract_subpixel_canny_edges(raw_crop, canny_sigma=canny_sigma)
    snapped, n_matched, n_unique, matched_deltas = _reciprocal_match_points(
        contour_px=contour_px,
        edge_pts=edge_pts,
        match_radius_px=match_radius_px,
    )
    if n_unique == 0:
        return snapped, 0.0, 0.0
    match_fraction = float(n_matched / n_unique)
    if n_matched == 0:
        return snapped, 0.0, 0.0
    sq_dists = np.sum(matched_deltas * matched_deltas, axis=1)
    rms_residual_px = float(np.sqrt(np.mean(sq_dists)))
    return snapped, match_fraction, rms_residual_px


def signed_shoelace_area(contour_mm: np.ndarray) -> float:
    """Compute signed polygon area in mm^2; the sign follows the contour orientation (R-S3-5)."""
    pts = np.asarray(contour_mm, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"contour_mm must have shape [P, 2], got {pts.shape}.")
    if pts.shape[0] < 3:
        return 0.0
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def shoelace_area(contour_mm: np.ndarray) -> float:
    """Compute polygon area in mm^2 using the shoelace formula (R-S3-5)."""
    return abs(signed_shoelace_area(contour_mm))


def contour_perimeter(contour_mm: np.ndarray) -> float:
    """Compute closed contour perimeter in mm (R-S3-6)."""
    pts = np.asarray(contour_mm, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"contour_mm must have shape [P, 2], got {pts.shape}.")
    n_pts = pts.shape[0]
    if n_pts < 2:
        return 0.0
    if n_pts == 2:
        diff = pts[1] - pts[0]
        return float(math.hypot(float(diff[0]), float(diff[1])))
    diffs = np.roll(pts, -1, axis=0) - pts
    return float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))


def compute_volume_and_uncertainty(
    areas_mm2: Sequence[float],
    perimeters_mm: Sequence[float],
    dz_mm: float,
    sigma_xy_mm: float,
) -> VolumeEstimate:
    """Compute Cavalieri volume and statistical/systematic uncertainty bounds (R-S3-5, R-S3-6).

    Formulas:
        V           = sum(A_i * dz)
        sigma_stat  = sqrt(sum((P_i * sigma_xy * dz)^2) + (A_first^2 + A_last^2) * (dz / 2)^2)
        sigma_sys   = sum(P_i * sigma_xy * dz) + (A_first + A_last) * (dz / 2)
    """
    if len(areas_mm2) != len(perimeters_mm):
        raise ValueError(
            f"areas_mm2 and perimeters_mm must have equal length, got "
            f"{len(areas_mm2)} vs {len(perimeters_mm)}."
        )
    if not math.isfinite(dz_mm) or dz_mm <= 0.0:
        raise ValueError(f"dz_mm must be finite and > 0, got {dz_mm}.")
    if not math.isfinite(sigma_xy_mm) or sigma_xy_mm < 0.0:
        raise ValueError(f"sigma_xy_mm must be finite and >= 0, got {sigma_xy_mm}.")

    if len(areas_mm2) == 0:
        return VolumeEstimate(value=0.0, sigma_stat=0.0, sigma_sys=0.0)

    areas = np.asarray(areas_mm2, dtype=np.float64)
    perims = np.asarray(perimeters_mm, dtype=np.float64)
    if not np.all(np.isfinite(areas)) or np.any(areas < 0.0):
        raise ValueError("areas_mm2 must contain finite non-negative values.")
    if not np.all(np.isfinite(perims)) or np.any(perims < 0.0):
        raise ValueError("perimeters_mm must contain finite non-negative values.")

    volume = float(np.sum(areas) * dz_mm)
    in_plane_terms = perims * sigma_xy_mm * dz_mm
    half_dz = 0.5 * dz_mm
    a_first = float(areas[0])
    a_last = float(areas[-1])

    sigma_stat = math.sqrt(
        float(np.sum(in_plane_terms * in_plane_terms))
        + (a_first * a_first + a_last * a_last) * (half_dz * half_dz)
    )
    sigma_sys = float(np.sum(in_plane_terms)) + (a_first + a_last) * half_dz

    return VolumeEstimate(
        value=volume,
        sigma_stat=float(sigma_stat),
        sigma_sys=float(sigma_sys),
    )


def compute_principal_axes(
    mask_3d: np.ndarray,
    spacing_mm: tuple[float, float],
    z_mm: np.ndarray,
) -> list[list[float]]:
    """Compute 3x3 principal orientation axes from PCA of foreground voxel centers in mm (R-S3-5).

    Each row of the returned 3x3 list is a unit eigenvector in `(x, y, z)` coordinates,
    ordered from largest to smallest variance and forming a right-handed orthonormal frame.
    Falls back to the 3x3 identity matrix when fewer than 3 foreground voxels exist.
    """
    mask = np.asarray(mask_3d)
    if mask.ndim != 3:
        raise ValueError(f"mask_3d must be 3D [S, H, W], got shape {mask.shape}.")
    dy, dx = float(spacing_mm[0]), float(spacing_mm[1])
    if not (math.isfinite(dy) and math.isfinite(dx)) or dy <= 0.0 or dx <= 0.0:
        raise ValueError(f"spacing_mm (dy, dx) must be finite and > 0, got {spacing_mm}.")

    z_arr = np.asarray(z_mm, dtype=np.float64)
    if z_arr.ndim != 1 or z_arr.shape[0] != mask.shape[0]:
        raise ValueError(f"z_mm must have shape [{mask.shape[0]}], got {z_arr.shape}.")

    iz, iy, ix = np.nonzero(mask > 0)
    if iz.size < 3:
        return [row.copy() for row in _IDENTITY_AXES]

    pts = np.column_stack(
        (
            ix.astype(np.float64) * dx,
            iy.astype(np.float64) * dy,
            z_arr[iz],
        )
    )
    centered = pts - np.mean(pts, axis=0, keepdims=True)
    cov = (centered.T @ centered) / float(pts.shape[0])
    if not np.all(np.isfinite(cov)) or np.allclose(cov, 0.0, atol=1e-15):
        return [row.copy() for row in _IDENTITY_AXES]

    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    basis = eigvecs[:, order]  # columns are unit eigenvectors
    if float(np.linalg.det(basis)) < 0.0:
        basis[:, 2] = -basis[:, 2]

    # Return rows as unit principal axis vectors [v_major, v_mid, v_minor]
    axes = basis.T
    return [[float(c) for c in row] for row in axes]


def compute_surface_area_mm2(
    mask_3d: np.ndarray,
    spacing_mm: tuple[float, float],
    dz_mm: float,
    *,
    sigma_xy_mm: float = 0.0,
) -> ScalarEstimate:
    """Compute 3D surface area via marching cubes on a zero-padded mask (R-S3-5).

    Pads the 3D mask by 1 zero-voxel border on all 6 faces so closed shells touching the
    ROI crop boundary integrate cleanly.
    """
    vol = np.asarray(mask_3d, dtype=np.float32)
    if vol.ndim != 3:
        raise ValueError(f"mask_3d must be 3D [S, H, W], got shape {vol.shape}.")
    dy, dx = float(spacing_mm[0]), float(spacing_mm[1])
    if not (math.isfinite(dy) and math.isfinite(dx)) or dy <= 0.0 or dx <= 0.0:
        raise ValueError(f"spacing_mm (dy, dx) must be finite and > 0, got {spacing_mm}.")
    if not math.isfinite(dz_mm) or dz_mm <= 0.0:
        raise ValueError(f"dz_mm must be finite and > 0, got {dz_mm}.")
    if not math.isfinite(sigma_xy_mm) or sigma_xy_mm < 0.0:
        raise ValueError(f"sigma_xy_mm must be finite and >= 0, got {sigma_xy_mm}.")

    if not np.any(vol > 0.5):
        return ScalarEstimate(value=0.0, sigma=0.0)

    padded = np.pad(vol, pad_width=1, mode="constant", constant_values=0.0)
    verts, faces, _normals, _values = marching_cubes(
        padded,
        level=0.5,
        spacing=(dz_mm, dy, dx),
    )
    area = float(mesh_surface_area(verts, faces))
    if not math.isfinite(area) or area <= 0.0:
        return ScalarEstimate(value=0.0, sigma=0.0)

    sigma_z = 0.5 * dz_mm
    sigma_eff = math.sqrt((2.0 / 3.0) * (sigma_xy_mm * sigma_xy_mm) + (1.0 / 3.0) * (sigma_z * sigma_z))
    sigma_area = 2.0 * math.sqrt(math.pi * area) * sigma_eff
    return ScalarEstimate(value=area, sigma=float(sigma_area))


def _mesh_winding_numbers(triangles: np.ndarray, points: np.ndarray, chunk_size: int = 256) -> np.ndarray:
    """Compute exact generalized winding numbers via solid angles (rtree-free)."""
    n_pts = points.shape[0]
    winding = np.empty(n_pts, dtype=np.float64)
    inv_four_pi = 1.0 / (4.0 * math.pi)
    t0 = triangles[:, 0, :]
    t1 = triangles[:, 1, :]
    t2 = triangles[:, 2, :]

    for start in range(0, n_pts, chunk_size):
        end = min(start + chunk_size, n_pts)
        p = points[start:end]  # [C, 3]
        a = t0[None, :, :] - p[:, None, :]
        b = t1[None, :, :] - p[:, None, :]
        c = t2[None, :, :] - p[:, None, :]

        la = np.linalg.norm(a, axis=-1)
        lb = np.linalg.norm(b, axis=-1)
        lc = np.linalg.norm(c, axis=-1)

        num = np.einsum("ijk,ijk->ij", a, np.cross(b, c))
        den = (
            la * lb * lc
            + np.einsum("ijk,ijk->ij", a, b) * lc
            + np.einsum("ijk,ijk->ij", b, c) * la
            + np.einsum("ijk,ijk->ij", c, a) * lb
        )
        omega = 2.0 * np.arctan2(num, den)
        winding[start:end] = np.sum(omega, axis=-1) * inv_four_pi

    return winding


def compute_delta_to_nominal(
    contour_pts_mm: np.ndarray,
    nominal_mesh: trimesh.Trimesh | None,
    mode: str,
    *,
    sigma_xy_mm: float = 0.0,
) -> ScalarEstimate | None:
    """Compute signed distance from 3D contour points to the nominal CAD surface (R-S3-5).

    Positive values lie outside the nominal surface (over-material / bump); negative values
    lie inside the nominal surface (under-material / dent / interior pore). Always returns
    `None` in Self-Topology Mode (`mode == "self"`) or when `nominal_mesh is None`.
    """
    if mode not in ("nominal", "self"):
        raise ValueError(f"mode must be 'nominal' or 'self', got {mode!r}.")
    if mode != "nominal" or nominal_mesh is None:
        return None

    pts = np.asarray(contour_pts_mm, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"contour_pts_mm must have shape [N, 3], got {pts.shape}.")
    if pts.shape[0] == 0 or len(nominal_mesh.faces) == 0:
        return None

    # Chunked rtree-free exact point-to-triangle distance
    n_pts = pts.shape[0]
    chunk_size = 256
    closest_all = np.empty((n_pts, 3), dtype=np.float64)
    dist_all = np.empty(n_pts, dtype=np.float64)
    tri_all = np.empty(n_pts, dtype=np.int64)

    for start in range(0, n_pts, chunk_size):
        end = min(start + chunk_size, n_pts)
        closest, dist, tri_id = trimesh.proximity.closest_point_naive(nominal_mesh, pts[start:end])
        closest_all[start:end] = closest
        dist_all[start:end] = dist
        tri_all[start:end] = tri_id

    triangles = np.asarray(nominal_mesh.triangles, dtype=np.float64)
    if nominal_mesh.is_watertight:
        winding = _mesh_winding_numbers(triangles, pts, chunk_size=chunk_size)
        sign = np.where(winding >= 0.5, -1.0, 1.0)
    else:
        normals = np.asarray(nominal_mesh.face_normals, dtype=np.float64)[tri_all]
        dot = np.sum((pts - closest_all) * normals, axis=1)
        sign = np.where(dot < 0.0, -1.0, 1.0)

    signed_dists = sign * dist_all
    mean_delta = float(np.mean(signed_dists))
    spread = float(np.std(signed_dists))
    sigma = float(math.hypot(spread, max(0.0, float(sigma_xy_mm))))
    return ScalarEstimate(value=mean_delta, sigma=sigma)


def determine_status(
    roi: ROI,
    *,
    mode: str,
    match_fraction: float,
    min_match_fraction: float,
    icp_rms_mm: float | None = None,
    max_icp_rms_mm: float = 0.1,
    noise_sigma: float | None = None,
    max_noise_sigma: float | None = None,
    request_outer_surface_delta: bool = False,
    outside_fov: bool = False,
    truncated: bool = False,
) -> tuple[str, str]:
    """Determine standardized `(status, reason)` per §7.7 and T-11.

    Priority:
        1. `collect_different_data`: fundamental data/mode incompatibility (thinner than slice,
           outer-surface delta requested in Self-Topology Mode, target outside scanned FOV).
        2. `repeat_capture`: capture quality below threshold (ICP residual too high,
           noise sigma above limit, edge `match_fraction < min_match_fraction`,
           target cut off by the edge of the scan).
        3. `accept`: all checks pass.
    """
    if mode not in ("nominal", "self"):
        raise ValueError(f"mode must be 'nominal' or 'self', got {mode!r}.")

    collect_reasons: list[str] = []
    if roi.status == STATUS_COLLECT_DIFFERENT_DATA:
        collect_reasons.append(roi.reason or "target thinner than slice; thinner slices needed")
    if request_outer_surface_delta and mode == "self":
        collect_reasons.append(
            "outer-surface delta requested in Self-Topology Mode; Nominal-Prior Mode required"
        )
    if outside_fov:
        collect_reasons.append("target outside the scanned field of view")

    if collect_reasons:
        return STATUS_COLLECT_DIFFERENT_DATA, "; ".join(collect_reasons)

    repeat_reasons: list[str] = []
    if roi.status == STATUS_REPEAT_CAPTURE:
        repeat_reasons.append(roi.reason or "stage 2 flagged repeat_capture")
    if icp_rms_mm is not None and icp_rms_mm > max_icp_rms_mm:
        repeat_reasons.append(
            f"registration residual too high ({icp_rms_mm:.4f} mm > {max_icp_rms_mm:.4f} mm)"
        )
    if noise_sigma is not None and max_noise_sigma is not None and noise_sigma > max_noise_sigma:
        repeat_reasons.append(
            f"noise sigma above limit ({noise_sigma:.4f} > {max_noise_sigma:.4f})"
        )
    if match_fraction < min_match_fraction:
        repeat_reasons.append(
            f"edge match_fraction below limit ({match_fraction:.3f} < {min_match_fraction:.3f})"
        )

    if truncated:
        repeat_reasons.append("target cut off by the edge of the scan; rescan with the whole target in view")

    if repeat_reasons:
        return STATUS_REPEAT_CAPTURE, "; ".join(repeat_reasons)

    return STATUS_ACCEPT, ""


def _is_roi_outside_fov(roi: ROI, stack: SliceStack, dz_mm: float) -> bool:
    dy, dx = stack.spacing
    x_max = float(stack.width) * dx
    y_max = float(stack.height) * dy
    z_min = float(np.min(stack.z)) - 0.5 * dz_mm
    z_max = float(np.max(stack.z)) + 0.5 * dz_mm

    (bx0, by0, bz0), (bx1, by1, bz1) = roi.bbox_mm
    eps = 1e-6
    if bx0 < -eps or bx1 > x_max + eps:
        return True
    if by0 < -eps or by1 > y_max + eps:
        return True
    if bz0 < z_min - eps or bz1 > z_max + eps:
        return True
    return bool(roi.slice_range[0] >= stack.num_slices or roi.slice_range[1] <= 0)


def _is_target_truncated(
    target_mask: np.ndarray,
    valid: np.ndarray,
    origin: tuple[int, int, int],
) -> bool:
    """Return True if the target touches the end of the stack, its in-plane border, or an invalid pixel.

    `target_mask` is a crop of the `[S, H, W]` grid of `valid` starting at `origin`. Whatever lies
    beyond such a face was not scanned, so the measured extent and volume are only partial.
    """
    halo_valid = np.zeros(tuple(n + 2 for n in target_mask.shape), dtype=np.bool_)
    src, dst = [], []
    for start, size, limit in zip(origin, target_mask.shape, valid.shape, strict=True):
        lo, hi = max(0, start - 1), min(limit, start + size + 1)
        src.append(slice(lo, hi))
        dst.append(slice(lo - (start - 1), hi - (start - 1)))
    halo_valid[tuple(dst)] = valid[tuple(src)]
    reach = ndimage.binary_dilation(np.pad(target_mask, 1))  # face neighbours only
    return bool(np.any(reach & ~halo_valid))


def _isolate_central_component(refined_probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Isolate the primary 3D target component within a padded ROI crop.

    Returns `(target_mask_3d, filtered_probs)` where unrelated nearby components peeking
    into the ROI margin are suppressed while preserving exact boundary probabilities of
    the target component.
    """
    mask_3d = refined_probs > 0.5
    if not np.any(mask_3d):
        return mask_3d, refined_probs

    labeled, num_comp = ndimage.label(mask_3d, structure=_STRUCT_26)
    if num_comp <= 1:
        return mask_3d, refined_probs

    s_roi, hc, wc = mask_3d.shape
    center_label = int(labeled[s_roi // 2, hc // 2, wc // 2])
    if center_label > 0:
        chosen = center_label
    else:
        center_zyx = np.array([0.5 * (s_roi - 1), 0.5 * (hc - 1), 0.5 * (wc - 1)], dtype=np.float64)
        best_dist = float("inf")
        chosen = 1
        for comp_id in range(1, num_comp + 1):
            coords = np.argwhere(labeled == comp_id)
            if coords.shape[0] == 0:
                continue
            centroid = np.mean(coords, axis=0)
            dist = float(np.linalg.norm(centroid - center_zyx))
            if dist < best_dist:
                best_dist = dist
                chosen = comp_id

    target_mask = labeled == chosen
    keep_zone = ndimage.binary_dilation(target_mask, structure=_STRUCT_2D_DILATE)
    filtered_probs = np.where(keep_zone, refined_probs, np.float32(0.0)).astype(np.float32, copy=False)
    return target_mask, filtered_probs


def _run_refiner_on_slices(
    refiner: Stride1CNNRefiner,
    stack: SliceStack,
    prob_vol: np.ndarray,
    ret_vol: np.ndarray,
    slice_indices: range,
    bbox_px: tuple[int, int, int, int],
    device: torch.device | str,
    dtype: torch.dtype,
) -> np.ndarray:
    """Run Stride1CNNRefiner on static-bucket-padded 4-ch ROI crops (R-S3-1, R-S3-2, D-3)."""
    crops: list[np.ndarray] = []
    orig_hw: tuple[int, int] = (bbox_px[2] - bbox_px[0], bbox_px[3] - bbox_px[1])
    for s in slice_indices:
        padded_crop, orig_hw = build_refiner_crop(
            raw_slice=stack.values[s, 0],
            prob_slice=prob_vol[s],
            retrieval_slice=ret_vol[s],
            bbox_px=bbox_px,
        )
        crops.append(padded_crop)

    batch_np = np.stack(crops, axis=0)  # [S_roi, 4, B, B]
    torch_device = torch.device(device)
    first_param = next(refiner.parameters(), None)
    input_dtype = first_param.dtype if first_param is not None else dtype

    batch_t = torch.from_numpy(batch_np).to(device=torch_device, dtype=input_dtype)
    hc, wc = orig_hw

    was_training = refiner.training
    refiner.eval()
    try:
        with torch.no_grad(), autocast_context(torch_device.type, dtype):
            logits = refiner(batch_t)
        # R-BE-6: compute probability activation in fp32
        probs_t = torch.sigmoid(logits.float())
    finally:
        if was_training:
            refiner.train()

    probs_crop = probs_t[:, 0, :hc, :wc].detach().cpu().numpy()
    return np.ascontiguousarray(probs_crop, dtype=np.float32)


def refine_and_measure_roi(
    roi: ROI,
    stack: SliceStack,
    probs: np.ndarray,
    retrieval: np.ndarray,
    *,
    refiner: Stride1CNNRefiner | None,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    cfg: Stage3Config,
    mode: str,
    provenance: dict[str, str],
    nominal_mesh: trimesh.Trimesh | None = None,
    icp_rms_mm: float | None = None,
    max_icp_rms_mm: float = 0.1,
    noise_sigma: float | None = None,
    max_noise_sigma: float | None = None,
    request_outer_surface_delta: bool = False,
    target_id: str = "part000_roi000",
    use_refiner_model: bool = True,
    outside_fov: bool | None = None,
) -> MeasurementRecord:
    """Execute full Stage 3 refinement, contour matching, metrology, and status logic (R-S3-1..6, §7.7).

    Args:
        roi:                         Candidate 3D `ROI` from Stage 2.
        stack:                       Calibrated `SliceStack` containing raw physical slices.
        probs:                       Dense class probabilities `[S, K, H2, W2]`.
        retrieval:                   Dense retrieval similarity `[S, 1, H2, W2]` or `[S, H2, W2]`.
        refiner:                     Optional `Stride1CNNRefiner` module.
        device:                      Accelerator or CPU `torch.device` for refiner execution.
        dtype:                       Compute `torch.dtype` for refiner execution.
        cfg:                         `Stage3Config` (`match_radius_px`, `min_match_fraction`, `canny_sigma`).
        mode:                        Prior conditioning mode (`"nominal"` or `"self"`).
        provenance:                  Runtime/model provenance dictionary written to output record.
        nominal_mesh:                Optional registered nominal CAD mesh in mm (Nominal-Prior Mode).
        icp_rms_mm:                  Optional ICP registration RMS residual in mm.
        max_icp_rms_mm:              Maximum allowable ICP residual before flagging `repeat_capture`.
        noise_sigma:                 Optional estimated scan noise standard deviation.
        max_noise_sigma:             Optional noise limit before flagging `repeat_capture`.
        request_outer_surface_delta: Whether caller requested outer-surface delta (rejected in Self mode).
        target_id:                   Unique identifier for this target measurement record.
        use_refiner_model:           If False (or `refiner is None`), bypass CNN and refine from `probs`.
        outside_fov:                 Optional explicit FOV flag; auto-checked from `roi.bbox_mm` if None.

    Returns:
        Validated `MeasurementRecord` conforming to §7.7.
    """
    if mode not in ("nominal", "self"):
        raise ValueError(f"mode must be 'nominal' or 'self', got {mode!r}.")

    probs_arr = np.asarray(probs, dtype=np.float32)
    ret_arr = np.asarray(retrieval, dtype=np.float32)
    num_slices, height, width = stack.shape
    if probs_arr.ndim != 4 or (probs_arr.shape[0], probs_arr.shape[2], probs_arr.shape[3]) != (
        num_slices,
        height,
        width,
    ):
        raise ValueError(
            f"probs must have shape [{num_slices}, K, {height}, {width}], got {probs_arr.shape}."
        )
    ret_vol = ret_arr[:, 0, :, :] if (ret_arr.ndim == 4 and ret_arr.shape[1] == 1) else ret_arr
    if ret_vol.ndim != 3 or ret_vol.shape != (num_slices, height, width):
        raise ValueError(
            f"retrieval must have shape [{num_slices}, 1, {height}, {width}] or "
            f"[{num_slices}, {height}, {width}], got {ret_arr.shape}."
        )

    dy, dx = stack.spacing
    dz_mm = (
        float(np.median(np.abs(np.diff(stack.z))))
        if num_slices > 1
        else float(np.median(stack.thickness))
    )
    sigma_z_mm = 0.5 * dz_mm
    class_label = roi.class_name if roi.class_name else f"class_{roi.class_id}"

    fov_out = _is_roi_outside_fov(roi, stack, dz_mm) if outside_fov is None else bool(outside_fov)

    # Resolve crop pixel bounds and slice range
    if roi.bbox_px is not None:
        y0, x0, y1, x1 = (int(v) for v in roi.bbox_px)
        y0 = max(0, min(y0, height))
        y1 = max(0, min(y1, height))
        x0 = max(0, min(x0, width))
        x1 = max(0, min(x1, width))
    else:
        (bx0, by0, _bz0), (bx1, by1, _bz1) = roi.bbox_mm
        x0 = max(0, min(width, math.floor(bx0 / dx)))
        x1 = max(0, min(width, math.ceil(bx1 / dx)))
        y0 = max(0, min(height, math.floor(by0 / dy)))
        y1 = max(0, min(height, math.ceil(by1 / dy)))

    s_start = max(0, min(num_slices, int(roi.slice_range[0])))
    s_end = max(0, min(num_slices, int(roi.slice_range[1])))

    if y1 <= y0 or x1 <= x0 or s_end <= s_start:
        fov_out = True
        status, reason = determine_status(
            roi,
            mode=mode,
            match_fraction=0.0,
            min_match_fraction=cfg.min_match_fraction,
            icp_rms_mm=icp_rms_mm,
            max_icp_rms_mm=max_icp_rms_mm,
            noise_sigma=noise_sigma,
            max_noise_sigma=max_noise_sigma,
            request_outer_surface_delta=request_outer_surface_delta,
            outside_fov=fov_out,
        )
        return MeasurementRecord(
            target_id=target_id,
            class_name=class_label,
            score=float(roi.score),
            mode=mode,
            roi_bbox_mm=roi.bbox_mm,
            volume_mm3=VolumeEstimate(value=0.0, sigma_stat=0.0, sigma_sys=0.0),
            surface_area_mm2=ScalarEstimate(value=0.0, sigma=0.0),
            principal_axes=tuple(tuple(row) for row in _IDENTITY_AXES),  # type: ignore[arg-type]
            delta_to_nominal_mm=None,
            sigma_xy_mm=0.0,
            sigma_z_mm=sigma_z_mm,
            match_fraction=0.0,
            status=status,
            reason=reason,
            provenance=dict(provenance),
        )

    num_classes = int(probs_arr.shape[1])
    if 0 <= roi.class_id < num_classes:
        prob_vol = probs_arr[:, roi.class_id, :, :]
    else:
        prob_vol = np.clip(1.0 - ret_vol, 0.0, 1.0).astype(np.float32, copy=False)

    slice_indices = range(s_start, s_end)
    if refiner is not None and use_refiner_model:
        refined_probs = _run_refiner_on_slices(
            refiner=refiner,
            stack=stack,
            prob_vol=prob_vol,
            ret_vol=ret_vol,
            slice_indices=slice_indices,
            bbox_px=(y0, x0, y1, x1),
            device=device,
            dtype=dtype,
        )
    else:
        refined_probs = np.ascontiguousarray(
            prob_vol[s_start:s_end, y0:y1, x0:x1],
            dtype=np.float32,
        )

    valid_crop = stack.valid[s_start:s_end, y0:y1, x0:x1]
    refined_probs = np.where(valid_crop, refined_probs, np.float32(0.0)).astype(np.float32, copy=False)
    target_mask_3d, contour_prob_3d = _isolate_central_component(refined_probs)

    areas_mm2: list[float] = []
    perimeters_mm: list[float] = []
    all_contour_pts_mm: list[np.ndarray] = []
    sq_residuals_mm2: list[np.ndarray] = []
    total_matched = 0
    total_contour_pts = 0

    for local_s, global_s in enumerate(slice_indices):
        prob_2d = contour_prob_3d[local_s]
        contours = extract_subpixel_contours(prob_2d, level=0.5)
        if not contours:
            continue

        raw_crop = stack.values[global_s, 0, y0:y1, x0:x1]
        edge_pts = _extract_subpixel_canny_edges(raw_crop, canny_sigma=cfg.canny_sigma)

        slice_area = 0.0
        slice_perim = 0.0
        z_val = float(stack.z[global_s])

        for contour_px in contours:
            snapped_px, n_matched, n_unique, matched_deltas = _reciprocal_match_points(
                contour_px=contour_px,
                edge_pts=edge_pts,
                match_radius_px=cfg.match_radius_px,
            )
            total_matched += n_matched
            total_contour_pts += n_unique
            if n_matched > 0:
                res_sq_mm = (matched_deltas[:, 0] * dy) ** 2 + (matched_deltas[:, 1] * dx) ** 2
                sq_residuals_mm2.append(res_sq_mm)

            y_mm = (snapped_px[:, 0] + float(y0)) * dy
            x_mm = (snapped_px[:, 1] + float(x0)) * dx
            contour_xy_mm = np.column_stack((x_mm, y_mm))

            # find_contours orients holes opposite to outer boundaries, so signed areas subtract them.
            slice_area += signed_shoelace_area(contour_xy_mm)
            slice_perim += contour_perimeter(contour_xy_mm)

            pts_for_delta = (
                contour_xy_mm[:-1]
                if (contour_xy_mm.shape[0] >= 2 and np.allclose(contour_xy_mm[0], contour_xy_mm[-1]))
                else contour_xy_mm
            )
            if pts_for_delta.shape[0] > 0:
                z_col = np.full((pts_for_delta.shape[0], 1), z_val, dtype=np.float64)
                all_contour_pts_mm.append(np.hstack((pts_for_delta, z_col)))

        slice_area = abs(slice_area)
        if slice_area > 0.0 or slice_perim > 0.0:
            areas_mm2.append(slice_area)
            perimeters_mm.append(slice_perim)

    match_fraction = float(total_matched / total_contour_pts) if total_contour_pts > 0 else 0.0
    if sq_residuals_mm2:
        all_sq = np.concatenate(sq_residuals_mm2)
        sigma_xy_mm = float(np.sqrt(np.mean(all_sq)))
    elif total_contour_pts > 0:
        sigma_xy_mm = 0.5 * max(dy, dx)
    else:
        sigma_xy_mm = 0.0

    volume_est = compute_volume_and_uncertainty(
        areas_mm2=areas_mm2,
        perimeters_mm=perimeters_mm,
        dz_mm=dz_mm,
        sigma_xy_mm=sigma_xy_mm,
    )
    surface_est = compute_surface_area_mm2(
        mask_3d=target_mask_3d,
        spacing_mm=(dy, dx),
        dz_mm=dz_mm,
        sigma_xy_mm=sigma_xy_mm,
    )
    principal_axes_list = compute_principal_axes(
        mask_3d=target_mask_3d,
        spacing_mm=(dy, dx),
        z_mm=stack.z[s_start:s_end],
    )
    principal_axes_tuple = tuple(tuple(float(c) for c in row) for row in principal_axes_list)

    if all_contour_pts_mm and mode == "nominal" and nominal_mesh is not None:
        contour_3d = np.vstack(all_contour_pts_mm)
        delta_est = compute_delta_to_nominal(
            contour_pts_mm=contour_3d,
            nominal_mesh=nominal_mesh,
            mode=mode,
            sigma_xy_mm=sigma_xy_mm,
        )
    else:
        delta_est = None

    status, reason = determine_status(
        roi,
        mode=mode,
        match_fraction=match_fraction,
        min_match_fraction=cfg.min_match_fraction,
        icp_rms_mm=icp_rms_mm,
        max_icp_rms_mm=max_icp_rms_mm,
        noise_sigma=noise_sigma,
        max_noise_sigma=max_noise_sigma,
        request_outer_surface_delta=request_outer_surface_delta,
        outside_fov=fov_out,
        truncated=_is_target_truncated(target_mask_3d, stack.valid, (s_start, y0, x0)),
    )

    return MeasurementRecord(
        target_id=target_id,
        class_name=class_label,
        score=float(roi.score),
        mode=mode,
        roi_bbox_mm=roi.bbox_mm,
        volume_mm3=volume_est,
        surface_area_mm2=surface_est,
        principal_axes=principal_axes_tuple,  # type: ignore[arg-type]
        delta_to_nominal_mm=delta_est,
        sigma_xy_mm=sigma_xy_mm,
        sigma_z_mm=sigma_z_mm,
        match_fraction=match_fraction,
        status=status,
        reason=reason,
        provenance=dict(provenance),
    )


__all__ = [
    "compute_delta_to_nominal",
    "compute_principal_axes",
    "compute_surface_area_mm2",
    "compute_volume_and_uncertainty",
    "contour_perimeter",
    "determine_status",
    "extract_subpixel_contours",
    "reciprocal_edge_matching",
    "refine_and_measure_roi",
    "shoelace_area",
    "signed_shoelace_area",
]
