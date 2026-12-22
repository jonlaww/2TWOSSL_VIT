from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import trimesh
from scipy.ndimage import (
    binary_fill_holes,
    gaussian_filter1d,
    label,
    map_coordinates,
    rotate,
    zoom,
)

from twotower.config import TwoTowerConfig
from twotower.data.intensity import apply_window_map
from twotower.data.registration import compute_iso50_threshold
from twotower.data.schema import (
    VIEW_TYPE_FLAT,
    VIEW_TYPE_PROJECTION,
    VIEW_TYPE_SHELL,
    SliceStack,
    ViewSet,
)

_FWHM_TO_SIGMA: float = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))


def _voxelize_scanline_watertight(
    triangles: np.ndarray,
    z_coords: np.ndarray,
    y_coords: np.ndarray,
    x_coords: np.ndarray,
) -> np.ndarray:
    """Exact ray-triangle parity voxelization along X on an arbitrary `(z, y, x)` grid."""
    num_z = z_coords.shape[0]
    num_y = y_coords.shape[0]
    num_x = x_coords.shape[0]

    z_order = np.argsort(z_coords)
    z_sorted = z_coords[z_order]

    dz = float(np.median(np.diff(z_sorted))) if num_z > 1 else 1.0
    dy = float(y_coords[1] - y_coords[0]) if num_y > 1 else 1.0
    dz = max(abs(dz), 1e-6)
    dy = max(abs(dy), 1e-6)

    # Small deterministic irrational-like sub-micron jitter avoids grazing triangle edges/vertices.
    y_q = y_coords + 1.3712345e-6 * dy
    z_q = z_sorted + 2.1178913e-6 * dz

    parity = np.zeros((num_z, num_y, num_x + 1), dtype=np.uint8)

    v0 = triangles[:, 0]
    v1 = triangles[:, 1]
    v2 = triangles[:, 2]

    ymin = np.minimum(np.minimum(v0[:, 1], v1[:, 1]), v2[:, 1])
    ymax = np.maximum(np.maximum(v0[:, 1], v1[:, 1]), v2[:, 1])
    zmin = np.minimum(np.minimum(v0[:, 2], v1[:, 2]), v2[:, 2])
    zmax = np.maximum(np.maximum(v0[:, 2], v1[:, 2]), v2[:, 2])

    iy0 = np.searchsorted(y_q, ymin, side="left")
    iy1 = np.searchsorted(y_q, ymax, side="right")
    iz0 = np.searchsorted(z_q, zmin, side="left")
    iz1 = np.searchsorted(z_q, zmax, side="right")

    valid_faces = np.nonzero((iy1 > iy0) & (iz1 > iz0))[0]
    for face_idx in valid_faces:
        a = v0[face_idx]
        b = v1[face_idx]
        c = v2[face_idx]

        ey1 = b[1] - a[1]
        ez1 = b[2] - a[2]
        ey2 = c[1] - a[1]
        ez2 = c[2] - a[2]
        denom = ey1 * ez2 - ez1 * ey2
        if abs(denom) < 1e-14:
            continue

        inv_denom = 1.0 / denom
        y_sub = y_q[iy0[face_idx] : iy1[face_idx]]
        z_sub = z_q[iz0[face_idx] : iz1[face_idx]]

        dy_g = y_sub[None, :] - a[1]
        dz_g = z_sub[:, None] - a[2]
        u = (dy_g * ez2 - dz_g * ey2) * inv_denom
        v = (ey1 * dz_g - ez1 * dy_g) * inv_denom
        inside = (u >= 0.0) & (v >= 0.0) & ((u + v) <= 1.0)
        if not np.any(inside):
            continue

        iz_hit, iy_hit = np.nonzero(inside)
        u_h = u[iz_hit, iy_hit]
        v_h = v[iz_hit, iy_hit]
        x_hit = a[0] + u_h * (b[0] - a[0]) + v_h * (c[0] - a[0])
        ix = np.searchsorted(x_coords, x_hit, side="right")
        np.bitwise_xor.at(parity, (iz0[face_idx] + iz_hit, iy0[face_idx] + iy_hit, ix), 1)

    occ_sorted = np.bitwise_xor.accumulate(parity[:, :, :num_x], axis=2)
    occ = np.empty_like(occ_sorted)
    occ[z_order] = occ_sorted
    return occ.astype(np.float32)


def _voxelize_trimesh_fallback(
    mesh: trimesh.Trimesh,
    z_coords: np.ndarray,
    y_coords: np.ndarray,
    x_coords: np.ndarray,
) -> np.ndarray:
    """Fallback voxelization using `trimesh.voxelized().fill()` for open/non-watertight meshes."""
    dz = float(np.median(np.abs(np.diff(z_coords)))) if z_coords.shape[0] > 1 else 1.0
    dy = float(y_coords[1] - y_coords[0]) if y_coords.shape[0] > 1 else 1.0
    dx = float(x_coords[1] - x_coords[0]) if x_coords.shape[0] > 1 else 1.0
    pitch = max(min(dx, dy, dz), 1e-4)

    voxel_grid = mesh.voxelized(pitch=pitch).fill()
    inv_t = np.linalg.inv(voxel_grid.transform)

    zz, yy, xx = np.meshgrid(z_coords, y_coords, x_coords, indexing="ij")
    pts = np.stack((xx, yy, zz), axis=-1)
    ijk = pts @ inv_t[:3, :3].T + inv_t[:3, 3]
    sampled = map_coordinates(
        voxel_grid.matrix.astype(np.float32),
        [ijk[..., 0], ijk[..., 1], ijk[..., 2]],
        order=1,
        mode="constant",
        cval=0.0,
    )
    return (sampled >= 0.5).astype(np.float32)


def voxelize_mesh_to_grid(
    mesh: trimesh.Trimesh,
    stack: SliceStack,
    mu_nominal: float = 1.0,
    transform: np.ndarray | None = None,
) -> np.ndarray:
    """Voxelize a posed CAD mesh onto the exact physical `(z, y, x)` grid of `stack` (R-IN-4).

    Args:
        mesh:       Input `trimesh.Trimesh` in CAD coordinates (mm).
        stack:      Target `SliceStack` defining the `(S, H2, W2)` physical grid.
        mu_nominal: Nominal material attenuation assigned to interior voxels.
        transform:  Optional `(4, 4)` SE(3) matrix mapping CAD coordinates into the scan frame.

    Returns:
        `[S, H2, W2]` float32 volume with `mu_nominal` inside the mesh and `0.0` outside.
    """
    if not math.isfinite(mu_nominal) or mu_nominal <= 0.0:
        raise ValueError(f"mu_nominal must be finite and > 0, got {mu_nominal}.")

    dy, dx = stack.spacing
    z_coords = stack.z.astype(np.float64, copy=False)
    y_coords = np.arange(stack.height, dtype=np.float64) * dy
    x_coords = np.arange(stack.width, dtype=np.float64) * dx

    if transform is not None:
        t_mat = np.asarray(transform, dtype=np.float64)
        if t_mat.shape != (4, 4) or not np.all(np.isfinite(t_mat)):
            raise ValueError(f"transform must be a finite (4, 4) matrix, got shape {t_mat.shape}.")
        posed_mesh = mesh.copy()
        posed_mesh.apply_transform(t_mat)
    else:
        posed_mesh = mesh

    triangles = np.asarray(posed_mesh.triangles, dtype=np.float64)
    if triangles.shape[0] == 0:
        return np.zeros(stack.shape, dtype=np.float32)

    if posed_mesh.is_watertight:
        occ = _voxelize_scanline_watertight(triangles, z_coords, y_coords, x_coords)
    else:
        occ = _voxelize_trimesh_fallback(posed_mesh, z_coords, y_coords, x_coords)

    return (occ * np.float32(mu_nominal)).astype(np.float32, copy=False)


def extract_self_topology_volume(
    stack: SliceStack,
    mu_nominal: float = 1.0,
    threshold: float | None = None,
) -> np.ndarray:
    """Extract outer-envelope prior volume directly from the scan for Self-Topology Mode (R-IN-5).

    Thresholds at ISO50, fills internal holes (both 3D and per-slice 2D), retains the largest
    connected component, and scales occupancy by `mu_nominal`.
    """
    if not math.isfinite(mu_nominal) or mu_nominal <= 0.0:
        raise ValueError(f"mu_nominal must be finite and > 0, got {mu_nominal}.")

    vol = stack.values[:, 0, :, :].astype(np.float32, copy=False)
    valid = stack.valid
    if not np.any(valid):
        return np.zeros(stack.shape, dtype=np.float32)

    iso = float(compute_iso50_threshold(vol[valid]) if threshold is None else threshold)
    mask = (vol >= iso) & valid

    if not np.any(mask):
        return np.zeros(stack.shape, dtype=np.float32)

    # Fill 3D enclosed voids and per-slice 2D enclosed holes to obtain the outer envelope.
    filled = binary_fill_holes(mask)
    for s_idx in range(filled.shape[0]):
        filled[s_idx] = binary_fill_holes(filled[s_idx])
    filled = binary_fill_holes(filled)

    structure = np.ones((3, 3, 3), dtype=np.int8)
    labeled, num_features = label(filled, structure=structure)
    if num_features == 0:
        return np.zeros(stack.shape, dtype=np.float32)

    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    largest_label = int(np.argmax(counts))
    envelope = labeled == largest_label
    return (envelope.astype(np.float32) * np.float32(mu_nominal)).astype(np.float32, copy=False)


def apply_ssp_blur_z(
    volume: np.ndarray,
    z_mm: np.ndarray,
    thickness_mm: np.ndarray,
) -> np.ndarray:
    """Convolve a 3D volume along Z with a Gaussian slice sensitivity profile (FWHM = thickness) (R-IN-4).

    Accepts `[S, H, W]` or `[S, 1, H, W]` and returns a float32 array of the same shape.
    """
    vol_in = np.asarray(volume, dtype=np.float32)
    if vol_in.ndim == 4 and vol_in.shape[1] == 1:
        has_ch = True
        vol = vol_in[:, 0, :, :]
    elif vol_in.ndim == 3:
        has_ch = False
        vol = vol_in
    else:
        raise ValueError(f"volume must have shape [S, H, W] or [S, 1, H, W], got {vol_in.shape}.")

    num_slices = vol.shape[0]
    z_arr = np.asarray(z_mm, dtype=np.float64)
    th_arr = np.asarray(thickness_mm, dtype=np.float64)
    if z_arr.shape != (num_slices,):
        raise ValueError(f"z_mm must have shape [{num_slices}], got {z_arr.shape}.")
    if th_arr.ndim == 0:
        th_arr = np.full((num_slices,), float(th_arr.item()), dtype=np.float64)
    if th_arr.shape != (num_slices,):
        raise ValueError(f"thickness_mm must have shape [{num_slices}], got {th_arr.shape}.")
    if np.any(~np.isfinite(th_arr)) or np.any(th_arr <= 0.0):
        raise ValueError("thickness_mm must be finite and strictly positive.")

    if num_slices <= 1:
        out = vol.astype(np.float32, copy=True)
        return out[:, None, :, :] if has_ch else out

    sigma_z_mm = th_arr * _FWHM_TO_SIGMA
    diffs = np.diff(z_arr)
    dz0 = float(diffs[0])
    is_uniform_z = abs(dz0) > 1e-12 and bool(np.allclose(diffs, dz0, rtol=1e-4, atol=1e-6))
    is_const_th = bool(np.allclose(th_arr, th_arr[0], rtol=1e-4, atol=1e-6))

    if is_uniform_z and is_const_th and num_slices > 512:
        sigma_px = float(sigma_z_mm[0] / abs(dz0))
        blurred = gaussian_filter1d(vol, sigma=sigma_px, axis=0, mode="nearest").astype(np.float32)
    else:
        # Exact per-slice normalized Gaussian SSP quadrature weights along z.
        dz_weights = np.empty((num_slices,), dtype=np.float64)
        dz_weights[0] = abs(float(z_arr[1] - z_arr[0]))
        dz_weights[-1] = abs(float(z_arr[-1] - z_arr[-2]))
        if num_slices > 2:
            dz_weights[1:-1] = 0.5 * np.abs(z_arr[2:] - z_arr[:-2])
        dz_weights = np.maximum(dz_weights, 1e-12)

        delta_z = z_arr[:, None] - z_arr[None, :]  # [S, S]
        inv_sigma = 1.0 / np.maximum(sigma_z_mm[:, None], 1e-12)
        weights = np.exp(-0.5 * (delta_z * inv_sigma) ** 2) * dz_weights[None, :]
        row_sums = np.sum(weights, axis=1, keepdims=True)
        weights = np.where(row_sums > 0.0, weights / np.maximum(row_sums, 1e-12), 0.0)
        blurred = np.tensordot(weights.astype(np.float32), vol, axes=([1], [0])).astype(np.float32)

    return blurred[:, None, :, :] if has_ch else blurred


def render_matched_sections_raw(
    prior_volume: np.ndarray,
    stack: SliceStack,
) -> np.ndarray:
    """Render SSP-blurred matched-plane sections in physical units `[S, 1, H2, W2]` (R-IN-4)."""
    prior = np.asarray(prior_volume, dtype=np.float32)
    if prior.shape != stack.shape:
        raise ValueError(
            f"prior_volume shape {prior.shape} must match stack shape {stack.shape}."
        )
    blurred = apply_ssp_blur_z(prior, stack.z, stack.thickness)
    blurred = np.where(stack.valid, blurred, np.float32(0.0)).astype(np.float32, copy=False)
    return np.ascontiguousarray(blurred[:, None, :, :], dtype=np.float32)


def _resize_letterbox_square(
    image_2d: np.ndarray,
    h1: int,
    spacing_hw: tuple[float, float],
    scale_mm_per_px: float,
) -> np.ndarray:
    """Resize a 2D view preserving physical aspect ratio and center-pad into `[h1, h1]`."""
    img = np.asarray(image_2d, dtype=np.float32)
    src_h, src_w = img.shape
    sh, sw = spacing_hw

    phys_h = src_h * sh
    phys_w = src_w * sw
    target_h = max(1, min(h1, round(phys_h / scale_mm_per_px)))
    target_w = max(1, min(h1, round(phys_w / scale_mm_per_px)))

    if target_h == src_h and target_w == src_w:
        resized = img
    else:
        resized = zoom(img, (target_h / src_h, target_w / src_w), order=1).astype(np.float32)

    canvas = np.zeros((h1, h1), dtype=np.float32)
    y0 = (h1 - target_h) // 2
    x0 = (h1 - target_w) // 2
    canvas[y0 : y0 + target_h, x0 : x0 + target_w] = resized
    return canvas


def _compute_centroid_indices(volume: np.ndarray) -> tuple[int, int, int]:
    num_z, height, width = volume.shape
    fg = volume > 0.0
    if np.any(fg):
        coords = np.argwhere(fg)
        cz, cy, cx = np.mean(coords, axis=0)
        return (
            int(np.clip(round(float(cz)), 0, num_z - 1)),
            int(np.clip(round(float(cy)), 0, height - 1)),
            int(np.clip(round(float(cx)), 0, width - 1)),
        )
    return (num_z // 2, height // 2, width // 2)


def render_prior_views(
    prior_volume: np.ndarray,
    stack: SliceStack,
    windows: Sequence[tuple[float, float]],
    n_views: int = 16,
    view_kind: str = "projection",
    h1: int = 256,
    include_matched_sections: bool = True,
) -> tuple[ViewSet, np.ndarray | None]:
    """Render Tower 1 macro views (3 tri-planar flats + N rotated views) and matched sections (R-IN-4).

    Pure NumPy/SciPy implementation with no OpenGL dependency.

    Args:
        prior_volume:             `[S, H2, W2]` float32 physical-unit prior volume.
        stack:                    Corresponding `SliceStack` providing physical coordinates and SSP thickness.
        windows:                  3-channel `(center, width)` window specification for `apply_window_map`.
        n_views:                  Number of rotated views `N >= 0` (`0` keeps only the 3 tri-planar flats).
        view_kind:                `"projection"` (parallel line integral, `Δθ = 180°/N`) or
                                  `"shell"` (orthographic depth/silhouette, `Δθ = 360°/N`).
        h1:                       Output square resolution `H1 × H1` for macro views.
        include_matched_sections: If True, also return `[S, 3, H2, W2]` SSP-blurred window-mapped sections.

    Returns:
        `(view_set, matched_sections)` where `matched_sections` is `[S, 3, H2, W2]` float32 or `None`.
    """
    prior = np.asarray(prior_volume, dtype=np.float32)
    if prior.shape != stack.shape:
        raise ValueError(
            f"prior_volume shape {prior.shape} must match stack shape {stack.shape}."
        )
    if n_views < 0:
        raise ValueError(f"n_views must be >= 0, got {n_views}.")
    if view_kind not in ("projection", "shell"):
        raise ValueError(f"view_kind must be 'projection' or 'shell', got {view_kind!r}.")
    if h1 < 1:
        raise ValueError(f"h1 must be >= 1, got {h1}.")

    num_z, height, width = stack.shape
    dy, dx = stack.spacing
    dz = float(np.median(np.abs(np.diff(stack.z)))) if num_z > 1 else float(stack.thickness[0])
    dz = max(dz, 1e-6)

    extent_z = num_z * dz
    extent_y = height * dy
    extent_x = width * dx
    # Account for diagonal extent during in-plane rotation so rotated views fit without cropping.
    diag_xy = math.hypot(extent_x, extent_y)
    max_extent = max(extent_z, diag_xy if n_views > 0 else max(extent_x, extent_y))
    scale_mm = float(max_extent / h1)

    mu_ref = float(np.max(prior))
    if mu_ref <= 1e-8:
        mu_ref = 1.0

    raw_list: list[np.ndarray] = []
    alpha_list: list[np.ndarray] = []
    geom_list: list[tuple[float, float, float, float]] = []

    # 1. Three tri-planar orthogonal flats through the volume centroid (view_type = 0).
    iz_c, iy_c, ix_c = _compute_centroid_indices(prior)
    flat_specs: list[tuple[np.ndarray, tuple[float, float], float, float]] = [
        (prior[iz_c, :, :], (dy, dx), 0.0, float(stack.z[iz_c])),
        (prior[:, iy_c, :], (dz, dx), 0.5 * math.pi, float(iy_c * dy)),
        (prior[:, :, ix_c], (dz, dy), math.pi, float(ix_c * dx)),
    ]
    for flat_img, sp_hw, theta_rad, plane_coord in flat_specs:
        raw_sq = _resize_letterbox_square(flat_img, h1, sp_hw, scale_mm)
        raw_sq = np.maximum(raw_sq, np.float32(0.0))
        alpha_src = (flat_img > 1e-6).astype(np.float32)
        alpha_sq = np.clip(_resize_letterbox_square(alpha_src, h1, sp_hw, scale_mm), 0.0, 1.0)
        raw_list.append(raw_sq)
        alpha_list.append(alpha_sq)
        geom_list.append((theta_rad, plane_coord, float(VIEW_TYPE_FLAT), scale_mm))

    # 2. N rotated macro views (parallel-beam projections or orthographic depth shells).
    if n_views > 0:
        # Ensure isotropic in-plane (Y, X) spacing prior to rotation around Z.
        inplane_ratio = max(dy, dx) / min(dy, dx)
        if inplane_ratio > 1.02:
            sp_xy = min(dy, dx)
            vol_rot_src = zoom(prior, (1.0, dy / sp_xy, dx / sp_xy), order=1).astype(np.float32)
        else:
            sp_xy = 0.5 * (dy + dx)
            vol_rot_src = prior

        if view_kind == "projection":
            angle_step = math.pi / n_views  # Δθ = 180° / N
            # Compute consistent normalization across all angles so intensities match physical window range.
            rotated_projs: list[tuple[float, np.ndarray]] = []
            max_integral = 0.0
            for k in range(n_views):
                theta = k * angle_step
                rot_vol = rotate(
                    vol_rot_src,
                    angle=math.degrees(theta),
                    axes=(1, 2),
                    reshape=True,
                    order=1,
                    mode="constant",
                    cval=0.0,
                )
                rot_vol = np.maximum(rot_vol, np.float32(0.0))
                proj = np.sum(rot_vol, axis=1, dtype=np.float32) * np.float32(sp_xy)
                cur_max = float(np.max(proj))
                max_integral = max(max_integral, cur_max)
                rotated_projs.append((theta, proj))

            norm_factor = np.float32(mu_ref / max_integral) if max_integral > 1e-8 else np.float32(1.0)
            for theta, proj in rotated_projs:
                proj_norm = proj * norm_factor
                raw_sq = np.maximum(
                    _resize_letterbox_square(proj_norm, h1, (dz, sp_xy), scale_mm),
                    np.float32(0.0),
                )
                alpha_src = (proj > 1e-6).astype(np.float32)
                alpha_sq = np.clip(
                    _resize_letterbox_square(alpha_src, h1, (dz, sp_xy), scale_mm),
                    0.0,
                    1.0,
                )
                raw_list.append(raw_sq)
                alpha_list.append(alpha_sq)
                geom_list.append((theta, float("nan"), float(VIEW_TYPE_PROJECTION), scale_mm))
        else:
            angle_step = (2.0 * math.pi) / n_views  # Δθ = 360° / N
            occ_thresh = 0.5 * mu_ref
            for k in range(n_views):
                theta = k * angle_step
                rot_vol = rotate(
                    vol_rot_src,
                    angle=math.degrees(theta),
                    axes=(1, 2),
                    reshape=True,
                    order=1,
                    mode="constant",
                    cval=0.0,
                )
                occ = rot_vol >= occ_thresh
                has_hit = np.any(occ, axis=1)  # [S, W_rot]
                first_hit = np.argmax(occ, axis=1).astype(np.float32)
                depth_span = max(rot_vol.shape[1] - 1, 1)
                depth_img = np.where(
                    has_hit,
                    (1.0 - first_hit / float(depth_span)) * mu_ref,
                    0.0,
                ).astype(np.float32)

                raw_sq = np.maximum(
                    _resize_letterbox_square(depth_img, h1, (dz, sp_xy), scale_mm),
                    np.float32(0.0),
                )
                alpha_src = has_hit.astype(np.float32)
                alpha_sq = np.clip(
                    _resize_letterbox_square(alpha_src, h1, (dz, sp_xy), scale_mm),
                    0.0,
                    1.0,
                )
                raw_list.append(raw_sq)
                alpha_list.append(alpha_sq)
                geom_list.append((theta, float("nan"), float(VIEW_TYPE_SHELL), scale_mm))

    raw_images = np.stack(raw_list, axis=0)[:, None, :, :].astype(np.float32)  # [V, 1, h1, h1]
    alpha = np.stack(alpha_list, axis=0).astype(np.float32)  # [V, h1, h1]
    geom = np.asarray(geom_list, dtype=np.float32)  # [V, 4]
    images = apply_window_map(raw_images, windows, normalize_imagenet=True)

    view_set = ViewSet(
        images=images,
        geom=geom,
        alpha=alpha,
        raw_images=raw_images,
    )

    if include_matched_sections:
        matched_raw = render_matched_sections_raw(prior, stack)
        matched_sections = apply_window_map(matched_raw, windows, normalize_imagenet=True)
    else:
        matched_sections = None

    return view_set, matched_sections


def render_configured_prior(
    stack: SliceStack,
    cfg: TwoTowerConfig,
    nominal_volume: np.ndarray | None = None,
    *,
    include_matched_sections: bool = True,
) -> tuple[ViewSet, np.ndarray | None]:
    """Render Tower 1 `(view_set, matched_sections)` for `cfg.prior.mode`.

    Nominal-Prior Mode renders `nominal_volume` with matched sections (R-IN-4). Self-Topology
    Mode renders the scan's own outer envelope and never has matched sections (R-IN-5).
    """
    if cfg.prior.mode == "nominal":
        if nominal_volume is None:
            raise ValueError("Nominal-Prior Mode requires `nominal_volume`.")
        volume, matched = nominal_volume, include_matched_sections
    else:
        volume, matched = extract_self_topology_volume(stack, mu_nominal=cfg.prior.mu_nominal), False
    return render_prior_views(
        volume,
        stack,
        windows=cfg.intensity.windows,
        n_views=cfg.prior.n_views,
        view_kind=cfg.prior.view_kind,
        h1=cfg.prior.H1,
        include_matched_sections=matched,
    )


__all__ = [
    "apply_ssp_blur_z",
    "extract_self_topology_volume",
    "render_configured_prior",
    "render_matched_sections_raw",
    "render_prior_views",
    "voxelize_mesh_to_grid",
]
