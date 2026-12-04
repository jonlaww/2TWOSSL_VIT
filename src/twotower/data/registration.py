from __future__ import annotations

import itertools
import math

import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from skimage.measure import marching_cubes

from twotower.data.schema import (
    STATUS_ACCEPT,
    STATUS_REPEAT_CAPTURE,
    RegistrationResult,
    SliceStack,
)


def _otsu_threshold_from_hist(counts: np.ndarray, bin_centers: np.ndarray) -> float:
    total = float(np.sum(counts))
    if total <= 0.0:
        return float(bin_centers[len(bin_centers) // 2])
    probs = counts.astype(np.float64) / total
    omega = np.cumsum(probs)
    mu = np.cumsum(probs * bin_centers)
    mu_total = mu[-1]

    denom = omega * (1.0 - omega)
    valid = denom > 1e-12
    if not np.any(valid):
        return float(mu_total)

    between_var = np.zeros_like(denom)
    between_var[valid] = ((mu_total * omega[valid] - mu[valid]) ** 2) / denom[valid]
    best_idx = int(np.argmax(between_var))
    return float(bin_centers[best_idx])


def compute_iso50_threshold(values: np.ndarray) -> float:
    """Compute the ISO50 surface threshold midway between background and material modes (R-IN-3).

    Uses an Otsu split of the intensity histogram to separate the background and material
    distributions, then locates the modal peak of each smoothed half-histogram and returns
    their midpoint. This makes the estimate robust to small high-attenuation inclusions.
    """
    arr = np.asarray(values, dtype=np.float64).ravel()
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        raise ValueError("Cannot compute ISO50 threshold on empty or non-finite array.")

    vmin = float(np.min(finite))
    vmax = float(np.max(finite))
    if math.isclose(vmin, vmax, rel_tol=0.0, abs_tol=1e-12):
        return vmin

    counts, edges = np.histogram(finite, bins=256, range=(vmin, vmax))
    bin_centers = 0.5 * (edges[:-1] + edges[1:])
    t_otsu = _otsu_threshold_from_hist(counts, bin_centers)

    smoothed = gaussian_filter1d(counts.astype(np.float64), sigma=1.5, mode="nearest")
    low_mask = bin_centers <= t_otsu
    high_mask = bin_centers > t_otsu

    if not np.any(low_mask) or not np.any(high_mask):
        return float(t_otsu)
    if float(np.sum(counts[low_mask])) <= 0.0 or float(np.sum(counts[high_mask])) <= 0.0:
        return float(t_otsu)

    mode_bg = float(bin_centers[low_mask][int(np.argmax(smoothed[low_mask]))])
    mode_mat = float(bin_centers[high_mask][int(np.argmax(smoothed[high_mask]))])
    return 0.5 * (mode_bg + mode_mat)


def extract_scan_surface_points(
    stack: SliceStack,
    threshold: float | None = None,
    step_size: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract physical-coordinate `(x, y, z)` surface points and unit normals via marching cubes (R-IN-3).

    Args:
        stack:     Calibrated input `SliceStack`.
        threshold: Isosurface threshold in physical units; defaults to `compute_iso50_threshold`.
        step_size: Marching-cubes voxel stride (>= 1).

    Returns:
        `(vertices_mm, normals)` where both arrays have shape `[N, 3]` (float64) in `(x, y, z)`
        physical mm coordinates with unit-length outward normals.
    """
    if step_size < 1:
        raise ValueError(f"step_size must be >= 1, got {step_size}.")

    vol = stack.values[:, 0, :, :].astype(np.float32, copy=False)
    valid = stack.valid
    if not np.any(valid):
        raise ValueError("SliceStack contains no valid pixels for surface extraction.")

    valid_vals = vol[valid]
    iso = float(compute_iso50_threshold(valid_vals) if threshold is None else threshold)
    if not math.isfinite(iso):
        raise ValueError(f"Surface threshold must be finite, got {iso}.")

    if np.all(valid):
        vol_masked = vol
    else:
        fill_val = float(np.min(valid_vals))
        vol_masked = np.where(valid, vol, fill_val).astype(np.float32, copy=False)

    vmin = float(np.min(vol_masked))
    vmax = float(np.max(vol_masked))
    if not (vmin < iso < vmax):
        raise ValueError(
            f"ISO50 threshold {iso:.6f} does not lie strictly within volume range [{vmin:.6f}, {vmax:.6f}]."
        )

    verts_zyx, _faces, normals_zyx, _vals = marching_cubes(
        vol_masked,
        level=iso,
        step_size=int(step_size),
        gradient_direction="descent",
    )

    num_slices = stack.num_slices
    dy, dx = stack.spacing
    z_indices = np.arange(num_slices, dtype=np.float64)
    z_mm = np.interp(verts_zyx[:, 0].astype(np.float64), z_indices, stack.z)
    y_mm = verts_zyx[:, 1].astype(np.float64) * dy
    x_mm = verts_zyx[:, 2].astype(np.float64) * dx
    vertices_mm = np.column_stack((x_mm, y_mm, z_mm)).astype(np.float64)

    dz_avg = float(np.mean(np.diff(stack.z))) if num_slices > 1 else 1.0
    dz_scale = max(abs(dz_avg), 1e-12)
    nx = normals_zyx[:, 2].astype(np.float64) / dx
    ny = normals_zyx[:, 1].astype(np.float64) / dy
    nz = normals_zyx[:, 0].astype(np.float64) / dz_scale
    if dz_avg < 0.0:
        nz = -nz

    normals_xyz = np.column_stack((nx, ny, nz)).astype(np.float64)
    norms = np.linalg.norm(normals_xyz, axis=1, keepdims=True)
    nonzero = norms[:, 0] > 1e-12
    normals_xyz[nonzero] /= norms[nonzero]
    normals_xyz[~nonzero] = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    return vertices_mm, normals_xyz


def _sample_mesh_surface_deterministic(mesh: trimesh.Trimesh, count: int, seed: int = 0) -> np.ndarray:
    """Deterministically sample points uniformly by surface area from a `trimesh.Trimesh`."""
    if count < 1:
        raise ValueError(f"sample_points must be >= 1, got {count}.")
    triangles = np.asarray(mesh.triangles, dtype=np.float64)
    if triangles.shape[0] == 0:
        raise ValueError("CAD mesh contains no triangles.")

    areas = np.asarray(mesh.area_faces, dtype=np.float64)
    total_area = float(np.sum(areas))
    if not math.isfinite(total_area) or total_area <= 0.0:
        raise ValueError("CAD mesh has zero or non-finite surface area.")

    probs = areas / total_area
    rng = np.random.default_rng(seed)
    face_idx = rng.choice(triangles.shape[0], size=count, replace=True, p=probs)

    u = rng.random(count)
    v = rng.random(count)
    sqrt_u = np.sqrt(u)
    w0 = 1.0 - sqrt_u
    w1 = sqrt_u * (1.0 - v)
    w2 = sqrt_u * v

    chosen = triangles[face_idx]  # [count, 3, 3]
    pts = w0[:, None] * chosen[:, 0] + w1[:, None] * chosen[:, 1] + w2[:, None] * chosen[:, 2]
    return pts.astype(np.float64)


def _pca_frame(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(centroid, eigenvalues_desc, basis_SO3)` with columns as principal axes."""
    centroid = np.mean(points, axis=0, dtype=np.float64)
    centered = points - centroid
    cov = (centered.T @ centered) / max(points.shape[0], 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    basis = eigvecs[:, order]
    if float(np.linalg.det(basis)) < 0.0:
        basis[:, 2] = -basis[:, 2]
    return centroid, eigvals, basis


def _project_so3(rot: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(rot)
    r = u @ vt
    if float(np.linalg.det(r)) < 0.0:
        u[:, -1] *= -1.0
        r = u @ vt
    return r


def _build_se3(rot: np.ndarray, trans: np.ndarray) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = _project_so3(rot)
    mat[:3, 3] = trans
    return mat


def _proper_signed_permutations() -> list[np.ndarray]:
    """Return all 24 proper signed permutation matrices in SO(3) (cube rotational group)."""
    mats: list[np.ndarray] = []
    eye = np.eye(3, dtype=np.float64)
    for perm in itertools.permutations((0, 1, 2)):
        p_mat = eye[:, list(perm)]
        for signs in itertools.product((-1.0, 1.0), repeat=3):
            cand = p_mat * np.asarray(signs, dtype=np.float64)[None, :]
            if float(np.linalg.det(cand)) > 0.5:
                mats.append(cand)
    return mats


def _coarse_pca_candidates(
    cad_pts: np.ndarray,
    scan_pts: np.ndarray,
    scan_tree: cKDTree,
    top_k: int = 3,
) -> list[np.ndarray]:
    c_cad, eig_cad, u_cad = _pca_frame(cad_pts)
    c_scan, _eig_scan, u_scan = _pca_frame(scan_pts)

    rot_candidates: list[np.ndarray] = [np.eye(3, dtype=np.float64)]
    for perm in _proper_signed_permutations():
        rot_candidates.append(u_scan @ perm @ u_cad.T)

    # Subsample scan points for fast symmetric scoring during coarse ranking.
    if scan_pts.shape[0] > cad_pts.shape[0]:
        stride = max(scan_pts.shape[0] // cad_pts.shape[0], 1)
        scan_sub = scan_pts[::stride]
    else:
        scan_sub = scan_pts

    def _score_rotation(r_cand: np.ndarray) -> tuple[float, np.ndarray]:
        r_clean = _project_so3(r_cand)
        t_cand = c_scan - r_clean @ c_cad
        src = cad_pts @ r_clean.T + t_cand
        d_fwd, _ = scan_tree.query(src)
        rms_fwd = float(np.sqrt(np.mean(d_fwd * d_fwd)))
        # Symmetric check prevents a small part collapsing onto one face of a larger part.
        src_tree = cKDTree(src)
        d_bwd, _ = src_tree.query(scan_sub)
        rms_bwd = float(np.sqrt(np.mean(d_bwd * d_bwd)))
        return 0.5 * (rms_fwd + rms_bwd), _build_se3(r_clean, t_cand)

    scored: list[tuple[float, np.ndarray]] = [_score_rotation(r) for r in rot_candidates]
    scored.sort(key=lambda item: item[0])

    # If any pair of CAD eigenvalues is nearly degenerate (e.g. cylinder or square prism),
    # sweep 30-degree rotations around the third (unique) axis for the top coarse poses.
    eps_rel = 0.25
    degenerate_axes: list[int] = []
    for ax_a, ax_b, ax_rot in ((0, 1, 2), (1, 2, 0), (0, 2, 1)):
        hi = max(float(eig_cad[ax_a]), float(eig_cad[ax_b]), 1e-12)
        if abs(float(eig_cad[ax_a]) - float(eig_cad[ax_b])) / hi < eps_rel:
            degenerate_axes.append(ax_rot)

    if degenerate_axes:
        base_top = [mat[:3, :3] for _s, mat in scored[:4]]
        for ax_rot in degenerate_axes:
            axis_cad = u_cad[:, ax_rot]
            for r_base in base_top:
                axis_scan = r_base @ axis_cad
                for deg in range(30, 360, 30):
                    r_spin = Rotation.from_rotvec(math.radians(float(deg)) * axis_scan).as_matrix()
                    scored.append(_score_rotation(r_spin @ r_base))
        scored.sort(key=lambda item: item[0])

    # Keep top_k distinct rotation candidates (separated by > 10 degrees).
    selected: list[np.ndarray] = []
    for _score, mat in scored:
        is_dup = False
        for existing in selected:
            r_diff = mat[:3, :3].T @ existing[:3, :3]
            cos_ang = np.clip(0.5 * (float(np.trace(r_diff)) - 1.0), -1.0, 1.0)
            if math.acos(cos_ang) < math.radians(10.0):
                is_dup = True
                break
        if not is_dup:
            selected.append(mat)
            if len(selected) >= top_k:
                break
    return selected


def _compute_surface_rms(
    src_pts: np.ndarray,
    scan_pts: np.ndarray,
    scan_normals: np.ndarray,
    scan_tree: cKDTree,
    tangential_radius_mm: float,
) -> tuple[float, np.ndarray]:
    """Compute point-to-surface RMS residual removing discrete marching-cubes vertex-grid bias.

    Within one scan voxel tangentially of the nearest surface vertex, uses the point-to-plane
    normal residual `|(p - q) · n|`. Outside that local tangent patch (e.g. misaligned geometry
    or wrong part), uses the full Euclidean nearest-neighbor distance `||p - q||`.
    """
    dists, nn_idx = scan_tree.query(src_pts)
    q = scan_pts[nn_idx]
    n = scan_normals[nn_idx]
    normal_dist = np.abs(np.sum((src_pts - q) * n, axis=1))
    tangential_sq = np.maximum(dists * dists - normal_dist * normal_dist, 0.0)
    eff_dist = np.where(
        tangential_sq <= (tangential_radius_mm * tangential_radius_mm),
        normal_dist,
        dists,
    )
    return float(np.sqrt(np.mean(eff_dist * eff_dist))), nn_idx


def _run_point_to_plane_icp(
    cad_pts: np.ndarray,
    scan_pts: np.ndarray,
    scan_normals: np.ndarray,
    scan_tree: cKDTree,
    init_transform: np.ndarray,
    max_iters: int,
    tangential_radius_mm: float,
) -> tuple[np.ndarray, float]:
    """Refine rigid SE(3) pose via damped linearized point-to-plane ICP."""
    transform = init_transform.copy()
    damping = 1e-6

    def _eval_rms(mat: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        src_pts = cad_pts @ mat[:3, :3].T + mat[:3, 3]
        rms, nn_idx = _compute_surface_rms(
            src_pts, scan_pts, scan_normals, scan_tree, tangential_radius_mm
        )
        return rms, src_pts, nn_idx

    best_rms, src, idx = _eval_rms(transform)
    best_transform = transform.copy()

    for _ in range(max_iters):
        q = scan_pts[idx]
        n = scan_normals[idx]

        cross = np.cross(src, n)  # [N, 3]
        jac = np.concatenate((cross, n), axis=1)  # [N, 6]
        residual = np.sum((q - src) * n, axis=1)  # [N]

        h_mat = jac.T @ jac
        g_vec = jac.T @ residual
        diag_scale = max(float(np.mean(np.diag(h_mat))), 1.0)

        accepted = False
        step_norm = 0.0
        for _lm_try in range(5):
            h_reg = h_mat + (damping * diag_scale) * np.eye(6, dtype=np.float64)
            try:
                delta = np.linalg.solve(h_reg, g_vec)
            except np.linalg.LinAlgError:
                damping *= 10.0
                continue

            rot_vec = delta[:3]
            trans_vec = delta[3:]
            # Guard against huge rotational steps during early iterations.
            rot_mag = float(np.linalg.norm(rot_vec))
            if rot_mag > 0.5:
                scale = 0.5 / rot_mag
                rot_vec = rot_vec * scale
                trans_vec = trans_vec * scale

            d_rot = Rotation.from_rotvec(rot_vec).as_matrix()
            d_mat = np.eye(4, dtype=np.float64)
            d_mat[:3, :3] = d_rot
            d_mat[:3, 3] = trans_vec

            cand_transform = d_mat @ transform
            cand_transform = _build_se3(cand_transform[:3, :3], cand_transform[:3, 3])
            cand_rms, cand_src, cand_idx = _eval_rms(cand_transform)

            if cand_rms <= best_rms + 1e-6:
                transform = cand_transform
                src, idx = cand_src, cand_idx
                if cand_rms < best_rms:
                    best_rms = cand_rms
                    best_transform = cand_transform.copy()
                damping = max(damping * 0.5, 1e-8)
                step_norm = float(np.linalg.norm(rot_vec) + np.linalg.norm(trans_vec))
                accepted = True
                break

            damping = min(damping * 10.0, 1e4)

        if not accepted or step_norm < 1e-6:
            break

    return best_transform, best_rms


def register_cad_to_scan(
    cad_mesh: trimesh.Trimesh,
    stack: SliceStack,
    max_icp_rms_mm: float = 0.1,
    max_icp_iters: int = 30,
    sample_points: int = 2000,
) -> RegistrationResult:
    """Register a nominal CAD mesh to a scanned `SliceStack` via PCA + point-to-plane ICP (R-IN-3).

    Args:
        cad_mesh:       Nominal CAD surface mesh in mm.
        stack:          Target `SliceStack` in physical units.
        max_icp_rms_mm: Maximum acceptable RMS surface residual in mm before flagging `repeat_capture`.
        max_icp_iters:  Maximum point-to-plane ICP refinement iterations.
        sample_points:  Number of surface points sampled from `cad_mesh`.

    Returns:
        `RegistrationResult(transform, rms_mm, status, reason)` with `transform` mapping CAD
        coordinates into the scan physical frame (`p_scan = R @ p_cad + t`).
    """
    if max_icp_rms_mm <= 0.0 or not math.isfinite(max_icp_rms_mm):
        raise ValueError(f"max_icp_rms_mm must be finite and > 0, got {max_icp_rms_mm}.")
    if max_icp_iters < 0:
        raise ValueError(f"max_icp_iters must be >= 0, got {max_icp_iters}.")

    scan_pts, scan_normals = extract_scan_surface_points(stack)
    cad_pts = _sample_mesh_surface_deterministic(cad_mesh, count=sample_points, seed=0)
    scan_tree = cKDTree(scan_pts)

    dy, dx = stack.spacing
    dz = float(np.median(np.abs(np.diff(stack.z)))) if stack.num_slices > 1 else max(dy, dx)
    tangential_radius_mm = max(dx, dy, dz)

    coarse_candidates = _coarse_pca_candidates(cad_pts, scan_pts, scan_tree, top_k=3)

    best_transform = coarse_candidates[0]
    best_rms = float("inf")
    for idx, init_mat in enumerate(coarse_candidates):
        cand_mat, cand_rms = _run_point_to_plane_icp(
            cad_pts=cad_pts,
            scan_pts=scan_pts,
            scan_normals=scan_normals,
            scan_tree=scan_tree,
            init_transform=init_mat,
            max_iters=max_icp_iters,
            tangential_radius_mm=tangential_radius_mm,
        )
        if cand_rms < best_rms:
            best_rms = cand_rms
            best_transform = cand_mat
        # Stop early once the primary candidate already converges cleanly below threshold.
        if idx == 0 and best_rms <= 0.5 * max_icp_rms_mm:
            break

    if best_rms > max_icp_rms_mm:
        status = STATUS_REPEAT_CAPTURE
        reason = "registration residual too high"
    else:
        status = STATUS_ACCEPT
        reason = ""

    return RegistrationResult(
        transform=best_transform,
        rms_mm=best_rms,
        status=status,
        reason=reason,
    )


__all__ = [
    "compute_iso50_threshold",
    "extract_scan_surface_points",
    "register_cad_to_scan",
]
