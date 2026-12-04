from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import trimesh
from scipy.ndimage import binary_erosion, distance_transform_edt

from twotower.data.render_prior import apply_ssp_blur_z
from twotower.data.schema import SliceStack

DefectKind = Literal["pore", "inclusion", "bump", "dent"]

CLASS_ID_PORE: int = 0
CLASS_ID_INCLUSION: int = 1
CLASS_ID_SURFACE: int = 2
CLASS_NAMES: tuple[str, str, str] = ("pore", "inclusion", "surface")


@dataclass(frozen=True)
class SyntheticDefect:
    """Ground-truth defect record embedded into a synthetic phantom (R-IN-6)."""

    kind: DefectKind
    class_id: int
    center_mm: tuple[float, float, float]
    radius_mm: float
    volume_true_mm3: float
    delta_mu: float


@dataclass(frozen=True)
class SyntheticPhantom:
    """Synthetic CT/volumetric test phantom with CAD reference and voxel ground truth (R-IN-6).

    Attributes:
        stack:            Simulated live `SliceStack` (SSP-blurred along z + Gaussian noise).
        nominal_volume:   `[S, H, W]` float32 defect-free nominal attenuation volume.
        nominal_mesh:     Watertight `trimesh.Trimesh` matching `nominal_volume` in mm `(x, y, z)`.
        gt_mask:          `[S, 3, H, W]` float32 per-class binary ground truth
                          (`0 = pore`, `1 = inclusion`, `2 = surface`).
        gt_instance_mask: `[S, H, W]` int32 instance IDs (`0` background, `1..N` indexing `defects`).
        defects:          List of `SyntheticDefect` records in instance order.
    """

    stack: SliceStack
    nominal_volume: np.ndarray
    nominal_mesh: trimesh.Trimesh
    gt_mask: np.ndarray
    gt_instance_mask: np.ndarray
    defects: list[SyntheticDefect]


def _build_extruded_annulus_mesh(
    outer_xy: np.ndarray,
    inner_xy: np.ndarray,
    z0: float,
    z1: float,
) -> trimesh.Trimesh:
    """Build a watertight manifold mesh by extruding the region between outer and inner 2D loops."""
    n_pts = outer_xy.shape[0]
    bot_out = np.column_stack((outer_xy, np.full(n_pts, z0, dtype=np.float64)))
    top_out = np.column_stack((outer_xy, np.full(n_pts, z1, dtype=np.float64)))
    bot_in = np.column_stack((inner_xy, np.full(n_pts, z0, dtype=np.float64)))
    top_in = np.column_stack((inner_xy, np.full(n_pts, z1, dtype=np.float64)))
    vertices = np.vstack((bot_out, top_out, bot_in, top_in))

    faces: list[tuple[int, int, int]] = []
    for k in range(n_pts):
        kn = (k + 1) % n_pts
        # Outer wall (+normal outward)
        faces.append((k, kn, n_pts + kn))
        faces.append((k, n_pts + kn, n_pts + k))
        # Inner bore wall (+normal inward toward hole center)
        faces.append((2 * n_pts + k, 3 * n_pts + kn, 2 * n_pts + kn))
        faces.append((2 * n_pts + k, 3 * n_pts + k, 3 * n_pts + kn))
        # Top annular cap (+z)
        faces.append((n_pts + k, n_pts + kn, 3 * n_pts + kn))
        faces.append((n_pts + k, 3 * n_pts + kn, 3 * n_pts + k))
        # Bottom annular cap (-z)
        faces.append((k, 2 * n_pts + kn, kn))
        faces.append((k, 2 * n_pts + k, 2 * n_pts + kn))

    mesh = trimesh.Trimesh(vertices=vertices, faces=np.asarray(faces, dtype=np.int64), process=True)
    if mesh.volume < 0.0:
        mesh.invert()
    return mesh


def _build_box_with_hole_mesh(
    center: tuple[float, float, float],
    extents: tuple[float, float, float],
    hole_xy: tuple[float, float],
    hole_radius: float,
    n_radial: int = 64,
) -> trimesh.Trimesh:
    cx, cy, cz = center
    hx, hy, hz = 0.5 * extents[0], 0.5 * extents[1], 0.5 * extents[2]
    ox, oy = hole_xy

    base_angles = np.linspace(0.0, 2.0 * math.pi, n_radial, endpoint=False)
    corner_angles = [
        math.atan2(cy + sy * hy - oy, cx + sx * hx - ox) % (2.0 * math.pi)
        for sx in (-1.0, 1.0)
        for sy in (-1.0, 1.0)
    ]
    all_angles = np.sort(np.concatenate((base_angles, np.asarray(corner_angles, dtype=np.float64))))
    dedup: list[float] = []
    for ang in all_angles:
        if not dedup or (ang - dedup[-1]) > 1e-4:
            dedup.append(float(ang))
    if len(dedup) > 1 and (2.0 * math.pi - dedup[-1] + dedup[0]) <= 1e-4:
        dedup.pop()
    thetas = np.asarray(dedup, dtype=np.float64)

    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)
    outer_xy = np.empty((thetas.shape[0], 2), dtype=np.float64)
    for idx, (dx_r, dy_r) in enumerate(zip(cos_t, sin_t, strict=True)):
        tx = float("inf")
        if dx_r > 1e-12:
            tx = (cx + hx - ox) / dx_r
        elif dx_r < -1e-12:
            tx = (cx - hx - ox) / dx_r
        ty = float("inf")
        if dy_r > 1e-12:
            ty = (cy + hy - oy) / dy_r
        elif dy_r < -1e-12:
            ty = (cy - hy - oy) / dy_r
        dist = min(tx, ty)
        outer_xy[idx, 0] = ox + dist * dx_r
        outer_xy[idx, 1] = oy + dist * dy_r

    inner_xy = np.column_stack((ox + hole_radius * cos_t, oy + hole_radius * sin_t))
    return _build_extruded_annulus_mesh(outer_xy, inner_xy, cz - hz, cz + hz)


def _build_cylinder_with_hole_mesh(
    center: tuple[float, float, float],
    outer_radius: float,
    height_z: float,
    hole_xy: tuple[float, float],
    hole_radius: float,
    n_radial: int = 64,
) -> trimesh.Trimesh:
    cx, cy, cz = center
    ox, oy = hole_xy
    hz = 0.5 * height_z

    thetas = np.linspace(0.0, 2.0 * math.pi, n_radial, endpoint=False)
    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)

    # Intersect rays from (ox, oy) with outer circle centered at (cx, cy) of radius outer_radius.
    rel_x = ox - cx
    rel_y = oy - cy
    b_coef = 2.0 * (rel_x * cos_t + rel_y * sin_t)
    c_coef = rel_x * rel_x + rel_y * rel_y - outer_radius * outer_radius
    disc = np.maximum(b_coef * b_coef - 4.0 * c_coef, 0.0)
    t_out = 0.5 * (-b_coef + np.sqrt(disc))

    outer_xy = np.column_stack((ox + t_out * cos_t, oy + t_out * sin_t))
    inner_xy = np.column_stack((ox + hole_radius * cos_t, oy + hole_radius * sin_t))
    return _build_extruded_annulus_mesh(outer_xy, inner_xy, cz - hz, cz + hz)


def _half_voxel_aligned_extent(n_dim: int, spacing: float, target_frac: float) -> float:
    """Choose a physical extent whose +/- faces land on half-voxel ISO50 boundaries."""
    n_vox = max(2, min(n_dim - 2, round(target_frac * n_dim)))
    if (n_vox % 2) != (n_dim % 2):
        n_vox = n_vox - 1 if n_vox > 3 else n_vox + 1
    return float(n_vox * spacing)


def _build_nominal_part(
    part_type: str,
    shape: tuple[int, int, int],
    spacing_mm: tuple[float, float, float],
    z_grid: np.ndarray,
    y_grid: np.ndarray,
    x_grid: np.ndarray,
    center: tuple[float, float, float],
    phys_size: tuple[float, float, float],
    mu_nominal: float,
) -> tuple[np.ndarray, trimesh.Trimesh]:
    """Construct geometrically matched `(nominal_volume, nominal_mesh)` for the requested primitive.

    Uses analytical signed-distance partial-volume occupancy (`clip(0.5 - sdf / min_sp, 0, 1)`) so
    half-voxel-aligned flat faces remain sharp while curved cylindrical walls have realistic
    sub-voxel partial-volume transitions matching CT acquisition physics.
    """
    num_z, height, width = shape
    dz, dy, dx = spacing_mm
    min_sp = min(dx, dy, dz)
    cx, cy, cz = center
    lx, ly, _lz = phys_size

    ex = _half_voxel_aligned_extent(width, dx, 0.64)
    ey = _half_voxel_aligned_extent(height, dy, 0.54)
    ez = _half_voxel_aligned_extent(num_z, dz, 0.68)

    if part_type == "box":
        extents = (ex, ey, ez)
        mesh = trimesh.creation.box(extents=extents)
        mesh.apply_translation(center)
        sdf = np.maximum(
            np.maximum(np.abs(x_grid - cx) - 0.5 * extents[0], np.abs(y_grid - cy) - 0.5 * extents[1]),
            np.abs(z_grid - cz) - 0.5 * extents[2],
        )
    elif part_type == "cylinder":
        radius = 0.30 * min(lx, ly)
        height_z = ez
        mesh = trimesh.creation.cylinder(radius=radius, height=height_z, sections=64)
        mesh.apply_translation(center)
        sdf_r = np.hypot(x_grid - cx, y_grid - cy) - radius
        sdf_z = np.abs(z_grid - cz) - 0.5 * height_z
        sdf = np.maximum(sdf_r, sdf_z)
    elif part_type == "box_with_hole":
        extents = (ex, ey, ez)
        hole_xy = (cx + 0.08 * extents[0], cy)
        hole_radius = 0.13 * min(lx, ly)
        mesh = _build_box_with_hole_mesh(
            center=center,
            extents=extents,
            hole_xy=hole_xy,
            hole_radius=hole_radius,
            n_radial=64,
        )
        sdf_box = np.maximum(
            np.maximum(np.abs(x_grid - cx) - 0.5 * extents[0], np.abs(y_grid - cy) - 0.5 * extents[1]),
            np.abs(z_grid - cz) - 0.5 * extents[2],
        )
        sdf_hole = hole_radius - np.hypot(x_grid - hole_xy[0], y_grid - hole_xy[1])
        sdf = np.maximum(sdf_box, sdf_hole)
    elif part_type == "cylinder_with_hole":
        outer_radius = 0.31 * min(lx, ly)
        height_z = ez
        hole_xy = (cx + 0.18 * outer_radius, cy)
        hole_radius = 0.12 * min(lx, ly)
        mesh = _build_cylinder_with_hole_mesh(
            center=center,
            outer_radius=outer_radius,
            height_z=height_z,
            hole_xy=hole_xy,
            hole_radius=hole_radius,
            n_radial=64,
        )
        sdf_outer = np.hypot(x_grid - cx, y_grid - cy) - outer_radius
        sdf_hole = hole_radius - np.hypot(x_grid - hole_xy[0], y_grid - hole_xy[1])
        sdf_z = np.abs(z_grid - cz) - 0.5 * height_z
        sdf = np.maximum(np.maximum(sdf_outer, sdf_hole), sdf_z)
    else:
        raise ValueError(
            f"Unsupported part_type {part_type!r}; expected one of "
            "('box', 'cylinder', 'box_with_hole', 'cylinder_with_hole')."
        )

    occ = np.clip(0.5 - sdf / min_sp, 0.0, 1.0).astype(np.float32)
    nominal_volume = (occ * np.float32(mu_nominal)).astype(np.float32, copy=False)
    return nominal_volume, mesh


def _far_from_existing(
    center_xyz: tuple[float, float, float],
    radius_mm: float,
    existing: Sequence[SyntheticDefect],
    pad_mm: float,
) -> bool:
    cx, cy, cz = center_xyz
    for defect in existing:
        dx = cx - defect.center_mm[0]
        dy = cy - defect.center_mm[1]
        dz = cz - defect.center_mm[2]
        min_sep = radius_mm + defect.radius_mm + pad_mm
        if (dx * dx + dy * dy + dz * dz) < (min_sep * min_sep):
            return False
    return True


def generate_synthetic_phantom(
    shape: tuple[int, int, int] = (32, 64, 64),
    spacing_mm: tuple[float, float, float] = (0.5, 0.5, 0.5),
    slice_thickness_mm: float = 0.5,
    mu_nominal: float = 1.0,
    noise_sigma: float = 0.02,
    n_pores: int = 2,
    n_inclusions: int = 1,
    n_surface: int = 1,
    part_type: str = "box_with_hole",
    seed: int = 0,
    part_id: str | None = None,
) -> SyntheticPhantom:
    """Generate a deterministic procedural synthetic phantom with known 3D defect ground truth (R-IN-6).

    Args:
        shape:              Volume grid shape `(S, H, W)`.
        spacing_mm:         Physical voxel spacing `(dz, dy, dx)` in mm.
        slice_thickness_mm: Simulated slice sensitivity profile FWHM in mm (> 0).
        mu_nominal:         Nominal material attenuation value (> 0).
        noise_sigma:        Additive zero-mean Gaussian noise standard deviation (>= 0).
        n_pores:            Number of interior spherical pores (`class_id = 0`, `mu = 0`).
        n_inclusions:       Number of interior high-density inclusions (`class_id = 1`, `mu > mu_nominal`).
        n_surface:          Number of surface bumps/dents (`class_id = 2`, `±0.2–1.0 mm`).
        part_type:          One of `"box"`, `"cylinder"`, `"box_with_hole"`, `"cylinder_with_hole"`.
        seed:               Deterministic RNG seed.
        part_id:            Optional part identifier (defaults to `f"phantom_{seed:04d}"`).

    Returns:
        `SyntheticPhantom` containing simulated `SliceStack`, defect-free `nominal_volume`,
        watertight `nominal_mesh`, per-class `gt_mask`, `gt_instance_mask`, and `defects`.
    """
    if len(shape) != 3 or any(dim < 4 for dim in shape):
        raise ValueError(f"shape must be a 3-tuple of ints >= 4, got {shape}.")
    if len(spacing_mm) != 3 or any(not math.isfinite(s) or s <= 0.0 for s in spacing_mm):
        raise ValueError(f"spacing_mm must be 3 positive finite floats, got {spacing_mm}.")
    if not math.isfinite(slice_thickness_mm) or slice_thickness_mm <= 0.0:
        raise ValueError(f"slice_thickness_mm must be finite and > 0, got {slice_thickness_mm}.")
    if not math.isfinite(mu_nominal) or mu_nominal <= 0.0:
        raise ValueError(f"mu_nominal must be finite and > 0, got {mu_nominal}.")
    if not math.isfinite(noise_sigma) or noise_sigma < 0.0:
        raise ValueError(f"noise_sigma must be finite and >= 0, got {noise_sigma}.")
    if n_pores < 0 or n_inclusions < 0 or n_surface < 0:
        raise ValueError("Defect counts (n_pores, n_inclusions, n_surface) must be >= 0.")

    num_z, height, width = int(shape[0]), int(shape[1]), int(shape[2])
    dz, dy, dx = float(spacing_mm[0]), float(spacing_mm[1]), float(spacing_mm[2])
    min_sp = min(dx, dy, dz)
    max_sp = max(dx, dy, dz)
    voxel_vol_mm3 = dx * dy * dz

    z_coords = np.arange(num_z, dtype=np.float64) * dz
    y_coords = np.arange(height, dtype=np.float64) * dy
    x_coords = np.arange(width, dtype=np.float64) * dx
    z_grid, y_grid, x_grid = np.meshgrid(z_coords, y_coords, x_coords, indexing="ij")

    phys_size = ((width - 1) * dx, (height - 1) * dy, (num_z - 1) * dz)
    center = (0.5 * phys_size[0], 0.5 * phys_size[1], 0.5 * phys_size[2])

    nominal_volume, nominal_mesh = _build_nominal_part(
        part_type=part_type,
        shape=(num_z, height, width),
        spacing_mm=(dz, dy, dx),
        z_grid=z_grid,
        y_grid=y_grid,
        x_grid=x_grid,
        center=center,
        phys_size=phys_size,
        mu_nominal=mu_nominal,
    )
    nominal_mask = nominal_volume >= (0.5 * mu_nominal)
    dist_inside_mm = distance_transform_edt(nominal_mask, sampling=(dz, dy, dx))
    max_clearance = float(np.max(dist_inside_mm))

    defect_volume = nominal_volume.copy()
    gt_mask = np.zeros((num_z, 3, height, width), dtype=np.float32)
    gt_instance_mask = np.zeros((num_z, height, width), dtype=np.int32)
    defects: list[SyntheticDefect] = []
    rng = np.random.default_rng(seed)

    def _place_interior_defect(
        kind: Literal["pore", "inclusion"],
        class_id: int,
        r_min_pref: float,
        r_max_pref: float,
        target_mu: float,
        delta_mu: float,
    ) -> None:
        r_hi = min(r_max_pref, max(0.5, 0.65 * max_clearance))
        r_lo = min(r_min_pref, r_hi)
        margin = 0.5 * min_sp

        for attempt in range(40):
            # Gradually relax radius downward if tight packing makes large radii hard to fit.
            shrink = 1.0 if attempt < 15 else max(0.5 / max(r_hi, 0.5), 1.0 - 0.03 * (attempt - 14))
            r = float(rng.uniform(r_lo, r_hi) * shrink)
            r = float(np.clip(r, 0.5, 3.0))

            candidates = np.argwhere(dist_inside_mm >= (r + margin))
            if candidates.shape[0] == 0:
                continue

            pick = candidates[int(rng.integers(0, candidates.shape[0]))]
            iz, iy, ix = int(pick[0]), int(pick[1]), int(pick[2])
            c_xyz = (float(x_coords[ix]), float(y_coords[iy]), float(z_coords[iz]))
            if not _far_from_existing(c_xyz, r, defects, pad_mm=1.25 * max_sp):
                continue

            sphere = (
                (x_grid - c_xyz[0]) ** 2 + (y_grid - c_xyz[1]) ** 2 + (z_grid - c_xyz[2]) ** 2
            ) <= (r * r)
            region = sphere & nominal_mask & (gt_instance_mask == 0)
            n_vox = int(np.sum(region))
            if n_vox < 1:
                continue

            inst_id = len(defects) + 1
            defect_volume[region] = np.float32(target_mu)
            gt_mask[:, class_id][region] = np.float32(1.0)
            gt_instance_mask[region] = inst_id
            defects.append(
                SyntheticDefect(
                    kind=kind,
                    class_id=class_id,
                    center_mm=c_xyz,
                    radius_mm=r,
                    volume_true_mm3=float(n_vox * voxel_vol_mm3),
                    delta_mu=float(delta_mu),
                )
            )
            return

    # 1. Inject interior spherical pores (r = 0.5–3 mm, mu = 0; favor r >= 1 mm for T-9).
    for _ in range(n_pores):
        _place_interior_defect(
            kind="pore",
            class_id=CLASS_ID_PORE,
            r_min_pref=max(1.0, 2.0 * min_sp),
            r_max_pref=min(3.0, max(1.5, 0.55 * max_clearance)),
            target_mu=0.0,
            delta_mu=-mu_nominal,
        )

    # 2. Inject interior high-attenuation inclusions (mu > mu_nominal).
    for _ in range(n_inclusions):
        d_mu = float(rng.uniform(0.5, 1.0) * mu_nominal)
        _place_interior_defect(
            kind="inclusion",
            class_id=CLASS_ID_INCLUSION,
            r_min_pref=max(0.8, 1.6 * min_sp),
            r_max_pref=min(2.5, max(1.3, 0.5 * max_clearance)),
            target_mu=mu_nominal + d_mu,
            delta_mu=d_mu,
        )

    # 3. Inject outer-surface bumps and dents (±0.2–1.0 mm protrusion/indentation).
    if n_surface > 0:
        eroded = binary_erosion(nominal_mask)
        surface_mask = nominal_mask & (~eroded)
        # Stay safely inside the volume bounds so bumps are not clipped at FOV borders.
        border_z = min(2, max(1, num_z // 8))
        border_y = min(3, max(1, height // 8))
        border_x = min(3, max(1, width // 8))
        fov_ok = np.zeros_like(surface_mask)
        fov_ok[border_z : num_z - border_z, border_y : height - border_y, border_x : width - border_x] = True
        surface_candidates = np.argwhere(surface_mask & fov_ok)

        for _ in range(n_surface):
            if surface_candidates.shape[0] == 0:
                break
            for _attempt in range(50):
                pick = surface_candidates[int(rng.integers(0, surface_candidates.shape[0]))]
                iz, iy, ix = int(pick[0]), int(pick[1]), int(pick[2])
                c_xyz = (float(x_coords[ix]), float(y_coords[iy]), float(z_coords[iz]))

                r_surf = float(rng.uniform(max(0.55, 1.1 * min_sp), 1.0))
                if not _far_from_existing(c_xyz, r_surf, defects, pad_mm=1.25 * max_sp):
                    continue

                sphere = (
                    (x_grid - c_xyz[0]) ** 2 + (y_grid - c_xyz[1]) ** 2 + (z_grid - c_xyz[2]) ** 2
                ) <= (r_surf * r_surf)

                is_bump = bool(rng.integers(0, 2) == 0)
                if is_bump:
                    region = sphere & (~nominal_mask) & (gt_instance_mask == 0)
                    target_mu = mu_nominal
                    d_mu = mu_nominal
                    kind_surf: DefectKind = "bump"
                else:
                    region = sphere & nominal_mask & (gt_instance_mask == 0)
                    target_mu = 0.0
                    d_mu = -mu_nominal
                    kind_surf = "dent"

                n_vox = int(np.sum(region))
                if n_vox < 2:
                    continue

                inst_id = len(defects) + 1
                defect_volume[region] = np.float32(target_mu)
                gt_mask[:, CLASS_ID_SURFACE][region] = np.float32(1.0)
                gt_instance_mask[region] = inst_id
                defects.append(
                    SyntheticDefect(
                        kind=kind_surf,
                        class_id=CLASS_ID_SURFACE,
                        center_mm=c_xyz,
                        radius_mm=r_surf,
                        volume_true_mm3=float(n_vox * voxel_vol_mm3),
                        delta_mu=float(d_mu),
                    )
                )
                break

    thickness_arr = np.full((num_z,), float(slice_thickness_mm), dtype=np.float64)
    simulated = apply_ssp_blur_z(defect_volume, z_coords, thickness_arr)
    if noise_sigma > 0.0:
        noise = rng.normal(0.0, noise_sigma, size=simulated.shape).astype(np.float32)
        simulated = (simulated + noise).astype(np.float32, copy=False)

    stack = SliceStack(
        values=np.ascontiguousarray(simulated[:, None, :, :], dtype=np.float32),
        z=z_coords,
        thickness=thickness_arr,
        spacing=(dy, dx),
        valid=np.ones((num_z, height, width), dtype=np.bool_),
        part_id=part_id if part_id is not None else f"phantom_{seed:04d}",
    )

    return SyntheticPhantom(
        stack=stack,
        nominal_volume=nominal_volume,
        nominal_mesh=nominal_mesh,
        gt_mask=gt_mask,
        gt_instance_mask=gt_instance_mask,
        defects=defects,
    )


def generate_phantom_dataset(
    n_parts: int,
    seed: int = 0,
    part_types: Sequence[str] = ("box_with_hole", "cylinder", "box", "cylinder_with_hole"),
    **kwargs: Any,
) -> list[SyntheticPhantom]:
    """Generate a deterministic multi-part dataset of synthetic phantoms (R-IN-6, R-TR-5)."""
    if n_parts < 0:
        raise ValueError(f"n_parts must be >= 0, got {n_parts}.")
    if not part_types:
        raise ValueError("part_types must contain at least one valid part type.")

    explicit_part_type = kwargs.pop("part_type", None)
    kwargs.pop("part_id", None)

    dataset: list[SyntheticPhantom] = []
    for idx in range(n_parts):
        p_type = explicit_part_type if explicit_part_type is not None else part_types[idx % len(part_types)]
        dataset.append(
            generate_synthetic_phantom(
                part_type=p_type,
                seed=seed + idx,
                part_id=f"part{idx:03d}",
                **kwargs,
            )
        )
    return dataset


__all__ = [
    "CLASS_ID_INCLUSION",
    "CLASS_ID_PORE",
    "CLASS_ID_SURFACE",
    "CLASS_NAMES",
    "DefectKind",
    "SyntheticDefect",
    "SyntheticPhantom",
    "generate_phantom_dataset",
    "generate_synthetic_phantom",
]
