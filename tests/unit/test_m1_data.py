from __future__ import annotations

import math
from dataclasses import fields

import numpy as np
import pytest
import torch
import trimesh
from scipy.spatial.transform import Rotation

from twotower.data.intensity import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    apply_window_map,
    iter_slice_batches,
    pad_to_bucket,
    select_size_bucket,
)
from twotower.data.path_a import load_path_a_file, load_volume_path_a
from twotower.data.path_b import load_sequence_path_b
from twotower.data.registration import register_cad_to_scan
from twotower.data.render_prior import (
    extract_self_topology_volume,
    render_matched_sections_raw,
    render_prior_views,
    voxelize_mesh_to_grid,
)
from twotower.data.schema import (
    STATUS_ACCEPT,
    STATUS_REPEAT_CAPTURE,
    VIEW_TYPE_FLAT,
    VIEW_TYPE_PROJECTION,
    VIEW_TYPE_SHELL,
    SliceStack,
)
from twotower.data.synthetic import generate_synthetic_phantom

DEFAULT_WINDOWS: list[tuple[float, float]] = [(0.5, 1.0), (1.0, 0.5), (1.2, 1.0)]


def test_t1_path_a_and_path_b_schema_round_trip(tmp_path) -> None:
    """T-1: Path A and Path B emit identical SliceStack fields/dtypes; Path B resamples and checks monotonicity."""
    rng = np.random.default_rng(7)
    vol = rng.uniform(0.0, 1.5, size=(12, 24, 28)).astype(np.float32)

    stack_a = load_volume_path_a(
        volume=vol,
        spacing_mm=(0.5, 0.4, 0.3),
        slice_thickness_mm=0.5,
        axis=0,
        z_origin_mm=1.0,
        part_id="part_t1",
    )

    # Also verify file round-trip for Path A (.npz)
    npz_path = tmp_path / "part_t1.npz"
    np.savez(
        npz_path,
        volume=vol,
        spacing_mm=np.array([0.5, 0.4, 0.3], dtype=np.float64),
        slice_thickness_mm=0.5,
        z_origin_mm=1.0,
        part_id="part_t1",
    )
    stack_a_file = load_path_a_file(npz_path)
    assert np.array_equal(stack_a_file.values, stack_a.values)
    assert np.allclose(stack_a_file.z, stack_a.z)

    # Path B with variable sweep velocity (non-uniform positions from 1.0 mm to 6.5 mm)
    raw_positions = np.array(
        [1.0, 1.15, 1.4, 1.9, 2.6, 3.0, 3.1, 3.85, 4.7, 5.2, 5.95, 6.5],
        dtype=np.float64,
    )
    # Construct a linear-in-z ramp so linear resampling should reproduce exact physical values
    slope = 0.25
    intercept = 0.1
    ramp_frames = (slope * raw_positions[:, None, None] + intercept) * np.ones((1, 24, 28), dtype=np.float64)
    stack_b = load_sequence_path_b(
        frames=ramp_frames.astype(np.float32),
        positions_mm=raw_positions,
        spacing_mm=(0.4, 0.3),
        slice_thickness_mm=0.5,
        resample_mm=0.5,
        max_backtrack_mm=0.05,
        part_id="part_t1",
    )

    # Identical dataclass fields and dtypes across Path A and Path B (R-DT-2)
    assert type(stack_a) is SliceStack
    assert type(stack_b) is SliceStack
    assert [f.name for f in fields(stack_a)] == [f.name for f in fields(stack_b)]
    assert stack_a.values.dtype == stack_b.values.dtype == np.float32
    assert stack_a.z.dtype == stack_b.z.dtype == np.float64
    assert stack_a.thickness.dtype == stack_b.thickness.dtype == np.float64
    assert stack_a.valid.dtype == stack_b.valid.dtype == np.bool_
    assert stack_a.spacing == stack_b.spacing == (0.4, 0.3)
    assert stack_a.values.shape == stack_b.values.shape == (12, 1, 24, 28)

    # Resampled z-grid is uniform with step 0.5 mm and reconstructs the linear ramp accurately
    assert np.allclose(np.diff(stack_b.z), 0.5, atol=1e-9)
    expected_vals = (slope * stack_b.z + intercept).astype(np.float32)[:, None, None, None]
    assert np.allclose(stack_b.values, expected_vals, atol=1e-5)


def test_t1_path_b_monotonicity_rejects_reversal_and_supports_6dof() -> None:
    """T-1: Path B rejects reversed 1D displacements and reversed 6-DoF pose sweeps."""
    frames = np.ones((6, 16, 16), dtype=np.float32)

    # Reversed 1D sequence must raise ValueError
    reversed_pos = np.array([5.0, 4.0, 3.0, 2.0, 1.0, 0.0], dtype=np.float64)
    with pytest.raises(ValueError, match="Non-monotonic"):
        load_sequence_path_b(
            frames=frames,
            positions_mm=reversed_pos,
            spacing_mm=(0.5, 0.5),
            slice_thickness_mm=0.5,
            resample_mm=0.5,
            max_backtrack_mm=0.05,
        )

    # Local backtrack exceeding max_backtrack_mm must raise ValueError
    backtrack_pos = np.array([0.0, 0.5, 1.0, 0.8, 1.5, 2.0], dtype=np.float64)
    with pytest.raises(ValueError, match="Non-monotonic"):
        load_sequence_path_b(
            frames=frames,
            positions_mm=backtrack_pos,
            spacing_mm=(0.5, 0.5),
            slice_thickness_mm=0.5,
            resample_mm=0.5,
            max_backtrack_mm=0.05,
        )

    # Small encoder jitter within max_backtrack_mm is accepted
    jitter_pos = np.array([0.0, 0.5, 0.48, 1.0, 1.5, 2.0], dtype=np.float64)
    stack_jitter = load_sequence_path_b(
        frames=frames,
        positions_mm=jitter_pos,
        spacing_mm=(0.5, 0.5),
        slice_thickness_mm=0.5,
        resample_mm=0.5,
        max_backtrack_mm=0.05,
    )
    assert np.allclose(np.diff(stack_jitter.z), 0.5, atol=1e-9)

    # 6-DoF SE(3) pose sequence: forward passes, reversed raises ValueError
    poses_fwd = np.broadcast_to(np.eye(4, dtype=np.float64), (6, 4, 4)).copy()
    poses_fwd[:, 2, 3] = np.array([0.0, 0.3, 0.8, 1.1, 1.7, 2.5], dtype=np.float64)
    stack_pose = load_sequence_path_b(
        frames=frames,
        positions_mm=poses_fwd,
        spacing_mm=(0.5, 0.5),
        slice_thickness_mm=0.5,
        resample_mm=0.5,
        max_backtrack_mm=0.05,
    )
    assert np.allclose(stack_pose.z, np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5]))

    poses_rev = poses_fwd[::-1].copy()
    with pytest.raises(ValueError, match="Non-monotonic"):
        load_sequence_path_b(
            frames=frames,
            positions_mm=poses_rev,
            spacing_mm=(0.5, 0.5),
            slice_thickness_mm=0.5,
            resample_mm=0.5,
            max_backtrack_mm=0.05,
        )


def test_intensity_window_map_bucketing_and_microbatch_padding() -> None:
    """R-DT-3 & R-DT-4: 3-window clipping + ImageNet normalization, size-bucket padding, and micro-batches."""
    raw_np = np.array(
        [[[[-1.0, 0.0, 0.5, 1.0, 2.5]]]],
        dtype=np.float32,
    )  # [1, 1, 1, 5]

    clipped_np = apply_window_map(raw_np, DEFAULT_WINDOWS, normalize_imagenet=False)
    assert clipped_np.shape == (1, 3, 1, 5)
    assert clipped_np.dtype == np.float32
    assert float(clipped_np.min()) >= 0.0
    assert float(clipped_np.max()) <= 1.0

    # Verify exact analytical windowing formula ch_c = clip((v - c_c + w_c/2) / w_c, 0, 1)
    for ch_idx, (c_c, w_c) in enumerate(DEFAULT_WINDOWS):
        expected_ch = np.clip((raw_np[:, 0] - c_c + 0.5 * w_c) / w_c, 0.0, 1.0)
        assert np.allclose(clipped_np[:, ch_idx], expected_ch, atol=1e-6)

    normed_np = apply_window_map(raw_np, DEFAULT_WINDOWS, normalize_imagenet=True)
    normed_pt = apply_window_map(torch.from_numpy(raw_np), DEFAULT_WINDOWS, normalize_imagenet=True)
    assert normed_pt.dtype == torch.float32
    assert np.allclose(normed_np, normed_pt.numpy(), atol=1e-6)

    for ch_idx in range(3):
        expected_norm = (clipped_np[:, ch_idx] - IMAGENET_MEAN[ch_idx]) / IMAGENET_STD[ch_idx]
        assert np.allclose(normed_np[:, ch_idx], expected_norm, atol=1e-6)

    # Size-bucket selection and zero-padding (R-DT-3)
    assert select_size_bucket(400, 300, buckets=[512, 1024, 2048], patch_size=16) == 512
    assert select_size_bucket(513, 200, buckets=[512, 1024, 2048], patch_size=16) == 1024
    assert select_size_bucket(400, 300, buckets=[518, 1036, 2072], patch_size=14) == 518

    img = torch.ones((5, 3, 45, 50), dtype=torch.float32)
    padded_img, padded_valid, orig_hw = pad_to_bucket(img, valid=None, buckets=[64, 128], patch_size=16)
    assert orig_hw == (45, 50)
    assert padded_img.shape == (5, 3, 64, 64)
    assert padded_valid.shape == (5, 64, 64)
    assert padded_valid.dtype == torch.bool
    assert padded_valid[:, :45, :50].all()
    assert not padded_valid[:, 45:, :].any()
    assert not padded_valid[:, :, 50:].any()
    assert (padded_img[:, :, 45:, :] == 0.0).all()
    assert (padded_img[:, :, :, 50:] == 0.0).all()

    # Fixed-size micro-batch padding (D-3, R-DT-3)
    batches = list(iter_slice_batches(padded_img, padded_valid, slice_batch=4))
    assert len(batches) == 2

    b0_img, b0_valid, b0_real = batches[0]
    assert b0_img.shape == (4, 3, 64, 64)
    assert b0_valid.shape == (4, 64, 64)
    assert b0_real == 4
    assert b0_valid[:, :45, :50].all()

    b1_img, b1_valid, b1_real = batches[1]
    assert b1_img.shape == (4, 3, 64, 64)
    assert b1_valid.shape == (4, 64, 64)
    assert b1_real == 1
    assert b1_valid[0, :45, :50].all()
    assert not b1_valid[1:].any()
    assert (b1_img[1:] == 0.0).all()


def test_t6_renderer_slice_profile_and_prior_views() -> None:
    """T-6: Rendered matched sections of a synthetic phantom correlate at Pearson r >= 0.95 with live slices."""
    phantom = generate_synthetic_phantom(
        shape=(24, 48, 48),
        spacing_mm=(0.5, 0.5, 0.5),
        slice_thickness_mm=1.0,
        mu_nominal=1.0,
        noise_sigma=0.01,
        n_pores=1,
        n_inclusions=0,
        n_surface=0,
        part_type="box_with_hole",
        seed=0,
    )

    prior_vol = voxelize_mesh_to_grid(phantom.nominal_mesh, phantom.stack, mu_nominal=1.0)
    matched_raw = render_matched_sections_raw(prior_vol, phantom.stack)
    assert matched_raw.shape == phantom.stack.values.shape
    assert matched_raw.dtype == np.float32

    pearson_r = float(np.corrcoef(phantom.stack.values.ravel(), matched_raw.ravel())[0, 1])
    assert pearson_r >= 0.95, f"T-6 failed: Pearson r={pearson_r:.4f} < 0.95"

    # Also verify full prior view rendering (3 tri-planar flats + N rotated projections / shells)
    view_set_proj, matched_mapped = render_prior_views(
        prior_volume=prior_vol,
        stack=phantom.stack,
        windows=DEFAULT_WINDOWS,
        n_views=4,
        view_kind="projection",
        h1=64,
        include_matched_sections=True,
    )
    assert view_set_proj.images.shape == (7, 3, 64, 64)
    assert view_set_proj.alpha.shape == (7, 64, 64)
    assert view_set_proj.geom.shape == (7, 4)
    assert matched_mapped is not None and matched_mapped.shape == (24, 3, 48, 48)
    assert np.all(view_set_proj.geom[:3, 2] == VIEW_TYPE_FLAT)
    assert np.all(view_set_proj.geom[3:, 2] == VIEW_TYPE_PROJECTION)
    assert np.all(np.isnan(view_set_proj.geom[3:, 1]))
    assert np.allclose(np.diff(view_set_proj.geom[3:, 0]), math.pi / 4.0, atol=1e-6)

    view_set_shell, matched_none = render_prior_views(
        prior_volume=prior_vol,
        stack=phantom.stack,
        windows=DEFAULT_WINDOWS,
        n_views=4,
        view_kind="shell",
        h1=64,
        include_matched_sections=False,
    )
    assert matched_none is None
    assert view_set_shell.images.shape == (7, 3, 64, 64)
    assert np.all(view_set_shell.geom[3:, 2] == VIEW_TYPE_SHELL)
    assert np.allclose(np.diff(view_set_shell.geom[3:, 0]), (2.0 * math.pi) / 4.0, atol=1e-6)


def test_registration_accept_and_repeat_capture_triggers() -> None:
    """R-IN-3: CAD-to-scan registration accepts aligned phantom and flags repeat_capture on mismatch."""
    phantom = generate_synthetic_phantom(
        shape=(24, 48, 48),
        spacing_mm=(0.5, 0.5, 0.5),
        slice_thickness_mm=0.5,
        mu_nominal=1.0,
        noise_sigma=0.01,
        n_pores=1,
        n_inclusions=0,
        n_surface=0,
        part_type="box_with_hole",
        seed=1,
    )

    # Apply a known rigid SE(3) perturbation to the CAD mesh before registering back to the scan
    perturbed_cad = phantom.nominal_mesh.copy()
    t_perturb = np.eye(4, dtype=np.float64)
    t_perturb[:3, :3] = Rotation.from_euler("xyz", [12.0, -8.0, 18.0], degrees=True).as_matrix()
    t_perturb[:3, 3] = np.array([3.5, -2.0, 1.5], dtype=np.float64)
    perturbed_cad.apply_transform(t_perturb)

    reg_ok = register_cad_to_scan(
        cad_mesh=perturbed_cad,
        stack=phantom.stack,
        max_icp_rms_mm=0.1,
        max_icp_iters=30,
        sample_points=1000,
    )
    assert reg_ok.status == STATUS_ACCEPT
    assert reg_ok.reason == ""
    assert reg_ok.rms_mm < 0.1
    assert reg_ok.transform.shape == (4, 4)

    # Trigger 1: badly mismatched CAD geometry (wrong part dimensions)
    wrong_cad = trimesh.creation.box(extents=(30.0, 5.0, 4.0))
    reg_mismatch = register_cad_to_scan(
        cad_mesh=wrong_cad,
        stack=phantom.stack,
        max_icp_rms_mm=0.1,
        max_icp_iters=15,
        sample_points=500,
    )
    assert reg_mismatch.status == STATUS_REPEAT_CAPTURE
    assert reg_mismatch.reason == "registration residual too high"
    assert reg_mismatch.rms_mm > 0.1

    # Trigger 2: impossibly tight RMS threshold on valid part
    reg_tight = register_cad_to_scan(
        cad_mesh=phantom.nominal_mesh,
        stack=phantom.stack,
        max_icp_rms_mm=1e-6,
        max_icp_iters=10,
        sample_points=500,
    )
    assert reg_tight.status == STATUS_REPEAT_CAPTURE
    assert reg_tight.reason == "registration residual too high"


def test_self_topology_fills_internal_pores_and_keeps_largest_component() -> None:
    """R-IN-5: Self-Topology outer envelope fills interior pores and discards disconnected stray islands."""
    vol = np.zeros((20, 40, 40), dtype=np.float32)

    # Main solid part block
    vol[4:16, 8:32, 8:32] = 1.0
    # Internal enclosed pore (must be filled by outer envelope)
    pore_slice = (slice(8, 12), slice(17, 23), slice(17, 23))
    vol[pore_slice] = 0.0
    # Disconnected small stray artifact outside the part (must be discarded)
    island_slice = (slice(1, 3), slice(1, 4), slice(1, 4))
    vol[island_slice] = 1.0

    stack = load_volume_path_a(
        volume=vol,
        spacing_mm=(0.5, 0.5, 0.5),
        slice_thickness_mm=0.5,
        part_id="self_topo_part",
    )
    envelope = extract_self_topology_volume(stack, mu_nominal=1.0)
    assert envelope.shape == (20, 40, 40)
    assert envelope.dtype == np.float32

    # Internal pore is completely filled
    assert np.all(envelope[pore_slice] == 1.0)
    # Main outer block is preserved
    assert np.all(envelope[4:16, 8:32, 8:32] == 1.0)
    # Disconnected stray island is removed
    assert np.all(envelope[island_slice] == 0.0)
