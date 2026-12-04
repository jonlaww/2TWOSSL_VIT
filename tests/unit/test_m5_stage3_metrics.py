from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch
from scipy.ndimage import gaussian_filter
from torch import nn

from twotower.config import Stage3Config
from twotower.data.schema import (
    ROI,
    STATUS_ACCEPT,
    STATUS_COLLECT_DIFFERENT_DATA,
    STATUS_REPEAT_CAPTURE,
    MeasurementRecord,
    SliceStack,
)
from twotower.data.synthetic import generate_synthetic_phantom
from twotower.metrics.detection import patch_auroc, recall_at_fpr
from twotower.metrics.metrology import (
    evaluate_volume_uncertainty_coverage,
    in_plane_and_through_plane_errors,
)
from twotower.metrics.segmentation import compute_patch_soft_targets, dice_score, iou_score
from twotower.model.refiner import Stride1CNNRefiner, build_refiner_crop
from twotower.pipeline.stage3_metrology import (
    compute_principal_axes,
    compute_surface_area_mm2,
    compute_volume_and_uncertainty,
    contour_perimeter,
    determine_status,
    reciprocal_edge_matching,
    refine_and_measure_roi,
    shoelace_area,
)


def _make_sphere_case(
    *,
    seed: int = 7,
    noise_sigma: float = 0.015,
) -> tuple[ROI, SliceStack, np.ndarray, np.ndarray, object, float]:
    """Generate a single-pore synthetic phantom and matching blurred probability maps."""
    ph = generate_synthetic_phantom(
        shape=(24, 48, 48),
        spacing_mm=(0.5, 0.5, 0.5),
        slice_thickness_mm=0.5,
        noise_sigma=noise_sigma,
        n_pores=1,
        n_inclusions=0,
        n_surface=0,
        part_type="box",
        seed=seed,
    )
    assert len(ph.defects) == 1
    defect = ph.defects[0]
    stack = ph.stack
    dy, dx = stack.spacing

    inst_mask = (ph.gt_instance_mask == 1).astype(np.float32)
    rng = np.random.default_rng(seed + 1000)
    prob_3d = gaussian_filter(inst_mask, sigma=(0.0, 0.5, 0.5))
    prob_3d = np.clip(prob_3d + rng.normal(0.0, 0.015, size=prob_3d.shape), 0.0, 1.0).astype(np.float32)

    probs = np.zeros((stack.num_slices, 3, stack.height, stack.width), dtype=np.float32)
    probs[:, 0] = prob_3d
    retrieval = np.ones((stack.num_slices, 1, stack.height, stack.width), dtype=np.float32)

    zs, ys, xs = np.nonzero(inst_mask > 0.5)
    pad_px = 4
    y0 = max(0, int(ys.min()) - pad_px)
    y1 = min(stack.height, int(ys.max()) + 1 + pad_px)
    x0 = max(0, int(xs.min()) - pad_px)
    x1 = min(stack.width, int(xs.max()) + 1 + pad_px)
    s0, s1 = int(zs.min()), int(zs.max()) + 1

    roi = ROI(
        bbox_mm=((x0 * dx, y0 * dy, float(stack.z[s0])), (x1 * dx, y1 * dy, float(stack.z[s1 - 1]))),
        slice_range=(s0, s1),
        class_id=0,
        score=0.94,
        class_name="pore",
        bbox_px=(y0, x0, y1, x1),
    )
    return roi, stack, probs, retrieval, ph.nominal_mesh, defect.volume_true_mm3


def test_refiner_architecture_and_static_bucket_crop_builder() -> None:
    """R-S3-1 & R-S3-2: Verify 6 dilated stride-1 conv blocks (1,1,2,4,1,1), 1x1 head, and crop bucketing."""
    refiner = Stride1CNNRefiner()

    convs = [m for m in refiner.backbone if isinstance(m, nn.Conv2d)]
    norms = [m for m in refiner.backbone if isinstance(m, nn.GroupNorm)]
    acts = [m for m in refiner.backbone if isinstance(m, nn.GELU)]

    assert len(convs) == 6
    assert len(norms) == 6
    assert len(acts) == 6

    expected_dilations = (1, 1, 2, 4, 1, 1)
    assert refiner.dilations == expected_dilations
    assert refiner.receptive_field == 21
    assert refiner.receptive_field > 16  # exceeds max ViT patch stride p <= 16

    for idx, (conv, norm, d) in enumerate(zip(convs, norms, expected_dilations, strict=True)):
        expected_in = 4 if idx == 0 else 32
        assert conv.in_channels == expected_in
        assert conv.out_channels == 32
        assert conv.kernel_size == (3, 3)
        assert conv.stride == (1, 1)
        assert conv.dilation == (d, d)
        assert conv.padding == (d, d)
        assert norm.num_groups == 8
        assert norm.num_channels == 32

    assert isinstance(refiner.head, nn.Conv2d)
    assert refiner.head.in_channels == 32
    assert refiner.head.out_channels == 1
    assert refiner.head.kernel_size == (1, 1)
    assert refiner.head.stride == (1, 1)

    # Forward pass preserves spatial size exactly (stride 1)
    dummy_in = torch.randn(2, 4, 64, 64, dtype=torch.float32)
    with torch.no_grad():
        logits = refiner(dummy_in)
    assert logits.shape == (2, 1, 64, 64)
    assert torch.isfinite(logits).all()

    # Static-bucket crop builder (R-S3-1, D-3)
    rng = np.random.default_rng(11)
    raw = rng.normal(1.0, 0.2, size=(200, 220)).astype(np.float32)
    raw[40:120, 50:150] = 0.0
    prob = np.zeros_like(raw)
    prob[40:120, 50:150] = 0.9
    ret = np.full_like(raw, 0.75)

    for bbox_px, expected_bucket in (
        ((10, 15, 30, 45), 64),
        ((20, 20, 90, 60), 128),
        ((10, 10, 140, 210), 256),
    ):
        padded, orig_hw = build_refiner_crop(raw, prob, ret, bbox_px=bbox_px)
        hc = bbox_px[2] - bbox_px[0]
        wc = bbox_px[3] - bbox_px[1]
        assert orig_hw == (hc, wc)
        assert padded.shape == (4, expected_bucket, expected_bucket)
        assert padded.dtype == np.float32
        # Padding outside the valid crop region is strictly zero
        assert np.all(padded[:, hc:, :] == 0.0)
        assert np.all(padded[:, :, wc:] == 0.0)
        # Channel 0 z-score normalized, channel 1 scaled in [0, 1], channels 2/3 preserved
        assert abs(float(padded[0, :hc, :wc].mean())) < 1e-4
        assert float(padded[1, :hc, :wc].min()) >= 0.0
        assert float(padded[1, :hc, :wc].max()) <= 1.0 + 1e-6
        assert np.allclose(padded[2, :hc, :wc], prob[bbox_px[0] : bbox_px[2], bbox_px[1] : bbox_px[3]])
        assert np.allclose(padded[3, :hc, :wc], ret[bbox_px[0] : bbox_px[2], bbox_px[1] : bbox_px[3]])


def test_reciprocal_edge_matching_snaps_circle_and_rejects_outliers() -> None:
    """R-S3-4: Perturbed contour snaps onto raw Canny edges with high match_fraction; outliers rejected."""
    size = 64
    cy, cx, r_true = 32.0, 32.0, 15.0
    yy, xx = np.meshgrid(np.arange(size, dtype=np.float64), np.arange(size, dtype=np.float64), indexing="ij")
    dist = np.hypot(yy - cy, xx - cx)
    # Smooth 1-px partial-volume step gives a clean sub-pixel Canny edge right at r_true.
    raw_crop = np.clip(dist - r_true + 0.5, 0.0, 1.0).astype(np.float32)

    # Sample contour at slightly perturbed radius (~0.6 px offset, inside match_radius_px=2.0).
    n_pts = 96
    angles = np.linspace(0.0, 2.0 * math.pi, n_pts, endpoint=False)
    radial_pert = 0.65 + 0.15 * np.sin(3.0 * angles)
    perturbed = np.column_stack(
        (cy + (r_true + radial_pert) * np.sin(angles), cx + (r_true + radial_pert) * np.cos(angles))
    )
    perturbed_closed = np.vstack((perturbed, perturbed[0:1]))

    snapped, match_fraction, rms_px = reciprocal_edge_matching(
        contour_px=perturbed_closed,
        raw_crop=raw_crop,
        canny_sigma=1.0,
        match_radius_px=2.0,
    )
    assert snapped.shape == perturbed_closed.shape
    assert match_fraction >= 0.85, f"Expected high match_fraction on perturbed circle, got {match_fraction:.3f}"
    assert 0.0 < rms_px <= 2.0

    # Snapped contour radii must be significantly closer to r_true than the perturbed contour.
    err_before = float(np.mean(np.abs(np.hypot(perturbed[:, 0] - cy, perturbed[:, 1] - cx) - r_true)))
    err_after = float(np.mean(np.abs(np.hypot(snapped[:-1, 0] - cy, snapped[:-1, 1] - cx) - r_true)))
    assert err_after < 0.5 * err_before

    # Inject outlier points far beyond match_radius_px = 2.0 and confirm they are NOT snapped.
    with_outliers = perturbed.copy()
    outlier_idx = np.array([0, 24, 48, 72])
    with_outliers[outlier_idx, 0] = cy + (r_true + 7.5) * np.sin(angles[outlier_idx])
    with_outliers[outlier_idx, 1] = cx + (r_true + 7.5) * np.cos(angles[outlier_idx])

    snapped_out, mf_out, _ = reciprocal_edge_matching(
        contour_px=with_outliers,
        raw_crop=raw_crop,
        canny_sigma=1.0,
        match_radius_px=2.0,
    )
    assert np.allclose(snapped_out[outlier_idx], with_outliers[outlier_idx], atol=0.0)
    assert mf_out < match_fraction

    # Contour entirely outside match_radius_px -> zero matches and contour left untouched.
    far_contour = np.column_stack(
        (cy + (r_true + 8.0) * np.sin(angles), cx + (r_true + 8.0) * np.cos(angles))
    )
    snapped_far, mf_far, rms_far = reciprocal_edge_matching(
        contour_px=far_contour,
        raw_crop=raw_crop,
        canny_sigma=1.0,
        match_radius_px=2.0,
    )
    assert mf_far == 0.0
    assert rms_far == 0.0
    assert np.allclose(snapped_far, far_contour, atol=0.0)


def test_t10_volume_uncertainty_coverage_and_anisotropic_reporting() -> None:
    """T-10: |V_pred - V_true| <= 2 * sigma_V_stat for >= 95% of >= 20 synthetic pores; report signed bias & sigma_xy/sigma_z."""
    cfg = Stage3Config(match_radius_px=2.0, min_match_fraction=0.6, canny_sigma=1.0)
    rng = np.random.default_rng(2026)

    records: list[MeasurementRecord] = []
    true_volumes: list[float] = []
    dz_expected = 0.5

    for part_idx in range(8):
        phantom = generate_synthetic_phantom(
            shape=(32, 64, 64),
            spacing_mm=(dz_expected, 0.5, 0.5),
            slice_thickness_mm=dz_expected,
            noise_sigma=0.015,
            n_pores=3,
            n_inclusions=0,
            n_surface=0,
            part_type="box",
            seed=100 + part_idx,
        )
        stack = phantom.stack
        dy, dx = stack.spacing

        for inst_id, defect in enumerate(phantom.defects, start=1):
            if defect.kind != "pore":
                continue
            inst_mask = (phantom.gt_instance_mask == inst_id).astype(np.float32)
            # Mildly blurred + noisy probability mask simulating Stage 1+3 predictions.
            prob_3d = gaussian_filter(inst_mask, sigma=(0.0, 0.6, 0.6))
            prob_3d = np.clip(
                prob_3d + rng.normal(0.0, 0.02, size=prob_3d.shape),
                0.0,
                1.0,
            ).astype(np.float32)

            probs = np.zeros((stack.num_slices, 3, stack.height, stack.width), dtype=np.float32)
            probs[:, 0] = prob_3d
            retrieval = np.ones((stack.num_slices, 1, stack.height, stack.width), dtype=np.float32)

            zs, ys, xs = np.nonzero(inst_mask > 0.5)
            pad_px = 4
            y0 = max(0, int(ys.min()) - pad_px)
            y1 = min(stack.height, int(ys.max()) + 1 + pad_px)
            x0 = max(0, int(xs.min()) - pad_px)
            x1 = min(stack.width, int(xs.max()) + 1 + pad_px)
            s0, s1 = int(zs.min()), int(zs.max()) + 1

            roi = ROI(
                bbox_mm=((x0 * dx, y0 * dy, float(stack.z[s0])), (x1 * dx, y1 * dy, float(stack.z[s1 - 1]))),
                slice_range=(s0, s1),
                class_id=0,
                score=0.95,
                class_name="pore",
                bbox_px=(y0, x0, y1, x1),
            )
            rec = refine_and_measure_roi(
                roi=roi,
                stack=stack,
                probs=probs,
                retrieval=retrieval,
                refiner=None,
                cfg=cfg,
                mode="nominal",
                provenance={"backend": "cpu", "dtype": "float32"},
                use_refiner_model=False,
                target_id=f"part{part_idx:03d}_roi{inst_id:03d}",
            )
            records.append(rec)
            true_volumes.append(defect.volume_true_mm3)

    assert len(records) >= 20, f"T-10 requires >= 20 targets, got {len(records)}"

    coverage = evaluate_volume_uncertainty_coverage(records, true_volumes, k_sigma=2.0)
    assert "mean_signed_error_mm3" in coverage
    assert math.isfinite(coverage["mean_signed_error_mm3"])
    assert math.isfinite(coverage["rms_error_mm3"])
    assert coverage["n_targets"] == float(len(records))
    assert coverage["coverage_fraction"] >= 0.95, (
        f"T-10 failed: coverage {coverage['coverage_fraction']:.3f} < 0.95 "
        f"(mean_signed_error_mm3={coverage['mean_signed_error_mm3']:+.3f})"
    )

    accepted = 0
    for rec in records:
        assert rec.volume_mm3.value > 0.0
        assert rec.volume_mm3.sigma_sys >= rec.volume_mm3.sigma_stat
        assert rec.sigma_xy_mm >= 0.0
        assert rec.sigma_z_mm == pytest.approx(0.5 * dz_expected, abs=1e-9)
        assert rec.surface_area_mm2.value > 0.0
        assert rec.status in (STATUS_ACCEPT, STATUS_REPEAT_CAPTURE)
        if rec.status == STATUS_ACCEPT:
            accepted += 1
    assert accepted / len(records) >= 0.90


def test_t11_status_logic_every_trigger() -> None:
    """T-11: Every trigger in §7.7 produces the exact expected status and reason."""
    roi_ok = ROI(
        bbox_mm=((2.0, 2.0, 1.0), (8.0, 8.0, 5.0)),
        slice_range=(2, 10),
        class_id=0,
        score=0.92,
        class_name="pore",
    )

    # 1. accept when all checks pass
    status, reason = determine_status(
        roi_ok,
        mode="nominal",
        match_fraction=0.85,
        min_match_fraction=0.6,
        icp_rms_mm=0.04,
        max_icp_rms_mm=0.1,
        noise_sigma=0.02,
        max_noise_sigma=0.05,
        request_outer_surface_delta=True,
        outside_fov=False,
    )
    assert status == STATUS_ACCEPT
    assert reason == ""

    # 2. repeat_capture: match_fraction < min_match_fraction
    status, reason = determine_status(
        roi_ok,
        mode="nominal",
        match_fraction=0.42,
        min_match_fraction=0.6,
    )
    assert status == STATUS_REPEAT_CAPTURE
    assert "match_fraction" in reason

    # 3. repeat_capture: ICP residual > max_icp_rms_mm
    status, reason = determine_status(
        roi_ok,
        mode="nominal",
        match_fraction=0.85,
        min_match_fraction=0.6,
        icp_rms_mm=0.18,
        max_icp_rms_mm=0.1,
    )
    assert status == STATUS_REPEAT_CAPTURE
    assert "registration residual" in reason

    # 4. repeat_capture: noise sigma > max_noise_sigma
    status, reason = determine_status(
        roi_ok,
        mode="nominal",
        match_fraction=0.85,
        min_match_fraction=0.6,
        noise_sigma=0.12,
        max_noise_sigma=0.05,
    )
    assert status == STATUS_REPEAT_CAPTURE
    assert "noise sigma" in reason

    # 5. collect_different_data: target thinner than slice thickness
    roi_thin = ROI(
        bbox_mm=((2.0, 2.0, 1.0), (2.4, 2.4, 1.5)),
        slice_range=(2, 3),
        class_id=0,
        score=0.85,
        class_name="pore",
        status=STATUS_COLLECT_DIFFERENT_DATA,
        reason="target thinner than slice; thinner slices needed",
    )
    status, reason = determine_status(
        roi_thin,
        mode="nominal",
        match_fraction=0.90,
        min_match_fraction=0.6,
    )
    assert status == STATUS_COLLECT_DIFFERENT_DATA
    assert "thinner than slice" in reason

    # 6. collect_different_data: outer-surface delta requested in Self-Topology Mode
    status, reason = determine_status(
        roi_ok,
        mode="self",
        match_fraction=0.90,
        min_match_fraction=0.6,
        request_outer_surface_delta=True,
    )
    assert status == STATUS_COLLECT_DIFFERENT_DATA
    assert "Self-Topology" in reason

    # 7. collect_different_data: target outside scanned FOV
    status, reason = determine_status(
        roi_ok,
        mode="nominal",
        match_fraction=0.90,
        min_match_fraction=0.6,
        outside_fov=True,
    )
    assert status == STATUS_COLLECT_DIFFERENT_DATA
    assert "field of view" in reason

    # 8. Priority: collect_different_data takes precedence over repeat_capture
    status, _ = determine_status(
        roi_thin,
        mode="self",
        match_fraction=0.1,
        min_match_fraction=0.6,
        icp_rms_mm=0.5,
        max_icp_rms_mm=0.1,
        request_outer_surface_delta=True,
    )
    assert status == STATUS_COLLECT_DIFFERENT_DATA


def test_t11_status_triggers_end_to_end_in_refine_and_measure_roi() -> None:
    """T-11 end-to-end: verify status triggers propagate through refine_and_measure_roi."""
    roi, stack, probs, retrieval, nominal_mesh, _ = _make_sphere_case(seed=17)
    cfg = Stage3Config(match_radius_px=2.0, min_match_fraction=0.6, canny_sigma=1.0)
    prov = {"backend": "cpu", "dtype": "float32"}

    # Accept case
    rec_ok = refine_and_measure_roi(
        roi=roi,
        stack=stack,
        probs=probs,
        retrieval=retrieval,
        refiner=None,
        cfg=cfg,
        mode="nominal",
        provenance=prov,
        nominal_mesh=nominal_mesh,
        icp_rms_mm=0.03,
        max_icp_rms_mm=0.1,
        noise_sigma=0.015,
        max_noise_sigma=0.05,
        use_refiner_model=False,
    )
    assert rec_ok.status == STATUS_ACCEPT
    assert rec_ok.reason == ""
    assert rec_ok.delta_to_nominal_mm is not None

    # Low match_fraction -> repeat_capture (raise min_match_fraction above observed match_fraction)
    cfg_strict = Stage3Config(match_radius_px=2.0, min_match_fraction=1.0, canny_sigma=1.0)
    flat_stack = SliceStack(
        values=np.zeros_like(stack.values),
        z=stack.z,
        thickness=stack.thickness,
        spacing=stack.spacing,
        valid=stack.valid,
        part_id="flat_zero",
    )
    rec_low_mf = refine_and_measure_roi(
        roi=roi,
        stack=flat_stack,
        probs=probs,
        retrieval=retrieval,
        refiner=None,
        cfg=cfg_strict,
        mode="nominal",
        provenance=prov,
        use_refiner_model=False,
    )
    assert rec_low_mf.match_fraction == 0.0
    assert rec_low_mf.status == STATUS_REPEAT_CAPTURE
    assert "match_fraction" in rec_low_mf.reason

    # High ICP residual -> repeat_capture
    rec_icp = refine_and_measure_roi(
        roi=roi,
        stack=stack,
        probs=probs,
        retrieval=retrieval,
        refiner=None,
        cfg=cfg,
        mode="nominal",
        provenance=prov,
        icp_rms_mm=0.25,
        max_icp_rms_mm=0.1,
        use_refiner_model=False,
    )
    assert rec_icp.status == STATUS_REPEAT_CAPTURE
    assert "registration residual" in rec_icp.reason

    # High noise sigma -> repeat_capture
    rec_noise = refine_and_measure_roi(
        roi=roi,
        stack=stack,
        probs=probs,
        retrieval=retrieval,
        refiner=None,
        cfg=cfg,
        mode="nominal",
        provenance=prov,
        noise_sigma=0.15,
        max_noise_sigma=0.05,
        use_refiner_model=False,
    )
    assert rec_noise.status == STATUS_REPEAT_CAPTURE
    assert "noise sigma" in rec_noise.reason

    # Outer-surface delta requested in Self-Topology Mode -> collect_different_data & delta is None
    rec_self_delta = refine_and_measure_roi(
        roi=roi,
        stack=stack,
        probs=probs,
        retrieval=retrieval,
        refiner=None,
        cfg=cfg,
        mode="self",
        provenance=prov,
        nominal_mesh=nominal_mesh,
        request_outer_surface_delta=True,
        use_refiner_model=False,
    )
    assert rec_self_delta.status == STATUS_COLLECT_DIFFERENT_DATA
    assert rec_self_delta.delta_to_nominal_mm is None

    # ROI outside scanned FOV -> auto-detected collect_different_data
    roi_oob = ROI(
        bbox_mm=((100.0, 100.0, 100.0), (110.0, 110.0, 110.0)),
        slice_range=(0, 2),
        class_id=0,
        score=0.9,
        class_name="pore",
    )
    rec_oob = refine_and_measure_roi(
        roi=roi_oob,
        stack=stack,
        probs=probs,
        retrieval=retrieval,
        refiner=None,
        cfg=cfg,
        mode="nominal",
        provenance=prov,
        use_refiner_model=False,
    )
    assert rec_oob.status == STATUS_COLLECT_DIFFERENT_DATA
    assert "field of view" in rec_oob.reason

    # Also smoke-test running with use_refiner_model=True (untrained refiner forward path).
    refiner = Stride1CNNRefiner()
    rec_with_refiner = refine_and_measure_roi(
        roi=roi,
        stack=stack,
        probs=probs,
        retrieval=retrieval,
        refiner=refiner,
        device="cpu",
        dtype=torch.float32,
        cfg=cfg,
        mode="nominal",
        provenance=prov,
        use_refiner_model=True,
    )
    assert isinstance(rec_with_refiner, MeasurementRecord)


def test_measurement_record_json_roundtrip_matches_section_7_7_schema() -> None:
    """§7.7 schema: JSON serialization uses 'class' alias and round-trips cleanly."""
    roi, stack, probs, retrieval, nominal_mesh, _ = _make_sphere_case(seed=23)
    cfg = Stage3Config(match_radius_px=2.0, min_match_fraction=0.6, canny_sigma=1.0)
    provenance = {
        "backend": "cpu",
        "dtype": "float32",
        "backbone": "vit_small_patch16_dinov3",
        "license": "DINOv3-License",
        "weights_sha256": "none",
        "config_sha256": "abc123",
        "code_version": "0.1.0",
    }
    record = refine_and_measure_roi(
        roi=roi,
        stack=stack,
        probs=probs,
        retrieval=retrieval,
        refiner=None,
        cfg=cfg,
        mode="nominal",
        provenance=provenance,
        nominal_mesh=nominal_mesh,
        target_id="part042_roi003",
        use_refiner_model=False,
    )

    json_str = record.to_json()
    parsed = json.loads(json_str)

    expected_keys = {
        "target_id",
        "class",
        "score",
        "mode",
        "roi_bbox_mm",
        "volume_mm3",
        "surface_area_mm2",
        "principal_axes",
        "delta_to_nominal_mm",
        "sigma_xy_mm",
        "sigma_z_mm",
        "match_fraction",
        "status",
        "reason",
        "provenance",
    }
    assert set(parsed.keys()) == expected_keys
    assert "class_name" not in parsed
    assert parsed["target_id"] == "part042_roi003"
    assert parsed["class"] == "pore"
    assert set(parsed["volume_mm3"].keys()) == {"value", "sigma_stat", "sigma_sys"}
    assert set(parsed["surface_area_mm2"].keys()) == {"value", "sigma"}
    assert len(parsed["principal_axes"]) == 3
    assert all(len(row) == 3 for row in parsed["principal_axes"])
    assert parsed["delta_to_nominal_mm"] is not None
    assert set(parsed["delta_to_nominal_mm"].keys()) == {"value", "sigma"}

    restored_from_str = MeasurementRecord.model_validate_json(json_str)
    restored_from_dict = MeasurementRecord.model_validate(record.to_json_dict())
    assert restored_from_str == record
    assert restored_from_dict == record


def test_geometry_helpers_and_metrics_contracts() -> None:
    """Validate shoelace, perimeter, Cavalieri uncertainty, PCA axes, surface area, and metrics."""
    # 2x3 mm rectangle: area = 6 mm^2, perimeter = 10 mm
    rect = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 3.0], [0.0, 3.0]], dtype=np.float64)
    assert shoelace_area(rect) == pytest.approx(6.0, rel=1e-9)
    assert contour_perimeter(rect) == pytest.approx(10.0, rel=1e-9)

    vol = compute_volume_and_uncertainty([6.0, 6.0, 6.0], [10.0, 10.0, 10.0], dz_mm=0.5, sigma_xy_mm=0.05)
    assert vol.value == pytest.approx(9.0, rel=1e-9)
    expected_stat = math.sqrt(3.0 * (10.0 * 0.05 * 0.5) ** 2 + (36.0 + 36.0) * (0.25**2))
    expected_sys = 3.0 * (10.0 * 0.05 * 0.5) + (6.0 + 6.0) * 0.25
    assert vol.sigma_stat == pytest.approx(expected_stat, rel=1e-9)
    assert vol.sigma_sys == pytest.approx(expected_sys, rel=1e-9)
    assert vol.sigma_sys > vol.sigma_stat

    # Elongated mask along x-axis -> first principal axis aligns with (1, 0, 0)
    mask = np.zeros((10, 12, 24), dtype=np.bool_)
    mask[3:7, 4:8, 2:22] = True
    axes = np.asarray(compute_principal_axes(mask, spacing_mm=(0.5, 0.5), z_mm=np.arange(10) * 0.5))
    assert axes.shape == (3, 3)
    assert np.allclose(axes @ axes.T, np.eye(3), atol=1e-6)
    assert abs(float(axes[0, 0])) > 0.99

    surf = compute_surface_area_mm2(mask, spacing_mm=(0.5, 0.5), dz_mm=0.5, sigma_xy_mm=0.05)
    assert surf.value > 0.0
    assert surf.sigma > 0.0

    # §6.5 in-plane vs through-plane error reporting
    err_report = in_plane_and_through_plane_errors(
        pred_bbox_mm=((1.1, 2.0, 3.2), (5.0, 6.1, 7.0)),
        true_bbox_mm=((1.0, 2.0, 3.0), (5.0, 6.0, 7.0)),
        slice_thickness_mm=0.5,
    )
    assert err_report["in_plane_max_error_mm"] == pytest.approx(0.1, abs=1e-9)
    assert err_report["through_plane_max_error_mm"] == pytest.approx(0.2, abs=1e-9)
    assert err_report["through_plane_within_slice_thickness"] == 1.0

    # Detection and segmentation metrics sanity checks
    scores = np.array([0.95, 0.85, 0.2, 0.1], dtype=np.float64)
    targets = np.array([1, 1, 0, 0], dtype=np.int32)
    assert patch_auroc(scores, targets) == pytest.approx(1.0)
    assert recall_at_fpr(scores, targets, max_fpr=0.01) == pytest.approx(1.0)

    pred_m = np.array([[1, 1], [0, 0]], dtype=np.float32)
    true_m = np.array([[1, 0], [0, 0]], dtype=np.float32)
    assert dice_score(pred_m, true_m, eps=0.0) == pytest.approx(2.0 / 3.0)
    assert iou_score(pred_m, true_m, eps=0.0) == pytest.approx(0.5)

    soft = compute_patch_soft_targets(np.ones((1, 2, 8, 8), dtype=np.float32), patch_size=4)
    assert soft.shape == (1, 4, 2)
    assert torch.allclose(soft, torch.ones_like(soft))
