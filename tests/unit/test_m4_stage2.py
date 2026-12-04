from __future__ import annotations

import numpy as np
import pytest
import torch

from twotower.data.schema import (
    STATUS_ACCEPT,
    STATUS_COLLECT_DIFFERENT_DATA,
    SliceStack,
)
from twotower.data.synthetic import (
    CLASS_ID_PORE,
    CLASS_NAMES,
    generate_phantom_dataset,
)
from twotower.metrics.detection import evaluate_3d_roi_detection
from twotower.metrics.segmentation import compute_patch_soft_targets
from twotower.pipeline.stage2_grouping import group_3d_candidates, upsample_dense_maps


def _make_empty_stack(
    num_slices: int = 8,
    height: int = 32,
    width: int = 32,
    spacing: tuple[float, float] = (0.5, 0.5),
    dz_mm: float = 0.5,
    thickness_mm: float = 0.5,
) -> SliceStack:
    return SliceStack(
        values=np.zeros((num_slices, 1, height, width), dtype=np.float32),
        z=np.arange(num_slices, dtype=np.float64) * dz_mm,
        thickness=np.full((num_slices,), thickness_mm, dtype=np.float64),
        spacing=spacing,
        valid=np.ones((num_slices, height, width), dtype=np.bool_),
        part_id="unit_stack",
    )


def test_t9_phantom_3d_pore_detection_recall_and_fp_rate() -> None:
    """T-9: 3D pore recall >= 0.9 at <= 1.0 false positive per part for r >= 1.0 mm pores."""
    rng = np.random.default_rng(2026)
    n_parts = 8
    patch_size = 4
    phantoms = generate_phantom_dataset(
        n_parts=n_parts,
        seed=40,
        shape=(32, 80, 80),
        spacing_mm=(0.5, 0.5, 0.5),
        slice_thickness_mm=0.5,
        noise_sigma=0.02,
        n_pores=2,
        n_inclusions=1,
        n_surface=1,
    )

    total_tp = 0
    total_fp = 0
    total_gt = 0

    for phantom in phantoms:
        stack = phantom.stack
        num_slices, height, width = stack.shape
        gh, gw = height // patch_size, width // patch_size
        num_patches = gh * gw

        # Simulate a well-trained Stage 1 detector trained with soft patch coverage targets (R-TR-3):
        # patches with substantial pore coverage predict high probability; background patches stay low.
        soft_targets = compute_patch_soft_targets(phantom.gt_mask, patch_size=patch_size).numpy()  # [S, M, 3]
        calibrated_p = np.clip(soft_targets * 1.6, 0.02, 0.98)
        logits = np.log(calibrated_p / (1.0 - calibrated_p)).astype(np.float32)
        logits += rng.normal(0.0, 0.30, size=logits.shape).astype(np.float32)

        # Inject isolated single-slice false-positive spikes on pore background patches.
        # Each patch is 4 px = 2.0 mm >= 0.5 mm slice thickness, so min_slices=2 must reject them.
        bg_pore_patches = soft_targets[:, :, CLASS_ID_PORE] == 0.0
        for spike_slice in range(2, num_slices - 2, 5):
            # Ensure adjacent slices are also background so the spike remains strictly single-slice.
            isolated_bg = (
                bg_pore_patches[spike_slice]
                & bg_pore_patches[spike_slice - 1]
                & bg_pore_patches[spike_slice + 1]
            )
            candidates = np.flatnonzero(isolated_bg)
            if candidates.size > 0:
                pick = int(rng.choice(candidates))
                logits[spike_slice, pick, CLASS_ID_PORE] = 4.0

        retrieval_patch = np.clip(
            0.95 + rng.normal(0.0, 0.02, size=(num_slices, num_patches)),
            0.0,
            1.0,
        ).astype(np.float32)

        probs_dense, ret_dense = upsample_dense_maps(
            logits_or_probs=torch.from_numpy(logits),
            retrieval=torch.from_numpy(retrieval_patch),
            valid=stack.valid,
            grid_hw=(gh, gw),
            apply_sigmoid=True,
        )
        assert probs_dense.shape == (num_slices, 3, height, width)
        assert ret_dense.shape == (num_slices, 1, height, width)
        assert probs_dense.dtype == np.float32
        assert ret_dense.dtype == np.float32

        rois = group_3d_candidates(
            probs=probs_dense,
            retrieval=ret_dense,
            stack=stack,
            threshold=0.5,
            min_slices=2,
            margin_mm=2.0,
            retrieval_anomaly_threshold=None,
            mode="nominal",
            class_names=CLASS_NAMES,
        )

        pore_rois = [r for r in rois if r.class_id == CLASS_ID_PORE and r.status == STATUS_ACCEPT]
        gt_pores = [
            {
                "center_mm": defect.center_mm,
                "radius_mm": defect.radius_mm,
                "class_id": defect.class_id,
                "class_name": "pore",
                "part_id": stack.part_id,
            }
            for defect in phantom.defects
            if defect.kind == "pore" and defect.radius_mm >= 1.0
        ]
        assert len(gt_pores) >= 1, f"Expected >= 1 pore with r >= 1.0 mm in {stack.part_id}"

        part_metrics = evaluate_3d_roi_detection(
            pred_rois=pore_rois,
            gt_boxes_or_centers=gt_pores,
            n_parts=1,
        )
        total_tp += int(part_metrics["true_positives"])
        total_fp += int(part_metrics["false_positives"])
        total_gt += int(part_metrics["n_gt"])

    assert total_gt >= 12, f"Expected >= 12 r >= 1.0 mm pores across {n_parts} parts, got {total_gt}"
    recall = total_tp / total_gt
    fp_per_part = total_fp / n_parts
    assert recall >= 0.9, f"T-9 failed: 3D pore recall {recall:.3f} < 0.9 (tp={total_tp}, gt={total_gt})"
    assert fp_per_part <= 1.0, f"T-9 failed: FP/part {fp_per_part:.3f} > 1.0 (fp={total_fp}, parts={n_parts})"


def test_upsample_dense_maps_bucket_crop_and_valid_masking() -> None:
    """R-S2-1: Bilinear upsampling crops bucket padding to orig_hw and zeroes invalid pixels."""
    num_slices, num_classes = 3, 2
    gh, gw = 4, 4
    padded_hw = (32, 32)
    orig_hw = (24, 28)

    logits = torch.full((num_slices, gh * gw, num_classes), 2.0, dtype=torch.bfloat16)
    retrieval = torch.full((num_slices, gh * gw), 0.85, dtype=torch.bfloat16)
    valid = np.ones((num_slices, padded_hw[0], padded_hw[1]), dtype=np.bool_)
    valid[:, :, 20:] = False  # mark right-edge strip invalid inside orig_hw

    probs, ret = upsample_dense_maps(
        logits_or_probs=logits,
        retrieval=retrieval,
        valid=valid,
        grid_hw=(gh, gw),
        apply_sigmoid=True,
        orig_hw=orig_hw,
        padded_hw=padded_hw,
    )
    assert probs.shape == (num_slices, num_classes, orig_hw[0], orig_hw[1])
    assert ret.shape == (num_slices, 1, orig_hw[0], orig_hw[1])
    assert probs.dtype == np.float32
    assert ret.dtype == np.float32
    assert np.all(probs[:, :, :, 20:] == 0.0)
    assert np.all(ret[:, :, :, 20:] == 0.0)
    expected_p = float(torch.sigmoid(torch.tensor(2.0)).item())
    expected_ret = float(torch.tensor(0.85, dtype=torch.bfloat16).float().item())
    assert np.allclose(probs[:, :, :, :20], expected_p, atol=1e-4)
    assert np.allclose(ret[:, :, :, :20], expected_ret, atol=1e-5)

    # Also verify apply_sigmoid=False preserves probability inputs directly.
    raw_probs = np.full((num_slices, gh * gw, num_classes), 0.75, dtype=np.float32)
    probs_no_sig, _ = upsample_dense_maps(
        logits_or_probs=raw_probs,
        retrieval=retrieval.float().numpy(),
        valid=valid[:, : orig_hw[0], : orig_hw[1]],
        grid_hw=(gh, gw),
        apply_sigmoid=False,
    )
    assert np.allclose(probs_no_sig[:, :, :, :20], 0.75, atol=1e-5)


def test_single_slice_false_positive_with_large_extent_rejected() -> None:
    """R-S2-3: Single-slice FP with large in-plane extent (>= slice thickness) is rejected at min_slices=2."""
    stack = _make_empty_stack(num_slices=8, height=32, width=32, spacing=(0.5, 0.5), thickness_mm=0.5)
    probs = np.zeros((8, 3, 32, 32), dtype=np.float32)
    retrieval = np.ones((8, 1, 32, 32), dtype=np.float32)

    # Single-slice false-positive spike: 10x10 px = 5.0 mm >> 0.5 mm slice thickness.
    probs[3, 0, 8:18, 10:20] = 0.95

    rois_fp_only = group_3d_candidates(
        probs=probs,
        retrieval=retrieval,
        stack=stack,
        threshold=0.5,
        min_slices=2,
        margin_mm=1.0,
    )
    assert rois_fp_only == []

    # Add a coherent multi-slice detection (slices 5..7) and verify only the 3D component survives.
    probs[5:8, 0, 20:26, 20:26] = 0.88
    rois_mixed = group_3d_candidates(
        probs=probs,
        retrieval=retrieval,
        stack=stack,
        threshold=0.5,
        min_slices=2,
        margin_mm=1.0,
    )
    assert len(rois_mixed) == 1
    assert rois_mixed[0].status == STATUS_ACCEPT
    assert rois_mixed[0].slice_range == (5, 8)
    assert rois_mixed[0].class_id == 0
    assert rois_mixed[0].score == pytest.approx(0.88, abs=1e-5)


def test_target_thinner_than_slice_thickness_emits_collect_different_data() -> None:
    """R-S2-3: Component with n_slices < min_slices AND in-plane extent < slice thickness flags collect_different_data."""
    # spacing = 0.2 mm/px, slice thickness = 1.0 mm -> a 2x2 px blob has 0.4 mm extent < 1.0 mm.
    stack = _make_empty_stack(
        num_slices=6,
        height=32,
        width=32,
        spacing=(0.2, 0.2),
        dz_mm=1.0,
        thickness_mm=1.0,
    )
    probs = np.zeros((6, 3, 32, 32), dtype=np.float32)
    retrieval = np.ones((6, 1, 32, 32), dtype=np.float32)

    probs[2, 0, 14:16, 14:16] = 0.92

    rois = group_3d_candidates(
        probs=probs,
        retrieval=retrieval,
        stack=stack,
        threshold=0.5,
        min_slices=2,
        margin_mm=0.5,
    )
    assert len(rois) == 1
    roi = rois[0]
    assert roi.status == STATUS_COLLECT_DIFFERENT_DATA
    assert roi.reason == "target thinner than slice; thinner slices needed"
    assert roi.slice_range == (2, 3)
    assert roi.class_id == 0
    assert roi.score == pytest.approx(0.92, abs=1e-5)


def test_unseen_anomaly_channel_nominal_vs_self_mode() -> None:
    """R-S2-2: Unseen-anomaly channel (class_id = K) activates in Nominal-Prior Mode and is off in Self-Topology Mode."""
    num_classes = 3
    stack = _make_empty_stack(num_slices=8, height=32, width=32, spacing=(0.5, 0.5), thickness_mm=0.5)
    probs = np.zeros((8, num_classes, 32, 32), dtype=np.float32)
    retrieval = np.ones((8, 1, 32, 32), dtype=np.float32)

    # Plant a coherent 3D low-retrieval anomaly region (1 - retrieval = 0.80 > 0.50).
    retrieval[2:5, 0, 10:16, 12:18] = 0.20

    # 1. Nominal-Prior Mode with threshold set -> emits class_id == K ("unseen_anomaly").
    rois_nominal = group_3d_candidates(
        probs=probs,
        retrieval=retrieval,
        stack=stack,
        threshold=0.5,
        min_slices=2,
        margin_mm=1.0,
        retrieval_anomaly_threshold=0.5,
        mode="nominal",
    )
    assert len(rois_nominal) == 1
    anom_roi = rois_nominal[0]
    assert anom_roi.class_id == num_classes
    assert anom_roi.class_name == "unseen_anomaly"
    assert anom_roi.status == STATUS_ACCEPT
    assert anom_roi.slice_range == (2, 5)
    assert anom_roi.score == pytest.approx(0.80, abs=1e-5)

    # 2. Self-Topology Mode with same threshold -> unseen-anomaly channel disabled (R-S2-2).
    rois_self = group_3d_candidates(
        probs=probs,
        retrieval=retrieval,
        stack=stack,
        threshold=0.5,
        min_slices=2,
        margin_mm=1.0,
        retrieval_anomaly_threshold=0.5,
        mode="self",
    )
    assert rois_self == []

    # 3. Nominal-Prior Mode with retrieval_anomaly_threshold=None -> channel disabled.
    rois_disabled = group_3d_candidates(
        probs=probs,
        retrieval=retrieval,
        stack=stack,
        threshold=0.5,
        min_slices=2,
        margin_mm=1.0,
        retrieval_anomaly_threshold=None,
        mode="nominal",
    )
    assert rois_disabled == []


def test_margin_mm_padding_and_fov_clamping() -> None:
    """R-S2-4: Physical ROI bounding boxes are padded by margin_mm and clamped to the stack FOV."""
    stack = _make_empty_stack(num_slices=10, height=32, width=32, spacing=(0.5, 0.5), dz_mm=0.5)
    probs = np.zeros((10, 2, 32, 32), dtype=np.float32)
    retrieval = np.ones((10, 1, 32, 32), dtype=np.float32)

    probs[3:6, 1, 12:16, 12:16] = 0.9

    roi_no_margin = group_3d_candidates(
        probs=probs, retrieval=retrieval, stack=stack, threshold=0.5, min_slices=2, margin_mm=0.0
    )[0]
    roi_padded = group_3d_candidates(
        probs=probs, retrieval=retrieval, stack=stack, threshold=0.5, min_slices=2, margin_mm=2.0
    )[0]

    (x0_0, y0_0, z0_0), (x1_0, y1_0, z1_0) = roi_no_margin.bbox_mm
    (x0_p, y0_p, z0_p), (x1_p, y1_p, z1_p) = roi_padded.bbox_mm

    assert x0_p == pytest.approx(max(0.0, x0_0 - 2.0))
    assert x1_p == pytest.approx(min(16.0, x1_0 + 2.0))
    assert y0_p == pytest.approx(max(0.0, y0_0 - 2.0))
    assert y1_p == pytest.approx(min(16.0, y1_0 + 2.0))
    assert z0_p == pytest.approx(max(0.0, z0_0 - 2.0))
    assert z1_p == pytest.approx(min(4.5, z1_0 + 2.0))
    assert roi_padded.bbox_px is not None
    assert roi_no_margin.bbox_px is not None
    assert roi_padded.bbox_px[0] < roi_no_margin.bbox_px[0]
    assert roi_padded.bbox_px[2] > roi_no_margin.bbox_px[2]
