from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import trimesh

from twotower.backend.device import (
    build_provenance,
    get_torch_device,
    select_device,
)
from twotower.backend.precision import resolve_dtype
from twotower.config import TwoTowerConfig
from twotower.data.registration import register_cad_to_scan
from twotower.data.render_prior import (
    extract_self_topology_volume,
    render_prior_views,
    voxelize_mesh_to_grid,
)
from twotower.data.schema import (
    ROI,
    STATUS_COLLECT_DIFFERENT_DATA,
    STATUS_REPEAT_CAPTURE,
    MeasurementRecord,
    RegistrationResult,
    ScalarEstimate,
    SliceStack,
    ViewSet,
    VolumeEstimate,
)
from twotower.model.backbone import backbone_license
from twotower.model.twotower import TwoTowerModel
from twotower.pipeline.stage1 import run_stage1
from twotower.pipeline.stage2_grouping import group_3d_candidates, upsample_dense_maps
from twotower.pipeline.stage3_metrology import refine_and_measure_roi

logger = logging.getLogger("twotower.pipeline.run")

_IDENTITY_AXES_TUPLE: tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
] = (
    (1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
)


@dataclass(frozen=True)
class PipelineResult:
    """Complete end-to-end Two-Tower inference result across Stages 1–3 (§4, §7.7).

    Attributes:
        records:      Final `MeasurementRecord` list (one per ROI, or a part-level status
                      record when registration fails / mode check fails with no ROIs).
        rois:         Stage 2 3D candidate `ROI` list.
        probs:        Dense CPU float32 class probability maps `[S, K, H2, W2]`.
        retrieval:    Dense CPU float32 retrieval similarity map `[S, 1, H2, W2]`.
        registration: CAD-to-scan `RegistrationResult` when ICP registration ran, else `None`.
        provenance:   Runtime and model provenance metadata dictionary (R-BE-2, §7.7).
    """

    records: list[MeasurementRecord]
    rois: list[ROI]
    probs: np.ndarray
    retrieval: np.ndarray
    registration: RegistrationResult | None
    provenance: dict[str, str]


def _normalize_nominal_volume(nominal_volume: np.ndarray, stack: SliceStack) -> np.ndarray:
    arr = np.asarray(nominal_volume, dtype=np.float32)
    if arr.ndim == 4 and arr.shape[1] == 1:
        arr = arr[:, 0, :, :]
    if arr.shape != stack.shape:
        raise ValueError(
            f"nominal_volume must have shape {stack.shape} (or [S, 1, H2, W2]), got {arr.shape}."
        )
    return np.ascontiguousarray(arr, dtype=np.float32)


def _resolve_pytorch_runtime(
    prefer_backend: str | None,
    prefer_dtype: str,
) -> tuple[str, torch.device, torch.dtype]:
    """Resolve backend, torch.device, and compute dtype using `twotower.backend` (R-BE-1..3)."""
    selected = select_device(prefer=prefer_backend, task="infer")
    try:
        torch_device = get_torch_device(selected)
        exec_backend = selected
    except RuntimeError:
        # PyTorch pipeline path requires a torch.device (e.g. if 'mlx' was auto-selected).
        exec_backend = select_device(prefer=None, task="train")
        torch_device = get_torch_device(exec_backend)
        logger.warning(
            "Selected inference backend '%s' does not provide a torch.device; "
            "running PyTorch pipeline on '%s'.",
            selected,
            exec_backend,
        )
    dtype = resolve_dtype(exec_backend, prefer_dtype=prefer_dtype)
    return exec_backend, torch_device, dtype


def _build_part_status_record(
    stack: SliceStack,
    *,
    mode: str,
    status: str,
    reason: str,
    class_name: str,
    provenance: dict[str, str],
) -> MeasurementRecord:
    """Build a part-level §7.7 `MeasurementRecord` when no ROIs exist but a pipeline status must propagate."""
    dy, dx = stack.spacing
    dz_mm = (
        float(np.median(np.abs(np.diff(stack.z))))
        if stack.num_slices > 1
        else float(np.median(stack.thickness))
    )
    z_min = float(np.min(stack.z))
    z_max = float(np.max(stack.z))
    x_max = float(stack.width) * dx
    y_max = float(stack.height) * dy

    return MeasurementRecord(
        target_id=f"{stack.part_id}_part",
        class_name=class_name,
        score=0.0,
        mode=mode,  # type: ignore[arg-type]
        roi_bbox_mm=((0.0, 0.0, z_min), (x_max, y_max, z_max)),
        volume_mm3=VolumeEstimate(value=0.0, sigma_stat=0.0, sigma_sys=0.0),
        surface_area_mm2=ScalarEstimate(value=0.0, sigma=0.0),
        principal_axes=_IDENTITY_AXES_TUPLE,
        delta_to_nominal_mm=None,
        sigma_xy_mm=0.0,
        sigma_z_mm=0.5 * dz_mm,
        match_fraction=0.0,
        status=status,  # type: ignore[arg-type]
        reason=reason,
        provenance=dict(provenance),
    )


def run_pipeline(
    stack: SliceStack,
    model: TwoTowerModel,
    cfg: TwoTowerConfig,
    *,
    nominal_mesh: trimesh.Trimesh | None = None,
    nominal_volume: np.ndarray | None = None,
    backend: str | None = None,
    weights_path: str | Path | None = None,
    config_path: str | Path | None = None,
    request_outer_surface_delta: bool = False,
    use_refiner_model: bool = True,
    skip_registration: bool = False,
) -> PipelineResult:
    """Run the full end-to-end Two-Tower inference pipeline (Prior -> Stage 1 -> Stage 2 -> Stage 3).

    Connects:
      1. Backend resolution, dtype selection, and provenance logging (R-BE-1, R-BE-2).
      2. Prior preparation:
         - `cfg.prior.mode == "nominal"`: CAD registration via `register_cad_to_scan` (unless
           `skip_registration=True` or aligned `nominal_volume` is supplied), mesh voxelization,
           and macro view + matched-plane section rendering (R-IN-3, R-IN-4).
         - `cfg.prior.mode == "self"`: scan-derived outer-envelope extraction via
           `extract_self_topology_volume` and macro view rendering without matched sections (R-IN-5).
      3. Stage 1 dual-tower SSL encoding with static shape buckets and macro K/V caching.
      4. Stage 2 bilinear upsampling (`upsample_dense_maps`) and 3D candidate grouping
         (`group_3d_candidates`).
      5. Stage 3 native-resolution CNN refinement, reciprocal edge matching, 3D metrology,
         and standardized status/reason emission (`refine_and_measure_roi`).

    Args:
        stack:                       Calibrated physical-unit `SliceStack` (Path A or Path B).
        model:                       `TwoTowerModel` instance.
        cfg:                         Top-level `TwoTowerConfig`.
        nominal_mesh:                Optional CAD `trimesh.Trimesh` in mm for Nominal-Prior Mode.
        nominal_volume:              Optional pre-aligned `[S, H2, W2]` nominal attenuation volume.
        backend:                     Optional backend override (`"tpu"`, `"cuda"`, `"mps"`, `"cpu"`, `"auto"`).
        weights_path:                Optional checkpoint path hashed into provenance.
        config_path:                 Optional config file path hashed into provenance.
        request_outer_surface_delta: If True in Self-Topology Mode, flags `collect_different_data`.
        use_refiner_model:           If True, run `model.refiner` on Stage 3 crops; else use upsampled probs.
        skip_registration:           If True, treat `nominal_mesh` as already aligned in the scan frame.

    Returns:
        `PipelineResult` containing records, ROIs, dense maps, registration result, and provenance.
    """
    exec_backend, torch_device, dtype = _resolve_pytorch_runtime(
        prefer_backend=backend or cfg.runtime.backend,
        prefer_dtype=cfg.runtime.dtype,
    )

    backbone_name = getattr(model.backbone, "model_name", cfg.model.backbone)
    license_id = backbone_license(backbone_name)
    provenance = build_provenance(
        backend=exec_backend,
        dtype=dtype,
        backbone=backbone_name,
        license_id=license_id,
        weights_path=weights_path,
        config_path=config_path,
    ).to_dict()

    first_param = next(model.parameters(), None)
    if first_param is not None and first_param.device != torch_device:
        model.to(torch_device)

    mode = cfg.prior.mode
    registration: RegistrationResult | None = None
    posed_mesh: trimesh.Trimesh | None = None
    view_set: ViewSet | None = None
    matched_sections: np.ndarray | None = None

    # 1. Build Tower 1 prior views and (in Nominal-Prior Mode) matched sections on CPU (D-4).
    if mode == "nominal":
        prior_vol: np.ndarray | None = None
        if nominal_volume is not None:
            prior_vol = _normalize_nominal_volume(nominal_volume, stack)
            posed_mesh = nominal_mesh
        elif nominal_mesh is not None:
            if skip_registration:
                posed_mesh = nominal_mesh
                prior_vol = voxelize_mesh_to_grid(
                    nominal_mesh,
                    stack,
                    mu_nominal=cfg.prior.mu_nominal,
                    transform=None,
                )
            else:
                registration = register_cad_to_scan(
                    nominal_mesh,
                    stack,
                    max_icp_rms_mm=cfg.prior.max_icp_rms_mm,
                )
                posed_mesh = nominal_mesh.copy()
                posed_mesh.apply_transform(registration.transform)
                prior_vol = voxelize_mesh_to_grid(
                    nominal_mesh,
                    stack,
                    mu_nominal=cfg.prior.mu_nominal,
                    transform=registration.transform,
                )
        elif model.use_tower1:
            raise ValueError(
                "Nominal-Prior Mode requires either `nominal_mesh` or `nominal_volume`."
            )

        if model.use_tower1 and prior_vol is not None:
            view_set, matched_sections = render_prior_views(
                prior_vol,
                stack,
                windows=cfg.intensity.windows,
                n_views=cfg.prior.n_views,
                view_kind=cfg.prior.view_kind,
                h1=cfg.prior.H1,
                include_matched_sections=True,
            )
    else:
        # Self-Topology Mode (R-IN-5): extract outer envelope from scan, no matched sections.
        if model.use_tower1:
            prior_vol = extract_self_topology_volume(
                stack,
                mu_nominal=cfg.prior.mu_nominal,
            )
            view_set, matched_sections = render_prior_views(
                prior_vol,
                stack,
                windows=cfg.intensity.windows,
                n_views=cfg.prior.n_views,
                view_kind=cfg.prior.view_kind,
                h1=cfg.prior.H1,
                include_matched_sections=False,
            )

    # 2. Stage 1: Dual-Tower SSL encoding on accelerator/CPU.
    stage1_out = run_stage1(
        model=model,
        stack=stack,
        view_set=view_set,
        matched_sections=matched_sections,
        cfg=cfg,
        device=torch_device,
        dtype=dtype,
        backend=exec_backend,
    )

    # 3. Stage 2: Dense upsampling & 3D candidate grouping on CPU (D-4, R-S2-1..4).
    probs, retrieval = upsample_dense_maps(
        stage1_out.logits,
        stage1_out.retrieval,
        valid=stack.valid,
        grid_hw=stage1_out.grid_hw,
        apply_sigmoid=True,
        orig_hw=stage1_out.orig_hw,
        padded_hw=(stage1_out.bucket_size, stage1_out.bucket_size),
    )

    rois = group_3d_candidates(
        probs=probs,
        retrieval=retrieval,
        stack=stack,
        threshold=cfg.stage2.threshold,
        min_slices=cfg.stage2.min_slices,
        margin_mm=cfg.stage2.margin_mm,
        retrieval_anomaly_threshold=cfg.stage2.retrieval_anomaly_threshold,
        mode=mode,
    )

    # 4. Stage 3: Native-resolution refinement, contour matching, metrology, and status logic.
    icp_rms_mm = registration.rms_mm if registration is not None else None
    records: list[MeasurementRecord] = []
    for idx, roi in enumerate(rois):
        target_id = f"{stack.part_id}_roi{idx:03d}"
        record = refine_and_measure_roi(
            roi=roi,
            stack=stack,
            probs=probs,
            retrieval=retrieval,
            refiner=model.refiner,
            device=torch_device,
            dtype=dtype,
            cfg=cfg.stage3,
            mode=mode,
            provenance=provenance,
            nominal_mesh=posed_mesh,
            icp_rms_mm=icp_rms_mm,
            max_icp_rms_mm=cfg.prior.max_icp_rms_mm,
            request_outer_surface_delta=request_outer_surface_delta,
            target_id=target_id,
            use_refiner_model=use_refiner_model,
        )
        records.append(record)

    # Propagate part-level failures even when Stage 2 produced zero candidate ROIs (§7.7, R-IN-3, R-IN-5).
    if not records:
        if request_outer_surface_delta and mode == "self":
            records.append(
                _build_part_status_record(
                    stack,
                    mode=mode,
                    status=STATUS_COLLECT_DIFFERENT_DATA,
                    reason=(
                        "outer-surface delta requested in Self-Topology Mode; "
                        "Nominal-Prior Mode required"
                    ),
                    class_name="surface_deviation",
                    provenance=provenance,
                )
            )
        elif registration is not None and registration.status == STATUS_REPEAT_CAPTURE:
            reg_reason = registration.reason or (
                f"registration residual too high "
                f"({registration.rms_mm:.4f} mm > {cfg.prior.max_icp_rms_mm:.4f} mm)"
            )
            records.append(
                _build_part_status_record(
                    stack,
                    mode=mode,
                    status=STATUS_REPEAT_CAPTURE,
                    reason=reg_reason,
                    class_name="registration",
                    provenance=provenance,
                )
            )

    return PipelineResult(
        records=records,
        rois=rois,
        probs=probs,
        retrieval=retrieval,
        registration=registration,
        provenance=provenance,
    )


__all__ = [
    "PipelineResult",
    "run_pipeline",
]
