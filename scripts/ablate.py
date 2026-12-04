from __future__ import annotations

import argparse
import json
import logging
import math
import random
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from twotower.backend.device import build_provenance, get_torch_device, select_device
from twotower.backend.precision import autocast_context, resolve_dtype
from twotower.config import TwoTowerConfig, load_config
from twotower.data.intensity import (
    apply_window_map,
    iter_slice_batches,
    pad_slice_batch,
    pad_to_bucket,
)
from twotower.data.render_prior import extract_self_topology_volume, render_prior_views
from twotower.data.schema import ViewSet
from twotower.data.synthetic import SyntheticPhantom, generate_phantom_dataset
from twotower.metrics.detection import evaluate_3d_roi_detection, patch_auroc, recall_at_fpr
from twotower.metrics.segmentation import compute_patch_soft_targets, dice_score
from twotower.model.backbone import FrozenDINOBackbone, backbone_license
from twotower.model.tower1 import PriorFeatures, encode_tower1_macro, encode_tower1_matched
from twotower.model.twotower import TwoTowerModel, combined_loss, make_cosine_warmup_scheduler
from twotower.pipeline.stage1 import run_stage1
from twotower.pipeline.stage2_grouping import group_3d_candidates, upsample_dense_maps

logger = logging.getLogger("twotower.scripts.ablate")

DEFAULT_N_VIEWS_SWEEP: tuple[int, ...] = (0, 4, 8, 16, 32)
CONTROL_CONDITIONS: tuple[str, ...] = (
    "full_nominal",
    "no_tower1",
    "wrong_part_tower1",
    "self_topology",
)


def _set_seed(seed: int) -> None:
    s = int(seed)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def _mean_std(values: Sequence[float]) -> dict[str, float]:
    finite = [float(v) for v in values if math.isfinite(float(v))]
    if not finite:
        return {"mean": float("nan"), "std": float("nan")}
    arr = np.asarray(finite, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=0)),
    }


def _clone_config(cfg: TwoTowerConfig, **section_updates: dict[str, Any]) -> TwoTowerConfig:
    dumped = cfg.model_dump()
    for sec, vals in section_updates.items():
        dumped[sec].update(vals)
    return TwoTowerConfig.model_validate(dumped)


def _split_parts(
    parts: Sequence[SyntheticPhantom],
    val_fraction: float = 0.25,
    seed: int = 0,
) -> tuple[list[SyntheticPhantom], list[SyntheticPhantom]]:
    """Part-level train/val split with zero part_id overlap (R-TR-5)."""
    grouped: dict[str, list[SyntheticPhantom]] = {}
    for p in parts:
        grouped.setdefault(p.stack.part_id, []).append(p)
    unique_ids = sorted(grouped.keys())
    if len(unique_ids) < 2:
        raise ValueError(f"Ablation split requires at least 2 distinct part_ids, got {len(unique_ids)}.")

    rng = random.Random(int(seed))
    shuffled = list(unique_ids)
    rng.shuffle(shuffled)
    n_val = max(1, min(len(shuffled) - 1, round(len(shuffled) * val_fraction)))
    val_ids = set(shuffled[:n_val])
    train_ids = set(shuffled[n_val:])
    assert train_ids.isdisjoint(val_ids)

    train_parts = [p for p in parts if p.stack.part_id in train_ids]
    val_parts = [p for p in parts if p.stack.part_id in val_ids]
    return train_parts, val_parts


def _pad_gt_mask(gt_mask: np.ndarray, bucket_size: int, num_classes: int) -> torch.Tensor:
    arr = np.asarray(gt_mask, dtype=np.float32)
    s, k_in, h, w = arr.shape
    padded = np.zeros((s, num_classes, bucket_size, bucket_size), dtype=np.float32)
    k_copy = min(k_in, num_classes)
    padded[:, :k_copy, :h, :w] = arr[:, :k_copy, :h, :w]
    return torch.from_numpy(padded)


def _train_model_for_condition(
    backbone: FrozenDINOBackbone,
    train_parts: Sequence[SyntheticPhantom],
    cfg: TwoTowerConfig,
    *,
    use_tower1: bool,
    seed: int,
    epochs: int,
    device: torch.device,
    dtype: torch.dtype,
    backend: str,
) -> TwoTowerModel:
    """Train a TwoTowerModel (or No-Tower-1 head-only control with adapters={}) on `train_parts`."""
    _set_seed(seed)
    model = TwoTowerModel(
        backbone=backbone,
        inject_layers=cfg.model.inject_layers,
        heads=cfg.model.heads,
        tau_init=cfg.model.tau_init,
        num_classes=cfg.model.num_classes,
        use_tower1=use_tower1,
        retrieval_layer=cfg.heads.retrieval_layer,
    )
    model.to(device)
    if not use_tower1:
        assert len(model.adapters) == 0, "R-AD-2: No-Tower-1 ablation must have adapters={}."

    patch_size = backbone.patch_size
    slice_batch = cfg.runtime.slice_batch
    first_param = next(backbone.parameters(), None)
    param_dtype = first_param.dtype if first_param is not None else torch.float32

    prepared: list[dict[str, Any]] = []
    for phantom in train_parts:
        stack = phantom.stack
        live_mapped = apply_window_map(stack.values, cfg.intensity.windows, normalize_imagenet=True)
        live_cpu = torch.from_numpy(np.ascontiguousarray(live_mapped, dtype=np.float32))
        valid_cpu = torch.from_numpy(np.ascontiguousarray(stack.valid, dtype=np.bool_))
        padded_live, padded_valid, _ = pad_to_bucket(
            live_cpu,
            valid_cpu,
            cfg.runtime.size_buckets,
            patch_size,
        )
        bucket_size = int(padded_live.shape[-1])
        grid_hw = (bucket_size // patch_size, bucket_size // patch_size)
        padded_gt = _pad_gt_mask(phantom.gt_mask, bucket_size, cfg.model.num_classes)
        soft_targets = compute_patch_soft_targets(padded_gt, patch_size)
        patch_valid = (
            compute_patch_soft_targets(
                padded_valid[:, None, :, :].to(torch.float32),
                patch_size,
            ).squeeze(-1)
            > 0.0
        )
        z_all = torch.from_numpy(np.ascontiguousarray(stack.z, dtype=np.float32))

        macro_prior: PriorFeatures | None = None
        matched_batches: list[dict[str, Any] | None] = []
        if use_tower1:
            if cfg.prior.mode == "nominal":
                view_set, matched_sections = render_prior_views(
                    phantom.nominal_volume,
                    stack,
                    windows=cfg.intensity.windows,
                    n_views=cfg.prior.n_views,
                    view_kind=cfg.prior.view_kind,
                    h1=cfg.prior.H1,
                    include_matched_sections=True,
                )
            else:
                self_vol = extract_self_topology_volume(stack, mu_nominal=cfg.prior.mu_nominal)
                view_set, matched_sections = render_prior_views(
                    self_vol,
                    stack,
                    windows=cfg.intensity.windows,
                    n_views=cfg.prior.n_views,
                    view_kind=cfg.prior.view_kind,
                    h1=cfg.prior.H1,
                    include_matched_sections=False,
                )

            with torch.no_grad(), autocast_context(backend, dtype):
                macro_prior = encode_tower1_macro(
                    backbone,
                    view_set,
                    model.inject_layers,
                    cfg.model.R_max,
                    device=device,
                    dtype=dtype,
                ).to(device="cpu", dtype=torch.float32)

            padded_matched: torch.Tensor | None = None
            if matched_sections is not None and cfg.prior.mode == "nominal":
                m_cpu = torch.from_numpy(np.ascontiguousarray(matched_sections, dtype=np.float32))
                padded_matched, _, _ = pad_to_bucket(
                    m_cpu,
                    valid_cpu,
                    cfg.runtime.size_buckets,
                    patch_size,
                )

            for b_idx, (_bl, _bv, n_real) in enumerate(iter_slice_batches(padded_live, padded_valid, slice_batch)):
                start = b_idx * slice_batch
                end = start + n_real
                if padded_matched is not None:
                    batch_z = torch.zeros((slice_batch,), dtype=torch.float32, device=device)
                    batch_z[:n_real] = z_all[start:end].to(device=device)
                    m_chunk, v_chunk, _ = pad_slice_batch(
                        padded_matched[start:end],
                        padded_valid[start:end],
                        slice_batch,
                    )
                    with torch.no_grad(), autocast_context(backend, dtype):
                        m_dict = encode_tower1_matched(
                            backbone,
                            m_chunk,
                            batch_z,
                            v_chunk,
                            model.inject_layers,
                            device=device,
                            dtype=dtype,
                        )
                    matched_batches.append(
                        {
                            "matched_tokens": {
                                lyr: tok.detach().to(device="cpu", dtype=torch.float32)
                                for lyr, tok in m_dict["matched_tokens"].items()
                            },
                            "matched_geom": m_dict["matched_geom"].detach().to(device="cpu", dtype=torch.float32),
                            "matched_view_types": m_dict["matched_view_types"].detach().to(device="cpu"),
                            "matched_mask": m_dict["matched_mask"].detach().to(device="cpu"),
                            "matched_retrieval_tokens": m_dict["matched_retrieval_tokens"].detach().to(
                                device="cpu", dtype=torch.float32
                            ),
                        }
                    )
                else:
                    matched_batches.append(None)

        prepared.append(
            {
                "padded_live": padded_live,
                "padded_valid": padded_valid,
                "soft_targets": soft_targets,
                "patch_valid": patch_valid,
                "z_all": z_all,
                "grid_hw": grid_hw,
                "macro_prior": macro_prior,
                "matched_batches": matched_batches,
            }
        )

    steps_per_epoch = sum(
        math.ceil(int(p["padded_live"].shape[0]) / slice_batch) for p in prepared
    )
    total_steps = max(1, epochs * steps_per_epoch)
    optimizer = model.make_optimizer(
        lr_adapter=cfg.train.lr_adapter,
        lr_refiner=cfg.train.lr_refiner,
        weight_decay=cfg.train.weight_decay,
    )
    scheduler = make_cosine_warmup_scheduler(
        optimizer,
        total_steps=total_steps,
        warmup_steps=min(cfg.train.warmup_steps, max(1, total_steps // 4)),
    )

    model.train()
    for epoch in range(epochs):
        order = list(range(len(prepared)))
        random.Random(seed + epoch * 313).shuffle(order)
        for p_idx in order:
            entry = prepared[p_idx]
            padded_live = entry["padded_live"]
            padded_valid = entry["padded_valid"]
            soft_targets = entry["soft_targets"]
            patch_valid = entry["patch_valid"]
            z_all = entry["z_all"]
            grid_hw = entry["grid_hw"]
            macro_prior_cpu: PriorFeatures | None = entry["macro_prior"]
            matched_batches = entry["matched_batches"]
            macro_dev = (
                macro_prior_cpu.to(device=device, dtype=param_dtype)
                if macro_prior_cpu is not None
                else None
            )

            for b_idx, (batch_live, _batch_valid, n_real) in enumerate(
                iter_slice_batches(padded_live, padded_valid, slice_batch)
            ):
                start = b_idx * slice_batch
                end = start + n_real
                batch_z = torch.zeros((slice_batch,), dtype=torch.float32, device=device)
                batch_z[:n_real] = z_all[start:end].to(device=device)
                slice_valid = torch.zeros((slice_batch,), dtype=torch.bool, device=device)
                slice_valid[:n_real] = True

                num_patches = grid_hw[0] * grid_hw[1]
                batch_soft = torch.zeros(
                    (slice_batch, num_patches, cfg.model.num_classes),
                    dtype=torch.float32,
                    device=device,
                )
                batch_soft[:n_real] = soft_targets[start:end].to(device=device)
                batch_cls_mask = torch.zeros((slice_batch, num_patches), dtype=torch.bool, device=device)
                batch_cls_mask[:n_real] = patch_valid[start:end].to(device=device)

                batch_prior: PriorFeatures | None = macro_dev
                if macro_dev is not None and b_idx < len(matched_batches):
                    m_cpu = matched_batches[b_idx]
                    if m_cpu is not None:
                        m_dev = {
                            "matched_tokens": {
                                lyr: tok.to(device=device, dtype=param_dtype)
                                for lyr, tok in m_cpu["matched_tokens"].items()
                            },
                            "matched_geom": m_cpu["matched_geom"].to(device=device, dtype=torch.float32),
                            "matched_view_types": m_cpu["matched_view_types"].to(device=device),
                            "matched_mask": m_cpu["matched_mask"].to(device=device),
                            "matched_retrieval_tokens": m_cpu["matched_retrieval_tokens"].to(
                                device=device, dtype=param_dtype
                            ),
                        }
                        batch_prior = macro_dev.with_matched(m_dev)

                optimizer.zero_grad(set_to_none=True)
                with autocast_context(backend, dtype):
                    outputs = model.forward_slices(
                        live_imgs=batch_live.to(device=device, dtype=param_dtype),
                        z_mm=batch_z,
                        prior=batch_prior,
                        retrieval_layer=cfg.heads.retrieval_layer,
                        return_retrieval=False,
                        grid_size=grid_hw,
                        slice_valid=slice_valid,
                    )
                    losses = combined_loss(
                        outputs["logits"],
                        batch_soft,
                        lambda_cls=cfg.train.lambda_cls,
                        lambda_ref=0.0,
                        cls_mask=batch_cls_mask,
                    )
                losses["total"].backward()
                optimizer.step()
                scheduler.step()

    model.eval()
    return model


def _evaluate_condition(
    model: TwoTowerModel,
    val_parts: Sequence[SyntheticPhantom],
    cfg: TwoTowerConfig,
    *,
    device: torch.device,
    dtype: torch.dtype,
    backend: str,
    prior_mode: str = "nominal",
    wrong_part_pool: Sequence[SyntheticPhantom] | None = None,
) -> dict[str, float]:
    """Evaluate one ablation condition on `val_parts`, recording accuracy & latency metrics."""
    patch_size = model.backbone.patch_size
    eval_cfg = _clone_config(cfg, prior={"mode": prior_mode})

    all_scores: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    dices: list[float] = []
    pred_rois_all = []
    gt_entries_all: list[dict[str, Any]] = []

    total_slices = 0
    total_stage1_s = 0.0
    total_render_s = 0.0

    for idx, phantom in enumerate(val_parts):
        stack = phantom.stack
        total_slices += stack.num_slices

        view_set: ViewSet | None = None
        matched_sections: np.ndarray | None = None

        t_render0 = time.perf_counter()
        if model.use_tower1:
            if wrong_part_pool is not None:
                # Choose a guaranteed different part_id for Wrong-Part-Tower-1 control (T-12, §6.4)
                candidates = [p for p in wrong_part_pool if p.stack.part_id != phantom.stack.part_id]
                if not candidates:
                    raise ValueError(
                        "wrong_part_tower1 control requires at least one distinct part in wrong_part_pool."
                    )
                donor = candidates[idx % len(candidates)]
                donor_vol = donor.nominal_volume
                include_matched = donor_vol.shape == stack.shape
                view_set, matched_sections = render_prior_views(
                    donor_vol,
                    stack if include_matched else donor.stack,
                    windows=eval_cfg.intensity.windows,
                    n_views=eval_cfg.prior.n_views,
                    view_kind=eval_cfg.prior.view_kind,
                    h1=eval_cfg.prior.H1,
                    include_matched_sections=include_matched,
                )
            elif prior_mode == "nominal":
                view_set, matched_sections = render_prior_views(
                    phantom.nominal_volume,
                    stack,
                    windows=eval_cfg.intensity.windows,
                    n_views=eval_cfg.prior.n_views,
                    view_kind=eval_cfg.prior.view_kind,
                    h1=eval_cfg.prior.H1,
                    include_matched_sections=True,
                )
            else:
                self_vol = extract_self_topology_volume(stack, mu_nominal=eval_cfg.prior.mu_nominal)
                view_set, matched_sections = render_prior_views(
                    self_vol,
                    stack,
                    windows=eval_cfg.intensity.windows,
                    n_views=eval_cfg.prior.n_views,
                    view_kind=eval_cfg.prior.view_kind,
                    h1=eval_cfg.prior.H1,
                    include_matched_sections=False,
                )
        total_render_s += time.perf_counter() - t_render0

        t_s1_0 = time.perf_counter()
        s1 = run_stage1(
            model=model,
            stack=stack,
            view_set=view_set,
            matched_sections=matched_sections,
            cfg=eval_cfg,
            device=device,
            dtype=dtype,
            backend=backend,
        )
        total_stage1_s += time.perf_counter() - t_s1_0

        bucket_size = s1.bucket_size
        valid_cpu = torch.from_numpy(np.ascontiguousarray(stack.valid, dtype=np.bool_))
        _, padded_valid, _ = pad_to_bucket(
            torch.zeros((stack.num_slices, 1, stack.height, stack.width), dtype=torch.float32),
            valid_cpu,
            eval_cfg.runtime.size_buckets,
            patch_size,
        )
        padded_gt = _pad_gt_mask(phantom.gt_mask, bucket_size, eval_cfg.model.num_classes)
        soft_targets = compute_patch_soft_targets(padded_gt, patch_size)
        patch_valid = (
            compute_patch_soft_targets(
                padded_valid[:, None, :, :].to(torch.float32),
                patch_size,
            ).squeeze(-1)
            > 0.0
        )

        probs_patch = torch.sigmoid(torch.from_numpy(s1.logits)).numpy()
        valid_np = patch_valid.numpy()
        all_scores.append(probs_patch.max(axis=-1)[valid_np])
        all_targets.append((soft_targets.numpy().max(axis=-1) > 0.0)[valid_np])

        probs_up, ret_up = upsample_dense_maps(
            s1.logits,
            s1.retrieval,
            valid=stack.valid,
            grid_hw=s1.grid_hw,
            apply_sigmoid=True,
            orig_hw=s1.orig_hw,
            padded_hw=(bucket_size, bucket_size),
        )
        pred_any = (probs_up.max(axis=1) >= eval_cfg.stage2.threshold).astype(np.float32)
        gt_any = (phantom.gt_mask.max(axis=1) > 0.5).astype(np.float32)
        dices.append(dice_score(pred_any, gt_any))

        rois = group_3d_candidates(
            probs=probs_up,
            retrieval=ret_up,
            stack=stack,
            threshold=eval_cfg.stage2.threshold,
            min_slices=eval_cfg.stage2.min_slices,
            margin_mm=eval_cfg.stage2.margin_mm,
            retrieval_anomaly_threshold=eval_cfg.stage2.retrieval_anomaly_threshold,
            mode=prior_mode,
        )
        pred_rois_all.extend(rois)
        for d in phantom.defects:
            gt_entries_all.append(
                {
                    "part_id": stack.part_id,
                    "center_mm": d.center_mm,
                    "radius_mm": d.radius_mm,
                    "class_id": d.class_id,
                }
            )

    flat_scores = np.concatenate(all_scores, axis=0)
    flat_targets = np.concatenate(all_targets, axis=0)
    roi_metrics = evaluate_3d_roi_detection(
        pred_rois_all,
        gt_entries_all,
        n_parts=len(val_parts),
    )

    ms_per_slice = (total_stage1_s * 1000.0) / max(1, total_slices)
    render_ms_per_part = (total_render_s * 1000.0) / max(1, len(val_parts))

    return {
        "patch_auroc": float(patch_auroc(flat_scores, flat_targets)),
        "recall_at_1pct_fpr": float(recall_at_fpr(flat_scores, flat_targets, max_fpr=0.01)),
        "roi_recall": float(roi_metrics["recall"]),
        "roi_fp_per_part": float(roi_metrics["false_positives_per_part"]),
        "dice": float(np.mean(dices)) if dices else float("nan"),
        "stage1_ms_per_slice": float(ms_per_slice),
        "prior_render_ms_per_part": float(render_ms_per_part),
    }


def _aggregate_seed_metrics(runs: Sequence[dict[str, float]]) -> dict[str, dict[str, float]]:
    if not runs:
        return {}
    keys = list(runs[0].keys())
    return {k: _mean_std([r[k] for r in runs]) for k in keys}


def _fmt_ms(stat: dict[str, float], digits: int = 4) -> str:
    m, s = stat["mean"], stat["std"]
    if not math.isfinite(m):
        return "n/a"
    return f"{m:.{digits}f} ± {s:.{digits}f}"


def format_ablation_markdown(results: dict[str, Any]) -> str:
    """Format M6 / T-12 ablation results into a GitHub-flavored Markdown comparison report."""
    lines: list[str] = [
        "# Two-Tower SSL ViT Ablation Report (M6 / T-12)",
        "",
        f"- **Backbone**: `{results['provenance']['backbone']}` (`{results['provenance']['license']}`)",
        f"- **Backend / Dtype**: `{results['provenance']['backend']}` / `{results['provenance']['dtype']}`",
        f"- **Seeds**: `{results['seeds']}`",
        f"- **Train Parts ({len(results['train_part_ids'])})**: `{', '.join(results['train_part_ids'])}`",
        f"- **Val Parts ({len(results['val_part_ids'])})**: `{', '.join(results['val_part_ids'])}`",
        "",
        "## 1. Prior-Reliance Controls & Mode Comparison (T-12, §6.4)",
        "",
        "| Condition | Patch AUROC | Recall@1%FPR | 3D ROI Recall | FP / Part | Dice | Stage 1 (ms/slice) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    controls = results["prior_controls"]
    for name in CONTROL_CONDITIONS:
        if name not in controls:
            continue
        agg = controls[name]["aggregate"]
        lines.append(
            f"| `{name}` "
            f"| {_fmt_ms(agg['patch_auroc'])} "
            f"| {_fmt_ms(agg['recall_at_1pct_fpr'])} "
            f"| {_fmt_ms(agg['roi_recall'])} "
            f"| {_fmt_ms(agg['roi_fp_per_part'], digits=2)} "
            f"| {_fmt_ms(agg['dice'])} "
            f"| {_fmt_ms(agg['stage1_ms_per_slice'], digits=2)} |"
        )

    lines.extend(
        [
            "",
            "## 2. View-Count Sweep (N Views Pareto Curve, §6.3)",
            "",
            "| N Views | Total Macro Views (V = N + 3) | Patch AUROC | Recall@1%FPR | 3D ROI Recall | Dice | Stage 1 (ms/slice) | Prior Render (ms/part) |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )

    for n_key, entry in sorted(results["view_count_sweep"].items(), key=lambda kv: int(kv[0])):
        n_val = int(n_key)
        agg = entry["aggregate"]
        lines.append(
            f"| {n_val} | {n_val + 3} "
            f"| {_fmt_ms(agg['patch_auroc'])} "
            f"| {_fmt_ms(agg['recall_at_1pct_fpr'])} "
            f"| {_fmt_ms(agg['roi_recall'])} "
            f"| {_fmt_ms(agg['dice'])} "
            f"| {_fmt_ms(agg['stage1_ms_per_slice'], digits=2)} "
            f"| {_fmt_ms(agg['prior_render_ms_per_part'], digits=2)} |"
        )

    lines.append("")
    return "\n".join(lines)


def run_ablations(
    cfg: TwoTowerConfig,
    *,
    output_dir: str | Path | None = None,
    n_views_list: Sequence[int] = DEFAULT_N_VIEWS_SWEEP,
    seeds: Sequence[int] | None = None,
    n_parts: int = 6,
    shape: tuple[int, int, int] = (16, 64, 64),
    val_fraction: float = 0.34,
    epochs: int = 2,
    pretrained: bool = False,
    backend: str | None = None,
    config_path: str | Path | None = None,
    train_parts: Sequence[SyntheticPhantom] | None = None,
    val_parts: Sequence[SyntheticPhantom] | None = None,
    reuse_backbone: FrozenDINOBackbone | None = None,
) -> dict[str, Any]:
    """Run M6 view-count sweep and T-12 prior-reliance controls, writing JSON + Markdown tables.

    Controls (T-12, §6.4):
      - `full_nominal`: Full two-tower model with matching nominal prior.
      - `no_tower1`: `use_tower1=False` (`adapters={}`, R-AD-2) with retrained heads.
      - `wrong_part_tower1`: Full two-tower model evaluated with a different part's prior.
      - `self_topology`: Self-Topology Mode (`mode="self"`, scan outer envelope prior).

    View-count sweep (§6.3):
      - Evaluates `n_views` across `n_views_list` (default `(0, 4, 8, 16, 32)`).
    """
    if train_parts is None or val_parts is None:
        all_parts = generate_phantom_dataset(n_parts=n_parts, seed=0, shape=shape)
        tr_parts, va_parts = _split_parts(all_parts, val_fraction=val_fraction, seed=0)
    else:
        tr_parts = list(train_parts)
        va_parts = list(val_parts)
        tr_ids = {p.stack.part_id for p in tr_parts}
        va_ids = {p.stack.part_id for p in va_parts}
        assert tr_ids.isdisjoint(va_ids), f"Part-level split leakage: {tr_ids & va_ids}"

    seed_list = [int(s) for s in (seeds if seeds is not None else cfg.train.seeds)]
    if not seed_list:
        raise ValueError("seeds must contain at least one seed.")

    views_sweep = [int(n) for n in n_views_list]
    if any(n < 0 for n in views_sweep):
        raise ValueError(f"All view counts in n_views_list must be >= 0, got {views_sweep}.")

    exec_backend = select_device(prefer=backend or cfg.runtime.backend, task="train")
    torch_device = get_torch_device(exec_backend)
    dtype = resolve_dtype(exec_backend, prefer_dtype=cfg.runtime.dtype)

    bb = (
        reuse_backbone
        if reuse_backbone is not None
        else FrozenDINOBackbone(cfg.model.backbone, pretrained=pretrained)
    )
    bb.to(torch_device)
    bb.eval()

    provenance = build_provenance(
        backend=exec_backend,
        dtype=dtype,
        backbone=bb.model_name,
        license_id=backbone_license(bb.model_name),
        config_path=config_path,
    ).to_dict()

    wrong_pool: list[SyntheticPhantom] = list(va_parts) if len(va_parts) >= 2 else list(tr_parts) + list(va_parts)

    nominal_cfg = _clone_config(cfg, prior={"mode": "nominal"})
    self_cfg = _clone_config(cfg, prior={"mode": "self"})

    control_runs: dict[str, list[dict[str, float]]] = {name: [] for name in CONTROL_CONDITIONS}
    sweep_runs: dict[int, list[dict[str, float]]] = {n: [] for n in views_sweep}

    for seed in seed_list:
        logger.info("Running ablations for seed=%d", seed)

        # 1. Full Nominal Two-Tower Model
        full_model = _train_model_for_condition(
            bb,
            tr_parts,
            nominal_cfg,
            use_tower1=True,
            seed=seed,
            epochs=epochs,
            device=torch_device,
            dtype=dtype,
            backend=exec_backend,
        )
        control_runs["full_nominal"].append(
            _evaluate_condition(
                full_model,
                va_parts,
                nominal_cfg,
                device=torch_device,
                dtype=dtype,
                backend=exec_backend,
                prior_mode="nominal",
            )
        )

        # 2. Wrong-Part Tower 1 Control (same trained model, mismatched part prior)
        control_runs["wrong_part_tower1"].append(
            _evaluate_condition(
                full_model,
                va_parts,
                nominal_cfg,
                device=torch_device,
                dtype=dtype,
                backend=exec_backend,
                prior_mode="nominal",
                wrong_part_pool=wrong_pool,
            )
        )

        # 3. View-Count Sweep N in n_views_list (evaluated with cached macro K/V & pruning enabled)
        for n_views in views_sweep:
            sweep_cfg = _clone_config(nominal_cfg, prior={"n_views": n_views})
            sweep_runs[n_views].append(
                _evaluate_condition(
                    full_model,
                    va_parts,
                    sweep_cfg,
                    device=torch_device,
                    dtype=dtype,
                    backend=exec_backend,
                    prior_mode="nominal",
                )
            )

        # 4. No-Tower-1 Control (use_tower1=False, adapters={}, retrained heads per R-AD-2)
        no_t1_model = _train_model_for_condition(
            bb,
            tr_parts,
            nominal_cfg,
            use_tower1=False,
            seed=seed,
            epochs=epochs,
            device=torch_device,
            dtype=dtype,
            backend=exec_backend,
        )
        control_runs["no_tower1"].append(
            _evaluate_condition(
                no_t1_model,
                va_parts,
                nominal_cfg,
                device=torch_device,
                dtype=dtype,
                backend=exec_backend,
                prior_mode="nominal",
            )
        )

        # 5. Self-Topology Mode Comparison (R-IN-5, §6.2)
        self_model = _train_model_for_condition(
            bb,
            tr_parts,
            self_cfg,
            use_tower1=True,
            seed=seed,
            epochs=epochs,
            device=torch_device,
            dtype=dtype,
            backend=exec_backend,
        )
        control_runs["self_topology"].append(
            _evaluate_condition(
                self_model,
                va_parts,
                self_cfg,
                device=torch_device,
                dtype=dtype,
                backend=exec_backend,
                prior_mode="self",
            )
        )

    results: dict[str, Any] = {
        "milestone": "M6",
        "seeds": seed_list,
        "n_views_list": views_sweep,
        "train_part_ids": sorted({p.stack.part_id for p in tr_parts}),
        "val_part_ids": sorted({p.stack.part_id for p in va_parts}),
        "provenance": provenance,
        "prior_controls": {
            name: {
                "per_seed": control_runs[name],
                "aggregate": _aggregate_seed_metrics(control_runs[name]),
            }
            for name in CONTROL_CONDITIONS
        },
        "view_count_sweep": {
            str(n_views): {
                "n_views": int(n_views),
                "total_macro_views": int(n_views + 3),
                "per_seed": sweep_runs[n_views],
                "aggregate": _aggregate_seed_metrics(sweep_runs[n_views]),
            }
            for n_views in views_sweep
        },
    }

    markdown = format_ablation_markdown(results)
    results["markdown"] = markdown

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        json_path = out / "ablation_results.json"
        md_path = out / "ablation_report.md"
        with json_path.open("w", encoding="utf-8") as handle:
            json.dump({k: v for k, v in results.items() if k != "markdown"}, handle, indent=2)
        md_path.write_text(markdown, encoding="utf-8")
        results["json_path"] = str(json_path)
        results["markdown_path"] = str(md_path)
        logger.info("Wrote ablation JSON to %s and Markdown table to %s", json_path, md_path)

    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run M6 view-count sweep and T-12 prior-reliance control ablations."
    )
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    parser.add_argument(
        "--n-views",
        type=int,
        nargs="+",
        default=list(DEFAULT_N_VIEWS_SWEEP),
        help="View counts N to sweep (default: 0 4 8 16 32).",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Override config seeds.")
    parser.add_argument("--n-parts", type=int, default=6, help="Number of synthetic parts.")
    parser.add_argument(
        "--shape",
        type=int,
        nargs=3,
        default=(16, 64, 64),
        metavar=("S", "H", "W"),
        help="Synthetic phantom shape (S H W).",
    )
    parser.add_argument("--epochs", type=int, default=2, help="Training epochs per condition per seed.")
    parser.add_argument("--backend", type=str, default=None, help="Override runtime.backend.")
    parser.add_argument("--backbone", type=str, default=None, help="Override model.backbone.")
    parser.add_argument("--h1", type=int, default=None, help="Override prior.H1 macro view size.")
    parser.add_argument("--size-buckets", type=int, nargs="+", default=None, help="Override runtime.size_buckets.")
    parser.add_argument("--slice-batch", type=int, default=None, help="Override runtime.slice_batch.")
    parser.add_argument("--no-pretrained", action="store_true", help="Do not download pretrained backbone weights.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/ablations",
        help="Output directory for ablation_results.json and ablation_report.md.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)

    cfg = load_config(args.config)
    overrides: dict[str, Any] = {}
    if args.backend is not None:
        overrides.setdefault("runtime", {})["backend"] = args.backend
    if args.size_buckets is not None:
        overrides.setdefault("runtime", {})["size_buckets"] = list(args.size_buckets)
    if args.slice_batch is not None:
        overrides.setdefault("runtime", {})["slice_batch"] = int(args.slice_batch)
    if args.backbone is not None:
        overrides.setdefault("model", {})["backbone"] = args.backbone
    if args.h1 is not None:
        overrides.setdefault("prior", {})["H1"] = int(args.h1)
    if overrides:
        cfg = _clone_config(cfg, **overrides)

    return run_ablations(
        cfg=cfg,
        output_dir=args.output_dir,
        n_views_list=args.n_views,
        seeds=args.seeds,
        n_parts=args.n_parts,
        shape=tuple(int(x) for x in args.shape),
        epochs=args.epochs,
        pretrained=not args.no_pretrained,
        backend=args.backend,
        config_path=args.config,
    )


if __name__ == "__main__":
    main()
