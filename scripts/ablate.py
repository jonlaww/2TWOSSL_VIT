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

from twotower.backend.device import build_provenance
from twotower.backend.precision import autocast_context, module_param_dtype
from twotower.backend.runtime import resolve_torch_runtime
from twotower.config import TwoTowerConfig, load_config, with_overrides
from twotower.data.dataset import assert_disjoint_parts, split_parts
from twotower.data.render_prior import render_configured_prior
from twotower.data.synthetic import SyntheticPhantom, generate_phantom_dataset
from twotower.metrics.aggregate import mean_std
from twotower.metrics.detection import evaluate_3d_roi_detection, patch_auroc, recall_at_fpr
from twotower.metrics.segmentation import dice_score, patch_targets
from twotower.model.backbone import FrozenDINOBackbone, backbone_license
from twotower.model.twotower import TwoTowerModel, combined_loss, make_cosine_warmup_scheduler
from twotower.pipeline.stage1 import run_stage1
from twotower.pipeline.stage2_grouping import group_3d_candidates, upsample_dense_maps
from twotower.training.parts import iter_train_batches, prepare_part, set_seed

logger = logging.getLogger("twotower.scripts.ablate")

DEFAULT_N_VIEWS_SWEEP: tuple[int, ...] = (0, 4, 8, 16, 32)
CONTROL_CONDITIONS: tuple[str, ...] = (
    "full_nominal",
    "no_tower1",
    "wrong_part_tower1",
    "self_topology",
)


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
    set_seed(seed)
    model = TwoTowerModel.from_config(cfg, use_tower1=use_tower1, backbone=backbone)
    model.to(device)
    if not use_tower1:
        assert len(model.adapters) == 0, "R-AD-2: No-Tower-1 ablation must have adapters={}."

    slice_batch = cfg.runtime.slice_batch
    param_dtype = module_param_dtype(backbone)
    prepared = [
        prepare_part(part, model, cfg, device=device, dtype=dtype, backend=backend) for part in train_parts
    ]

    steps_per_epoch = sum(part.num_batches(slice_batch) for part in prepared)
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
        for part_idx in order:
            part = prepared[part_idx]
            for batch in iter_train_batches(part, model, slice_batch, device):
                optimizer.zero_grad(set_to_none=True)
                with autocast_context(backend, dtype):
                    outputs = model.forward_slices(
                        live_imgs=batch.live.to(device=device, dtype=param_dtype),
                        z_mm=batch.z_mm,
                        prior=batch.prior,
                        return_retrieval=False,
                        grid_size=part.padded.grid_hw,
                        slice_valid=batch.slice_valid,
                    )
                    losses = combined_loss(
                        outputs["logits"],
                        batch.soft_targets,
                        lambda_cls=cfg.train.lambda_cls,
                        lambda_ref=0.0,
                        cls_mask=batch.cls_mask,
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
    eval_cfg = with_overrides(cfg, prior={"mode": prior_mode})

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

        t_render0 = time.perf_counter()
        view_set, matched_sections = None, None
        if model.use_tower1:
            if wrong_part_pool is not None:
                # Choose a guaranteed different part_id for Wrong-Part-Tower-1 control (T-12, §6.4)
                candidates = [p for p in wrong_part_pool if p.stack.part_id != stack.part_id]
                if not candidates:
                    raise ValueError(
                        "wrong_part_tower1 control requires at least one distinct part in wrong_part_pool."
                    )
                donor = candidates[idx % len(candidates)]
                same_grid = donor.nominal_volume.shape == stack.shape
                view_set, matched_sections = render_configured_prior(
                    stack if same_grid else donor.stack,
                    eval_cfg,
                    donor.nominal_volume,
                    include_matched_sections=same_grid,
                )
            else:
                view_set, matched_sections = render_configured_prior(stack, eval_cfg, phantom.nominal_volume)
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
        soft_targets, patch_valid = patch_targets(
            phantom.gt_mask, stack.valid, bucket_size, patch_size, eval_cfg.model.num_classes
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
    return {k: mean_std([r[k] for r in runs]) for k in keys}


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
        tr_parts, va_parts = split_parts(all_parts, val_fraction=val_fraction, seed=0)
    else:
        tr_parts = list(train_parts)
        va_parts = list(val_parts)
        assert_disjoint_parts({p.stack.part_id for p in tr_parts}, {p.stack.part_id for p in va_parts})

    seed_list = [int(s) for s in (seeds if seeds is not None else cfg.train.seeds)]
    if not seed_list:
        raise ValueError("seeds must contain at least one seed.")

    views_sweep = [int(n) for n in n_views_list]
    if any(n < 0 for n in views_sweep):
        raise ValueError(f"All view counts in n_views_list must be >= 0, got {views_sweep}.")

    exec_backend, torch_device, dtype = resolve_torch_runtime(
        backend or cfg.runtime.backend, cfg.runtime.dtype, task="train"
    )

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

    nominal_cfg = with_overrides(cfg, prior={"mode": "nominal"})
    self_cfg = with_overrides(cfg, prior={"mode": "self"})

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
            sweep_cfg = with_overrides(nominal_cfg, prior={"n_views": n_views})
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

    cfg = with_overrides(
        load_config(args.config),
        runtime={"backend": args.backend, "size_buckets": args.size_buckets, "slice_batch": args.slice_batch},
        model={"backbone": args.backbone},
        prior={"H1": args.h1},
    )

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
