from __future__ import annotations

import argparse
import json
import logging
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from twotower.backend.device import build_provenance, get_torch_device, select_device
from twotower.backend.precision import autocast_context, resolve_dtype
from twotower.config import TwoTowerConfig, load_config
from twotower.data.intensity import apply_window_map, iter_slice_batches, pad_to_bucket
from twotower.data.path_a import load_path_a_file
from twotower.data.schema import SliceStack
from twotower.data.synthetic import (
    CLASS_NAMES,
    SyntheticPhantom,
    generate_phantom_dataset,
)
from twotower.metrics.detection import patch_auroc, recall_at_fpr
from twotower.metrics.segmentation import compute_patch_soft_targets
from twotower.model.backbone import FrozenDINOBackbone, backbone_license
from twotower.retrieval.memory_bank import MemoryBankBaseline

logger = logging.getLogger("twotower.scripts.baseline")


def _mean_std(values: Sequence[float]) -> dict[str, float]:
    finite = [float(v) for v in values if math.isfinite(float(v))]
    if not finite:
        return {"mean": float("nan"), "std": float("nan")}
    arr = np.asarray(finite, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=0)),
    }


def extract_stack_patch_features(
    backbone: FrozenDINOBackbone,
    stack: SliceStack,
    cfg: TwoTowerConfig,
    device: torch.device | str,
    dtype: torch.dtype,
    backend: str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int], int]:
    """Extract final-layer frozen SSL patch features `[S, M, D]` using the shared pipeline preprocessing (R-HD-3).

    Uses the identical 3-window intensity map, static size buckets, and fixed micro-batch size
    as the two-tower model (R-DT-3, R-DT-4, R-HD-3).

    Returns:
        `(features [S, M, D] fp32 CPU, valid_patch_mask [S, M] bool CPU, grid_hw, bucket_size)`.
    """
    torch_device = torch.device(device)
    patch_size = backbone.patch_size
    slice_batch = cfg.runtime.slice_batch

    first_param = next(backbone.parameters(), None)
    if first_param is not None and first_param.device != torch_device:
        backbone.to(torch_device)
    param_dtype = first_param.dtype if first_param is not None else torch.float32

    mapped = apply_window_map(stack.values, cfg.intensity.windows, normalize_imagenet=True)
    live_cpu = torch.from_numpy(np.ascontiguousarray(mapped, dtype=np.float32))
    valid_cpu = torch.from_numpy(np.ascontiguousarray(stack.valid, dtype=np.bool_))

    padded_live, padded_valid, _ = pad_to_bucket(
        live_cpu,
        valid_cpu,
        cfg.runtime.size_buckets,
        patch_size,
    )
    bucket_size = int(padded_live.shape[-1])
    grid_hw = (bucket_size // patch_size, bucket_size // patch_size)

    patch_valid = (
        compute_patch_soft_targets(
            padded_valid[:, None, :, :].to(torch.float32),
            patch_size,
        ).squeeze(-1)
        > 0.0
    )

    chunks: list[torch.Tensor] = []
    backbone.eval()
    with torch.no_grad(), autocast_context(backend, dtype):
        for batch_live, _batch_valid, n_real in iter_slice_batches(
            padded_live,
            padded_valid,
            slice_batch,
        ):
            live_dev = batch_live.to(device=torch_device, dtype=param_dtype)
            feats = backbone.forward_plain(live_dev)  # [slice_batch, M, D]
            chunks.append(feats[:n_real].detach().to(device="cpu", dtype=torch.float32))

    features = torch.cat(chunks, dim=0).contiguous()
    return features, patch_valid, grid_hw, bucket_size


def _pad_gt_mask(gt_mask: np.ndarray, bucket_size: int) -> torch.Tensor:
    arr = np.asarray(gt_mask, dtype=np.float32)
    s, k, h, w = arr.shape
    padded = np.zeros((s, k, bucket_size, bucket_size), dtype=np.float32)
    padded[:, :, :h, :w] = arr
    return torch.from_numpy(padded)


def run_memory_bank_baseline(
    good_stacks: Sequence[SliceStack],
    eval_phantoms: Sequence[SyntheticPhantom],
    cfg: TwoTowerConfig,
    *,
    seeds: Sequence[int] | None = None,
    pretrained: bool = False,
    backend: str | None = None,
    bank_size: int | None = None,
    use_faiss: bool = False,
    output_path: str | Path | None = None,
    save_bank_path: str | Path | None = None,
    config_path: str | Path | None = None,
    backbone: FrozenDINOBackbone | None = None,
) -> dict[str, Any]:
    """Fit and evaluate `MemoryBankBaseline` across seeds and emit an M2 JSON report (R-HD-3, M2)."""
    if not good_stacks:
        raise ValueError("good_stacks must be non-empty.")
    if not eval_phantoms:
        raise ValueError("eval_phantoms must be non-empty.")

    good_ids = {s.part_id for s in good_stacks}
    eval_ids = {p.stack.part_id for p in eval_phantoms}
    assert good_ids.isdisjoint(eval_ids), (
        f"Good-part bank and evaluation parts must have disjoint part_ids (R-TR-5), overlap={good_ids & eval_ids}"
    )

    # Resolve PyTorch device (fallback to train priority if 'mlx' auto-selected)
    selected = select_device(prefer=backend or cfg.runtime.backend, task="infer")
    try:
        torch_device = get_torch_device(selected)
        exec_backend = selected
    except RuntimeError:
        exec_backend = select_device(prefer=None, task="train")
        torch_device = get_torch_device(exec_backend)
    dtype = resolve_dtype(exec_backend, prefer_dtype=cfg.runtime.dtype)

    bb = backbone if backbone is not None else FrozenDINOBackbone(cfg.model.backbone, pretrained=pretrained)
    bb.to(torch_device)
    bb.eval()

    provenance = build_provenance(
        backend=exec_backend,
        dtype=dtype,
        backbone=bb.model_name,
        license_id=backbone_license(bb.model_name),
        config_path=config_path,
    ).to_dict()

    # Extract good-part features once (backbone is frozen & deterministic)
    good_feature_chunks: list[torch.Tensor] = []
    for stack in good_stacks:
        feats, valid_mask, _, _ = extract_stack_patch_features(
            bb,
            stack,
            cfg,
            device=torch_device,
            dtype=dtype,
            backend=exec_backend,
        )
        valid_feats = feats[valid_mask]
        if valid_feats.numel() > 0:
            good_feature_chunks.append(valid_feats)

    if not good_feature_chunks:
        raise ValueError("No valid patches extracted from good_stacks.")
    all_good_features = torch.cat(good_feature_chunks, dim=0)

    # Extract evaluation features and soft targets once
    eval_entries: list[dict[str, Any]] = []
    patch_size = bb.patch_size
    for phantom in eval_phantoms:
        feats, valid_mask, grid_hw, bucket_size = extract_stack_patch_features(
            bb,
            phantom.stack,
            cfg,
            device=torch_device,
            dtype=dtype,
            backend=exec_backend,
        )
        padded_gt = _pad_gt_mask(phantom.gt_mask, bucket_size)
        soft_targets = compute_patch_soft_targets(padded_gt, patch_size)  # [S, M, K]
        eval_entries.append(
            {
                "part_id": phantom.stack.part_id,
                "features": feats,
                "valid_mask": valid_mask,
                "soft_targets": soft_targets,
                "grid_hw": grid_hw,
                "bucket_size": bucket_size,
            }
        )

    seed_list = [int(s) for s in (seeds if seeds is not None else cfg.train.seeds)]
    if not seed_list:
        raise ValueError("seeds must contain at least one seed.")
    resolved_bank_size = int(bank_size if bank_size is not None else cfg.baseline.bank_size)

    per_seed: list[dict[str, Any]] = []
    saved_bank: str | None = None

    for idx, seed in enumerate(seed_list):
        bank = MemoryBankBaseline(
            bank_size=resolved_bank_size,
            use_faiss=use_faiss,
            seed=seed,
        )
        bank.fit(all_good_features.to(device=torch_device))

        if idx == 0 and save_bank_path is not None:
            bank.save(save_bank_path)
            saved_bank = str(save_bank_path)

        scores_all: list[np.ndarray] = []
        targets_all: list[np.ndarray] = []
        per_class_targets: dict[int, list[np.ndarray]] = {}

        for entry in eval_entries:
            feats_dev = entry["features"].to(device=torch_device)
            scores_t = bank.score(feats_dev).detach().to(device="cpu", dtype=torch.float32)  # [S, M]
            valid_np = entry["valid_mask"].numpy()
            soft_np = entry["soft_targets"].numpy()  # [S, M, K]

            scores_valid = scores_t.numpy()[valid_np]
            any_target = (soft_np.max(axis=-1) > 0.0)[valid_np]
            scores_all.append(scores_valid)
            targets_all.append(any_target)

            for c_idx in range(soft_np.shape[-1]):
                per_class_targets.setdefault(c_idx, []).append((soft_np[..., c_idx] > 0.0)[valid_np])

        flat_scores = np.concatenate(scores_all, axis=0)
        flat_targets = np.concatenate(targets_all, axis=0)

        auroc_val = float(patch_auroc(flat_scores, flat_targets))
        rec1_val = float(recall_at_fpr(flat_scores, flat_targets, max_fpr=0.01))

        per_class_metrics: dict[str, dict[str, float]] = {}
        for c_idx, tgt_list in sorted(per_class_targets.items()):
            c_name = CLASS_NAMES[c_idx] if c_idx < len(CLASS_NAMES) else f"class_{c_idx}"
            c_tgts = np.concatenate(tgt_list, axis=0)
            per_class_metrics[c_name] = {
                "patch_auroc": float(patch_auroc(flat_scores, c_tgts)),
                "recall_at_1pct_fpr": float(recall_at_fpr(flat_scores, c_tgts, max_fpr=0.01)),
            }

        per_seed.append(
            {
                "seed": seed,
                "bank_entries": int(bank.num_entries),
                "total_nominal_patches": int(all_good_features.shape[0]),
                "patch_auroc": auroc_val,
                "recall_at_1pct_fpr": rec1_val,
                "per_class": per_class_metrics,
            }
        )

    aggregate = {
        "patch_auroc": _mean_std([r["patch_auroc"] for r in per_seed]),
        "recall_at_1pct_fpr": _mean_std([r["recall_at_1pct_fpr"] for r in per_seed]),
    }

    report: dict[str, Any] = {
        "milestone": "M2",
        "backbone": bb.model_name,
        "bank_size_limit": resolved_bank_size,
        "n_good_parts": len(good_stacks),
        "n_eval_parts": len(eval_phantoms),
        "good_part_ids": sorted(good_ids),
        "eval_part_ids": sorted(eval_ids),
        "seeds": seed_list,
        "aggregate": aggregate,
        "per_seed": per_seed,
        "saved_bank": saved_bank,
        "provenance": provenance,
    }

    if output_path is not None:
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
        report["report_path"] = str(dest)

    logger.info(
        "M2 Memory-Bank Baseline (%d seeds) | Patch AUROC=%.4f ± %.4f | Recall@1%%FPR=%.4f ± %.4f",
        len(seed_list),
        aggregate["patch_auroc"]["mean"],
        aggregate["patch_auroc"]["std"],
        aggregate["recall_at_1pct_fpr"]["mean"],
        aggregate["recall_at_1pct_fpr"]["std"],
    )
    return report


def _load_good_dir(good_dir: str | Path) -> list[SliceStack]:
    root = Path(good_dir)
    files = sorted(root.glob("*.npz"))
    if not files:
        raise ValueError(f"No .npz files found in {root}.")
    return [load_path_a_file(p) for p in files]


def _load_eval_dir(eval_dir: str | Path, num_classes: int = 3) -> list[SyntheticPhantom]:
    import trimesh

    root = Path(eval_dir)
    files = sorted(root.glob("*.npz"))
    if not files:
        raise ValueError(f"No .npz files found in {root}.")
    parts: list[SyntheticPhantom] = []
    for path in files:
        stack = load_path_a_file(path)
        with np.load(path, allow_pickle=False) as archive:
            gt_mask = (
                np.asarray(archive["gt_mask"], dtype=np.float32)
                if "gt_mask" in archive
                else np.zeros((stack.num_slices, num_classes, stack.height, stack.width), dtype=np.float32)
            )
            nom_vol = (
                np.asarray(archive["nominal_volume"], dtype=np.float32)
                if "nominal_volume" in archive
                else stack.values[:, 0, :, :].copy()
            )
        parts.append(
            SyntheticPhantom(
                stack=stack,
                nominal_volume=nom_vol,
                nominal_mesh=trimesh.creation.box(extents=(1.0, 1.0, 1.0)),
                gt_mask=gt_mask,
                gt_instance_mask=np.zeros(stack.shape, dtype=np.int32),
                defects=[],
            )
        )
    return parts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate training-free Memory-Bank Baseline (PatchCore / AnomalyDINO-style, M2, R-HD-3)."
    )
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic good & defective phantoms.")
    parser.add_argument("--good-dir", type=str, default=None, help="Directory of defect-free .npz parts.")
    parser.add_argument("--eval-dir", type=str, default=None, help="Directory of defective eval .npz parts.")
    parser.add_argument("--n-good", type=int, default=4, help="Number of synthetic good parts for the bank.")
    parser.add_argument("--n-eval", type=int, default=4, help="Number of synthetic defective eval parts.")
    parser.add_argument(
        "--shape",
        type=int,
        nargs=3,
        default=(16, 64, 64),
        metavar=("S", "H", "W"),
        help="Synthetic volume shape (S H W).",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Seeds for coreset evaluation.")
    parser.add_argument("--bank-size", type=int, default=None, help="Override baseline.bank_size.")
    parser.add_argument("--use-faiss", action="store_true", help="Use faiss-cpu if available.")
    parser.add_argument("--backend", type=str, default=None, help="Override runtime.backend.")
    parser.add_argument("--backbone", type=str, default=None, help="Override model.backbone.")
    parser.add_argument("--size-buckets", type=int, nargs="+", default=None, help="Override runtime.size_buckets.")
    parser.add_argument("--slice-batch", type=int, default=None, help="Override runtime.slice_batch.")
    parser.add_argument("--no-pretrained", action="store_true", help="Do not download pretrained backbone weights.")
    parser.add_argument("--save-bank", type=str, default=None, help="Optional .safetensors path to save bank.")
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/baseline_report.json",
        help="Output JSON report path.",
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
    if args.bank_size is not None:
        overrides.setdefault("baseline", {})["bank_size"] = int(args.bank_size)
    if overrides:
        dumped = cfg.model_dump()
        for sec, vals in overrides.items():
            dumped[sec].update(vals)
        cfg = TwoTowerConfig.model_validate(dumped)

    if args.synthetic or (args.good_dir is None and args.eval_dir is None):
        shape = tuple(int(x) for x in args.shape)
        good_phantoms = generate_phantom_dataset(
            n_parts=args.n_good,
            seed=100,
            shape=shape,
            n_pores=0,
            n_inclusions=0,
            n_surface=0,
        )
        # Ensure globally distinct part_ids between good and eval sets
        good_stacks = [
            SliceStack(
                values=p.stack.values,
                z=p.stack.z,
                thickness=p.stack.thickness,
                spacing=p.stack.spacing,
                valid=p.stack.valid,
                part_id=f"good_{p.stack.part_id}",
            )
            for p in good_phantoms
        ]
        eval_phantoms = generate_phantom_dataset(
            n_parts=args.n_eval,
            seed=200,
            shape=shape,
        )
    else:
        if args.good_dir is None or args.eval_dir is None:
            raise ValueError("Both --good-dir and --eval-dir must be specified when not using --synthetic.")
        good_stacks = _load_good_dir(args.good_dir)
        eval_phantoms = _load_eval_dir(args.eval_dir, num_classes=cfg.model.num_classes)

    return run_memory_bank_baseline(
        good_stacks=good_stacks,
        eval_phantoms=eval_phantoms,
        cfg=cfg,
        seeds=args.seeds,
        pretrained=not args.no_pretrained,
        backend=args.backend,
        bank_size=args.bank_size,
        use_faiss=args.use_faiss,
        output_path=args.output,
        save_bank_path=args.save_bank,
        config_path=args.config,
    )


if __name__ == "__main__":
    main()
