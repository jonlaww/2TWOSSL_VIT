from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from twotower.backend.device import build_provenance
from twotower.backend.precision import autocast_context, module_param_dtype
from twotower.backend.runtime import resolve_torch_runtime
from twotower.config import TwoTowerConfig, load_config, with_overrides
from twotower.data.batching import pad_stack
from twotower.data.dataset import assert_disjoint_parts, load_npz_dataset, load_npz_stacks
from twotower.data.intensity import iter_slice_batches
from twotower.data.schema import SliceStack
from twotower.data.synthetic import CLASS_NAMES, SyntheticPhantom, generate_phantom_dataset
from twotower.metrics.aggregate import mean_std
from twotower.metrics.detection import patch_auroc, recall_at_fpr
from twotower.metrics.segmentation import patch_targets
from twotower.model.backbone import FrozenDINOBackbone, backbone_license
from twotower.retrieval.memory_bank import MemoryBankBaseline

logger = logging.getLogger("twotower.scripts.baseline")


def extract_stack_patch_features(
    backbone: FrozenDINOBackbone,
    stack: SliceStack,
    cfg: TwoTowerConfig,
    device: torch.device,
    dtype: torch.dtype,
    backend: str = "cpu",
) -> tuple[torch.Tensor, int]:
    """Extract final-layer frozen SSL patch features with the two-tower preprocessing (R-HD-3).

    Returns:
        `(features [S, M, D] fp32 CPU, bucket_size)`.
    """
    padded = pad_stack(stack, cfg, backbone.patch_size)
    param_dtype = module_param_dtype(backbone)
    chunks: list[torch.Tensor] = []
    with torch.no_grad(), autocast_context(backend, dtype):
        for live, _valid, n_real in iter_slice_batches(padded.live, padded.valid, cfg.runtime.slice_batch):
            feats = backbone.forward_plain(live.to(device=device, dtype=param_dtype))  # [B, M, D]
            chunks.append(feats[:n_real].to(device="cpu", dtype=torch.float32))
    return torch.cat(chunks, dim=0).contiguous(), padded.bucket_size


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
    assert_disjoint_parts(good_ids, eval_ids)

    exec_backend, torch_device, dtype = resolve_torch_runtime(
        backend or cfg.runtime.backend, cfg.runtime.dtype
    )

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
        feats, bucket_size = extract_stack_patch_features(
            bb,
            stack,
            cfg,
            device=torch_device,
            dtype=dtype,
            backend=exec_backend,
        )
        no_defects = np.zeros((stack.num_slices, 1, stack.height, stack.width), dtype=np.float32)
        _, valid_mask = patch_targets(no_defects, stack.valid, bucket_size, bb.patch_size)
        valid_feats = feats[valid_mask]
        if valid_feats.numel() > 0:
            good_feature_chunks.append(valid_feats)

    if not good_feature_chunks:
        raise ValueError("No valid patches extracted from good_stacks.")
    all_good_features = torch.cat(good_feature_chunks, dim=0)

    # Extract evaluation features and soft targets once
    eval_entries: list[dict[str, Any]] = []
    for phantom in eval_phantoms:
        feats, bucket_size = extract_stack_patch_features(
            bb,
            phantom.stack,
            cfg,
            device=torch_device,
            dtype=dtype,
            backend=exec_backend,
        )
        soft_targets, valid_mask = patch_targets(
            phantom.gt_mask, phantom.stack.valid, bucket_size, bb.patch_size
        )
        eval_entries.append(
            {
                "features": feats,
                "valid_mask": valid_mask,
                "soft_targets": soft_targets,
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
        "patch_auroc": mean_std([r["patch_auroc"] for r in per_seed]),
        "recall_at_1pct_fpr": mean_std([r["recall_at_1pct_fpr"] for r in per_seed]),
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

    cfg = with_overrides(
        load_config(args.config),
        runtime={"backend": args.backend, "size_buckets": args.size_buckets, "slice_batch": args.slice_batch},
        model={"backbone": args.backbone},
        baseline={"bank_size": args.bank_size},
    )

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
        good_stacks = [replace(p.stack, part_id=f"good_{p.stack.part_id}") for p in good_phantoms]
        eval_phantoms = generate_phantom_dataset(
            n_parts=args.n_eval,
            seed=200,
            shape=shape,
        )
    else:
        if args.good_dir is None or args.eval_dir is None:
            raise ValueError("Both --good-dir and --eval-dir must be specified when not using --synthetic.")
        good_stacks = load_npz_stacks(args.good_dir)
        eval_phantoms = load_npz_dataset(args.eval_dir, num_classes=cfg.model.num_classes)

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
