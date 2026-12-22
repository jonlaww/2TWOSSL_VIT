from __future__ import annotations

import argparse
import json
import logging
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from twotower.backend.compile import configure_compile_cache
from twotower.backend.device import build_provenance
from twotower.backend.precision import autocast_context, module_param_dtype
from twotower.backend.runtime import resolve_torch_runtime
from twotower.config import TwoTowerConfig, load_config, with_overrides
from twotower.data.dataset import assert_disjoint_parts, load_npz_dataset, split_parts
from twotower.data.render_prior import render_configured_prior
from twotower.data.schema import SliceStack
from twotower.data.synthetic import SyntheticPhantom, generate_phantom_dataset
from twotower.metrics.aggregate import mean_std
from twotower.metrics.detection import patch_auroc, recall_at_fpr
from twotower.metrics.segmentation import dice_score, patch_targets
from twotower.model.backbone import FrozenDINOBackbone, backbone_license
from twotower.model.checkpoint import save_checkpoint
from twotower.model.refiner import build_refiner_crop
from twotower.model.twotower import (
    PrefixCache,
    TwoTowerModel,
    combined_loss,
    make_cosine_warmup_scheduler,
)
from twotower.pipeline.stage1 import run_stage1
from twotower.pipeline.stage2_grouping import upsample_dense_maps
from twotower.training.parts import PreparedPart, iter_train_batches, prepare_part, set_seed
from twotower.training.prefix import PrefixStore

logger = logging.getLogger("twotower.scripts.train")

def _extract_refiner_training_batch(
    stack: SliceStack,
    gt_mask: np.ndarray,
    logits_batch: torch.Tensor,
    retrieval_batch: torch.Tensor,
    start_idx: int,
    n_real: int,
    grid_hw: tuple[int, int],
    bucket_size: int,
    orig_hw: tuple[int, int],
    *,
    crop_buckets: Sequence[int] = (64, 128, 256, 512),
    max_crops: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Build native-resolution 4-channel refiner crops and binary GT targets on CPU (R-S3-1, R-TR-3)."""
    orig_h, orig_w = orig_hw
    logits_np = logits_batch[:n_real].detach().to(device="cpu", dtype=torch.float32).numpy()
    ret_np = retrieval_batch[:n_real].detach().to(device="cpu", dtype=torch.float32).numpy()
    valid_slice = stack.valid[start_idx : start_idx + n_real]
    probs_up, ret_up = upsample_dense_maps(
        logits_np,
        ret_np,
        valid=valid_slice,
        grid_hw=grid_hw,
        apply_sigmoid=True,
        orig_hw=orig_hw,
        padded_hw=(bucket_size, bucket_size),
    )

    crops: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    chosen_bucket: int | None = None

    for local_s in range(n_real):
        if len(crops) >= max_crops:
            break
        global_s = start_idx + local_s
        gt_slice = gt_mask[global_s]  # [K, H, W]
        gt_any = (np.max(gt_slice, axis=0) > 0.5).astype(np.float32)  # [H, W]

        ys, xs = np.nonzero(gt_any > 0.5)
        if ys.size > 0:
            # Find dominant defect class on this slice for probability channel
            class_counts = gt_slice.reshape(gt_slice.shape[0], -1).sum(axis=1)
            cls_idx = min(int(np.argmax(class_counts)), probs_up.shape[1] - 1)
            pad_px = 12
            y0 = max(0, int(ys.min()) - pad_px)
            x0 = max(0, int(xs.min()) - pad_px)
            y1 = min(orig_h, int(ys.max()) + 1 + pad_px)
            x1 = min(orig_w, int(xs.max()) + 1 + pad_px)
        else:
            # Include a background center crop if no defect appears so refiner sees negatives too
            if local_s > 0:
                continue
            cls_idx = 0
            crop_h = min(orig_h, 64)
            crop_w = min(orig_w, 64)
            y0 = (orig_h - crop_h) // 2
            x0 = (orig_w - crop_w) // 2
            y1 = y0 + crop_h
            x1 = x0 + crop_w

        bbox_px = (y0, x0, y1, x1)
        raw_2d = stack.values[global_s, 0]
        prob_2d = probs_up[local_s, cls_idx]
        ret_2d = ret_up[local_s, 0]

        crop_4ch, (hc, wc) = build_refiner_crop(
            raw_2d,
            prob_2d,
            ret_2d,
            bbox_px=bbox_px,
            crop_buckets=crop_buckets,
        )
        b_sz = int(crop_4ch.shape[-1])
        if chosen_bucket is None:
            chosen_bucket = b_sz
        elif b_sz != chosen_bucket:
            # Keep static batch shape by aligning to the first crop's bucket size
            continue

        tgt = np.zeros((1, b_sz, b_sz), dtype=np.float32)
        tgt[0, :hc, :wc] = gt_any[y0:y1, x0:x1]

        msk = np.zeros((1, b_sz, b_sz), dtype=np.float32)
        msk[0, :hc, :wc] = stack.valid[global_s, y0:y1, x0:x1].astype(np.float32)

        crops.append(crop_4ch)
        targets.append(tgt)
        masks.append(msk)

    if not crops:
        return None

    return (
        torch.from_numpy(np.stack(crops, axis=0)),
        torch.from_numpy(np.stack(targets, axis=0)),
        torch.from_numpy(np.stack(masks, axis=0)),
    )


def evaluate_model_on_phantoms(
    model: TwoTowerModel,
    phantoms: Sequence[SyntheticPhantom],
    cfg: TwoTowerConfig,
    device: torch.device | str,
    dtype: torch.dtype,
    backend: str = "cpu",
) -> dict[str, float]:
    """Evaluate a `TwoTowerModel` on validation phantoms, computing patch AUROC, Recall@1%FPR, and Dice."""
    torch_device = torch.device(device)
    patch_size = model.backbone.patch_size

    all_scores: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    cls_losses: list[float] = []
    ref_dices: list[float] = []

    was_training = model.training
    model.eval()
    try:
        for phantom in phantoms:
            stack = phantom.stack
            view_set, matched_sections = (
                render_configured_prior(stack, cfg, phantom.nominal_volume)
                if model.use_tower1
                else (None, None)
            )
            s1 = run_stage1(
                model=model,
                stack=stack,
                view_set=view_set,
                matched_sections=matched_sections,
                cfg=cfg,
                device=torch_device,
                dtype=dtype,
                backend=backend,
            )

            bucket_size = s1.bucket_size
            soft_targets, patch_valid = patch_targets(
                phantom.gt_mask, stack.valid, bucket_size, patch_size, cfg.model.num_classes
            )

            logits_t = torch.from_numpy(s1.logits)
            loss_dict = combined_loss(
                logits_t,
                soft_targets,
                lambda_cls=cfg.train.lambda_cls,
                lambda_ref=0.0,
                cls_mask=patch_valid,
            )
            cls_losses.append(float(loss_dict["cls"].item()))

            probs_patch = torch.sigmoid(logits_t).numpy()  # [S, M, K]
            valid_np = patch_valid.numpy()
            # Aggregate anomaly score per valid patch as max class probability across classes
            patch_score = probs_patch.max(axis=-1)[valid_np]
            patch_target = (soft_targets.numpy().max(axis=-1) > 0.0)[valid_np]
            all_scores.append(patch_score)
            all_targets.append(patch_target)

            ref_batch = _extract_refiner_training_batch(
                stack=stack,
                gt_mask=phantom.gt_mask,
                logits_batch=logits_t,
                retrieval_batch=torch.from_numpy(s1.retrieval),
                start_idx=0,
                n_real=stack.num_slices,
                grid_hw=s1.grid_hw,
                bucket_size=bucket_size,
                orig_hw=s1.orig_hw,
            )
            # Never None for a whole stack: slice 0 contributes a background crop when it has no defect.
            assert ref_batch is not None
            ref_in, ref_tgt, ref_msk = ref_batch
            with torch.no_grad(), autocast_context(backend, dtype):
                ref_logits = model.refiner(ref_in.to(device=torch_device, dtype=torch.float32))
            ref_prob = torch.sigmoid(ref_logits.float()).cpu().numpy()
            msk_np = ref_msk.numpy() > 0.5
            if np.any(msk_np):
                pred = (ref_prob[msk_np] >= 0.5).astype(np.float32)
                ref_dices.append(dice_score(pred, ref_tgt.numpy()[msk_np]))
    finally:
        if was_training:
            model.train()

    scores_cat = np.concatenate(all_scores, axis=0) if all_scores else np.zeros((1,), dtype=np.float32)
    targets_cat = np.concatenate(all_targets, axis=0) if all_targets else np.zeros((1,), dtype=np.bool_)

    return {
        "val_cls_loss": float(np.mean(cls_losses)) if cls_losses else float("nan"),
        "patch_auroc": float(patch_auroc(scores_cat, targets_cat)),
        "recall_at_1pct_fpr": float(recall_at_fpr(scores_cat, targets_cat, max_fpr=0.01)),
        "refiner_dice": float(np.mean(ref_dices)) if ref_dices else float("nan"),
    }


def _train_epoch(
    model: TwoTowerModel,
    parts: Sequence[PreparedPart],
    part_keys: Sequence[list[str]],
    prefix_store: PrefixStore | None,
    cfg: TwoTowerConfig,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    *,
    order: Sequence[int],
    device: torch.device,
    dtype: torch.dtype,
    backend: str,
) -> dict[str, list[float]]:
    """Run one optimizer step per slice micro-batch and return the per-step loss values."""
    param_dtype = module_param_dtype(model.backbone)
    step_losses: dict[str, list[float]] = {"total": [], "cls": [], "ref": []}

    for part_idx in order:
        part = parts[part_idx]
        padded = part.padded
        for batch in iter_train_batches(part, model, cfg.runtime.slice_batch, device):
            # Resume from cached prefix activations when a store is in use (R-TR-2).
            prefix = prefix_store.load(part, part_keys[part_idx], batch) if prefix_store else None
            live = batch.live.to(device=device, dtype=param_dtype) if prefix is None else None

            optimizer.zero_grad(set_to_none=True)
            with autocast_context(backend, dtype):
                outputs = model.forward_slices(
                    live_imgs=live,
                    z_mm=batch.z_mm,
                    prior=batch.prior,
                    prefix_tokens=prefix,
                    retrieval_layer=cfg.heads.retrieval_layer,
                    return_retrieval=True,
                    grid_size=padded.grid_hw,
                    slice_valid=batch.slice_valid,
                )
                ref_logits = ref_targets = ref_mask = None
                if cfg.train.lambda_ref > 0.0:
                    ref_batch = _extract_refiner_training_batch(
                        stack=part.phantom.stack,
                        gt_mask=part.phantom.gt_mask,
                        logits_batch=outputs["logits"],
                        retrieval_batch=outputs["retrieval"],
                        start_idx=batch.start,
                        n_real=batch.n_real,
                        grid_hw=padded.grid_hw,
                        bucket_size=padded.bucket_size,
                        orig_hw=padded.orig_hw,
                    )
                    if ref_batch is not None:
                        ref_in, ref_targets, ref_mask = ref_batch
                        ref_logits = model.refiner(ref_in.to(device=device, dtype=param_dtype))
                        ref_targets = ref_targets.to(device=device, dtype=torch.float32)
                        ref_mask = ref_mask.to(device=device, dtype=torch.float32)

                losses = combined_loss(
                    outputs["logits"],
                    batch.soft_targets,
                    ref_logits=ref_logits,
                    ref_targets=ref_targets,
                    lambda_cls=cfg.train.lambda_cls,
                    lambda_ref=cfg.train.lambda_ref,
                    cls_mask=batch.cls_mask,
                    ref_mask=ref_mask,
                )

            # A disabled GradScaler passes straight through to backward() and step().
            scaler.scale(losses["total"]).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            for name, values in step_losses.items():
                values.append(float(losses[name].detach().cpu().item()))
    return step_losses


def train_single_seed(
    train_parts: Sequence[SyntheticPhantom],
    val_parts: Sequence[SyntheticPhantom],
    cfg: TwoTowerConfig,
    seed: int,
    *,
    epochs: int = 3,
    pretrained: bool = False,
    use_tower1: bool = True,
    backend: str | None = None,
    use_prefix_cache: bool = True,
    prefix_cache_dir: str | Path | None = None,
    checkpoint_path: str | Path | None = None,
    config_path: str | Path | None = None,
    reuse_backbone: FrozenDINOBackbone | None = None,
) -> dict[str, Any]:
    """Train TwoTowerModel for one seed per R-TR-1..6 and return validation metrics & artifact metadata."""
    if not train_parts:
        raise ValueError("train_parts must be non-empty.")
    if not val_parts:
        raise ValueError("val_parts must be non-empty.")

    # Verify zero part_id leakage even when caller supplies pre-split sequences (R-TR-5)
    train_ids = {p.stack.part_id for p in train_parts}
    val_ids = {p.stack.part_id for p in val_parts}
    assert_disjoint_parts(train_ids, val_ids)

    set_seed(seed)
    configure_compile_cache(cfg.runtime.compile_cache_dir)

    exec_backend, torch_device, dtype = resolve_torch_runtime(
        backend or cfg.runtime.backend, cfg.runtime.dtype, task="train"
    )

    model = TwoTowerModel.from_config(
        cfg, pretrained=pretrained, use_tower1=use_tower1, backbone=reuse_backbone
    )
    model.to(torch_device)

    param_counts = model.parameter_counts()
    logger.info(
        "Seed %d | Model parameter counts (R-TR-1): trainable=%d frozen=%d total=%d "
        "(backbone=%d adapters=%d g1_mlp=%d g2_mlp=%d cls_head=%d refiner=%d)",
        seed,
        param_counts["trainable"],
        param_counts["frozen"],
        param_counts["total"],
        param_counts["backbone"],
        param_counts["adapters"],
        param_counts["g1_mlp"],
        param_counts["g2_mlp"],
        param_counts["cls_head"],
        param_counts["refiner"],
    )

    prepared = [
        prepare_part(part, model, cfg, device=torch_device, dtype=dtype, backend=exec_backend)
        for part in train_parts
    ]

    slice_batch = cfg.runtime.slice_batch
    prefix_store: PrefixStore | None = None
    part_keys: list[list[str]] = []
    if use_prefix_cache and model.use_tower1 and len(model.inject_layers) > 0:
        cache_root = (
            Path(prefix_cache_dir)
            if prefix_cache_dir is not None
            else Path(cfg.runtime.compile_cache_dir).expanduser() / "prefix_cache"
        )
        prefix_store = PrefixStore(
            PrefixCache(cache_root, max_cache_gb=cfg.train.max_prefix_cache_gb),
            model,
            slice_batch,
            device=torch_device,
            dtype=dtype,
            backend=exec_backend,
        )
        part_keys = [prefix_store.keys(part) for part in prepared]
        for part, keys in zip(prepared, part_keys, strict=True):
            prefix_store.populate(part, keys)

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
        warmup_steps=cfg.train.warmup_steps,
    )

    use_grad_scaler = exec_backend == "cuda" and dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)

    history: list[dict[str, float]] = []
    global_step = 0

    model.train()
    for epoch in range(epochs):
        order = list(range(len(prepared)))
        random.Random(seed + epoch * 997).shuffle(order)
        losses = _train_epoch(
            model,
            prepared,
            part_keys,
            prefix_store,
            cfg,
            optimizer,
            scheduler,
            scaler,
            order=order,
            device=torch_device,
            dtype=dtype,
            backend=exec_backend,
        )
        global_step += len(losses["total"])
        history.append(
            {
                "epoch": float(epoch + 1),
                "train_total_loss": float(np.mean(losses["total"])),
                "train_cls_loss": float(np.mean(losses["cls"])),
                "train_ref_loss": float(np.mean(losses["ref"])),
                "lr_adapter": float(optimizer.param_groups[0]["lr"]),
            }
        )

    val_metrics = evaluate_model_on_phantoms(
        model=model,
        phantoms=val_parts,
        cfg=cfg,
        device=torch_device,
        dtype=dtype,
        backend=exec_backend,
    )

    saved_ckpt: str | None = None
    if checkpoint_path is not None:
        ckpt_meta = {
            "seed": str(seed),
            "backbone": model.backbone.model_name,
            "mode": cfg.prior.mode,
            "use_tower1": str(use_tower1).lower(),
            "trainable_params": str(param_counts["trainable"]),
            "frozen_params": str(param_counts["frozen"]),
        }
        saved_ckpt = str(save_checkpoint(model, checkpoint_path, metadata=ckpt_meta))

    # Built after saving so weights_sha256 describes the checkpoint this run wrote.
    provenance = build_provenance(
        backend=exec_backend,
        dtype=dtype,
        backbone=model.backbone.model_name,
        license_id=backbone_license(model.backbone.model_name),
        weights_path=checkpoint_path,
        config_path=config_path,
    ).to_dict()

    return {
        "seed": int(seed),
        "epochs": int(epochs),
        "total_steps": int(global_step),
        "train_part_ids": sorted(train_ids),
        "val_part_ids": sorted(val_ids),
        "parameter_counts": param_counts,
        "history": history,
        "val_metrics": val_metrics,
        "prefix_cache": {
            "enabled": prefix_store is not None,
            "bytes": prefix_store.cache.current_size_bytes() if prefix_store is not None else 0,
            **(
                prefix_store.stats
                if prefix_store is not None
                else {"hits": 0, "misses": 0, "stored": 0, "skipped_budget": 0}
            ),
        },
        "checkpoint": saved_ckpt,
        "provenance": provenance,
    }


def train_multi_seed(
    parts: Sequence[SyntheticPhantom],
    cfg: TwoTowerConfig,
    *,
    seeds: Sequence[int] | None = None,
    val_fraction: float = 0.25,
    split_seed: int = 0,
    epochs: int = 3,
    pretrained: bool = False,
    use_tower1: bool = True,
    backend: str | None = None,
    use_prefix_cache: bool = True,
    prefix_cache_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    checkpoint_format: str = "safetensors",
    config_path: str | Path | None = None,
    reuse_backbone: FrozenDINOBackbone | None = None,
) -> dict[str, Any]:
    """Run part-split multi-seed training and aggregate mean ± std metrics (R-TR-1..6)."""
    train_parts, val_parts = split_parts(parts, val_fraction=val_fraction, seed=split_seed)
    seed_list = [int(s) for s in (seeds if seeds is not None else cfg.train.seeds)]
    if not seed_list:
        raise ValueError("seeds must contain at least one seed.")

    out_path = Path(output_dir) if output_dir is not None else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)

    # Share one frozen backbone across seeds to avoid redundant allocations (D-5)
    shared_bb = reuse_backbone
    if shared_bb is None:
        shared_bb = FrozenDINOBackbone(cfg.model.backbone, pretrained=pretrained)

    per_seed: list[dict[str, Any]] = []
    for seed in seed_list:
        ckpt_path: Path | None = None
        if out_path is not None:
            ext = ".pt" if checkpoint_format == "pt" else ".safetensors"
            ckpt_path = out_path / f"twotower_seed{seed}{ext}"

        res = train_single_seed(
            train_parts=train_parts,
            val_parts=val_parts,
            cfg=cfg,
            seed=seed,
            epochs=epochs,
            pretrained=pretrained,
            use_tower1=use_tower1,
            backend=backend,
            use_prefix_cache=use_prefix_cache,
            prefix_cache_dir=prefix_cache_dir,
            checkpoint_path=ckpt_path,
            config_path=config_path,
            reuse_backbone=shared_bb,
        )
        per_seed.append(res)

    metric_keys = ("val_cls_loss", "patch_auroc", "recall_at_1pct_fpr", "refiner_dice")
    aggregate = {
        key: mean_std([run["val_metrics"][key] for run in per_seed])
        for key in metric_keys
    }

    summary: dict[str, Any] = {
        "seeds": seed_list,
        "train_part_ids": per_seed[0]["train_part_ids"],
        "val_part_ids": per_seed[0]["val_part_ids"],
        "parameter_counts": per_seed[0]["parameter_counts"],
        "aggregate": aggregate,
        "per_seed": per_seed,
        "provenance": per_seed[0]["provenance"],
    }

    if out_path is not None:
        metrics_file = out_path / "train_metrics.json"
        with metrics_file.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
        summary["metrics_path"] = str(metrics_file)

    logger.info(
        "Multi-seed summary (%d seeds) | AUROC=%.4f ± %.4f | Recall@1%%FPR=%.4f ± %.4f | Dice=%.4f ± %.4f",
        len(seed_list),
        aggregate["patch_auroc"]["mean"],
        aggregate["patch_auroc"]["std"],
        aggregate["recall_at_1pct_fpr"]["mean"],
        aggregate["recall_at_1pct_fpr"]["std"],
        aggregate["refiner_dice"]["mean"],
        aggregate["refiner_dice"]["std"],
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train Two-Tower SSL ViT adapters, geometry MLPs, heads, and refiner (R-TR-1..6)."
    )
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    parser.add_argument("--synthetic", action="store_true", help="Generate synthetic phantom dataset.")
    parser.add_argument("--data-dir", type=str, default=None, help="Directory of .npz training parts.")
    parser.add_argument("--n-parts", type=int, default=8, help="Number of synthetic parts to generate.")
    parser.add_argument(
        "--shape",
        type=int,
        nargs=3,
        default=(16, 64, 64),
        metavar=("S", "H", "W"),
        help="Synthetic volume shape (S H W).",
    )
    parser.add_argument("--val-fraction", type=float, default=0.25, help="Fraction of parts for validation.")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs per seed.")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Override config seeds.")
    parser.add_argument("--backend", type=str, default=None, help="Override runtime.backend.")
    parser.add_argument("--backbone", type=str, default=None, help="Override model.backbone.")
    parser.add_argument("--h1", type=int, default=None, help="Override prior.H1 macro view size.")
    parser.add_argument("--mode", type=str, choices=("nominal", "self"), default=None, help="Override prior.mode.")
    parser.add_argument("--size-buckets", type=int, nargs="+", default=None, help="Override runtime.size_buckets.")
    parser.add_argument("--slice-batch", type=int, default=None, help="Override runtime.slice_batch.")
    parser.add_argument("--no-pretrained", action="store_true", help="Do not load pretrained backbone weights.")
    parser.add_argument("--no-tower1", action="store_true", help="Train with adapters={} (No-Tower-1 control).")
    parser.add_argument("--no-prefix-cache", action="store_true", help="Disable disk prefix activation cache.")
    parser.add_argument("--prefix-cache-dir", type=str, default=None, help="Prefix cache directory.")
    parser.add_argument(
        "--checkpoint-format",
        type=str,
        choices=("safetensors", "pt"),
        default="safetensors",
        help="Checkpoint serialization format.",
    )
    parser.add_argument("--output-dir", type=str, default="outputs/train", help="Directory for checkpoints & JSON.")
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)

    cfg = with_overrides(
        load_config(args.config),
        runtime={"backend": args.backend, "size_buckets": args.size_buckets, "slice_batch": args.slice_batch},
        model={"backbone": args.backbone},
        prior={"H1": args.h1, "mode": args.mode},
    )

    if args.synthetic or args.data_dir is None:
        parts = generate_phantom_dataset(
            n_parts=args.n_parts,
            seed=0,
            shape=tuple(int(x) for x in args.shape),
        )
    else:
        parts = load_npz_dataset(args.data_dir, num_classes=cfg.model.num_classes)

    return train_multi_seed(
        parts=parts,
        cfg=cfg,
        seeds=args.seeds,
        val_fraction=args.val_fraction,
        epochs=args.epochs,
        pretrained=not args.no_pretrained,
        use_tower1=not args.no_tower1,
        backend=args.backend,
        use_prefix_cache=not args.no_prefix_cache,
        prefix_cache_dir=args.prefix_cache_dir,
        output_dir=args.output_dir,
        checkpoint_format=args.checkpoint_format,
        config_path=args.config,
    )


if __name__ == "__main__":
    main()
