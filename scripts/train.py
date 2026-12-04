from __future__ import annotations

import argparse
import json
import logging
import math
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import torch
from safetensors.torch import load_file as safetensors_load_file

from twotower.backend.compile import configure_compile_cache
from twotower.backend.device import build_provenance, get_torch_device, select_device
from twotower.backend.precision import autocast_context, resolve_dtype
from twotower.config import TwoTowerConfig, load_config
from twotower.data.intensity import (
    apply_window_map,
    iter_slice_batches,
    pad_slice_batch,
    pad_to_bucket,
)
from twotower.data.path_a import load_path_a_file
from twotower.data.render_prior import extract_self_topology_volume, render_prior_views
from twotower.data.schema import SliceStack, ViewSet
from twotower.data.synthetic import SyntheticPhantom, generate_phantom_dataset
from twotower.metrics.detection import patch_auroc, recall_at_fpr
from twotower.metrics.segmentation import compute_patch_soft_targets, dice_score
from twotower.mlx_port.export import export_weights_safetensors
from twotower.model.backbone import FrozenDINOBackbone, backbone_license
from twotower.model.refiner import build_refiner_crop
from twotower.model.tower1 import (
    PriorFeatures,
    encode_tower1_macro,
    encode_tower1_matched,
)
from twotower.model.tower2 import extract_prefix
from twotower.model.twotower import (
    PrefixCache,
    TwoTowerModel,
    combined_loss,
    make_cosine_warmup_scheduler,
)
from twotower.pipeline.stage1 import run_stage1
from twotower.pipeline.stage2_grouping import upsample_dense_maps

logger = logging.getLogger("twotower.scripts.train")

TPart = TypeVar("TPart")


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically (R-TR-6)."""
    s = int(seed)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def _extract_part_id(item: Any) -> str:
    if isinstance(item, SyntheticPhantom):
        return str(item.stack.part_id)
    if isinstance(item, SliceStack):
        return str(item.part_id)
    if isinstance(item, dict) and "part_id" in item:
        return str(item["part_id"])
    stack = getattr(item, "stack", None)
    if stack is not None and hasattr(stack, "part_id"):
        return str(stack.part_id)
    if hasattr(item, "part_id"):
        return str(item.part_id)
    raise TypeError(f"Cannot extract part_id from item of type {type(item).__name__}.")


def split_parts(
    parts: Sequence[TPart],
    val_fraction: float = 0.25,
    seed: int = 0,
) -> tuple[list[TPart], list[TPart]]:
    """Part-level train/validation split enforcing zero part_id overlap (R-TR-5).

    Slices or samples belonging to the same `part_id` are always kept together in either
    train or validation to prevent slice-level leakage.
    """
    if not parts:
        raise ValueError("parts must be non-empty.")
    if not math.isfinite(val_fraction) or val_fraction <= 0.0 or val_fraction >= 1.0:
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}.")

    grouped: dict[str, list[TPart]] = {}
    for item in parts:
        pid = _extract_part_id(item)
        grouped.setdefault(pid, []).append(item)

    unique_ids = sorted(grouped.keys())
    if len(unique_ids) < 2:
        raise ValueError(
            f"Part-level train/val split requires at least 2 distinct part_ids, got {len(unique_ids)}."
        )

    rng = random.Random(int(seed))
    shuffled_ids = list(unique_ids)
    rng.shuffle(shuffled_ids)

    n_val = max(1, min(len(shuffled_ids) - 1, round(len(shuffled_ids) * val_fraction)))
    val_id_set = set(shuffled_ids[:n_val])
    train_id_set = set(shuffled_ids[n_val:])

    # Mandatory R-TR-5 leakage guard: zero part_id overlap between train and val.
    assert train_id_set.isdisjoint(val_id_set), (
        f"Part-level split overlap detected: {train_id_set & val_id_set}"
    )

    train_items: list[TPart] = []
    val_items: list[TPart] = []
    for item in parts:
        pid = _extract_part_id(item)
        if pid in val_id_set:
            val_items.append(item)
        else:
            train_items.append(item)

    train_out_ids = {_extract_part_id(x) for x in train_items}
    val_out_ids = {_extract_part_id(x) for x in val_items}
    assert train_out_ids.isdisjoint(val_out_ids), "Part-level split invariant violated."
    return train_items, val_items


def save_checkpoint(
    model: TwoTowerModel,
    output_path: str | Path,
    metadata: dict[str, str] | None = None,
) -> Path:
    """Save model weights to `.safetensors` (preferred, D-2) or `.pt`."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.suffix.lower() == ".pt" or dest.suffix.lower() == ".pth":
        payload = {
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "metadata": dict(metadata or {}),
        }
        torch.save(payload, dest)
        return dest
    return export_weights_safetensors(model, dest, metadata=metadata, dtype="fp32")


def load_checkpoint(model: TwoTowerModel, weights_path: str | Path) -> dict[str, Any]:
    """Load model weights from `.safetensors` or `.pt`/`.pth` checkpoint."""
    path = Path(weights_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".safetensors":
        state_dict = safetensors_load_file(str(path), device="cpu")
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        return {"missing_keys": list(missing), "unexpected_keys": list(unexpected)}
    if suffix in (".pt", ".pth"):
        loaded = torch.load(str(path), map_location="cpu", weights_only=True)
        state_dict = loaded["state_dict"] if isinstance(loaded, dict) and "state_dict" in loaded else loaded
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        return {"missing_keys": list(missing), "unexpected_keys": list(unexpected)}
    raise ValueError(f"Unsupported checkpoint extension {suffix!r}; expected '.safetensors' or '.pt'.")


def _mean_std(values: Sequence[float]) -> dict[str, float]:
    finite = [float(v) for v in values if math.isfinite(float(v))]
    if not finite:
        return {"mean": float("nan"), "std": float("nan")}
    arr = np.asarray(finite, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=0)),
    }


def _backbone_param_dtype(model: TwoTowerModel) -> torch.dtype:
    first_param = next(model.backbone.parameters(), None)
    return first_param.dtype if first_param is not None else torch.float32


def _build_prior_for_phantom(
    phantom: SyntheticPhantom,
    cfg: TwoTowerConfig,
) -> tuple[ViewSet, np.ndarray | None]:
    if cfg.prior.mode == "nominal":
        return render_prior_views(
            phantom.nominal_volume,
            phantom.stack,
            windows=cfg.intensity.windows,
            n_views=cfg.prior.n_views,
            view_kind=cfg.prior.view_kind,
            h1=cfg.prior.H1,
            include_matched_sections=True,
        )
    self_vol = extract_self_topology_volume(phantom.stack, mu_nominal=cfg.prior.mu_nominal)
    return render_prior_views(
        self_vol,
        phantom.stack,
        windows=cfg.intensity.windows,
        n_views=cfg.prior.n_views,
        view_kind=cfg.prior.view_kind,
        h1=cfg.prior.H1,
        include_matched_sections=False,
    )


def _pad_gt_mask_to_bucket(
    gt_mask: np.ndarray,
    bucket_size: int,
    num_classes: int,
) -> torch.Tensor:
    """Zero-pad `[S, K, H, W]` ground-truth mask to `[S, num_classes, bucket_size, bucket_size]`."""
    arr = np.asarray(gt_mask, dtype=np.float32)
    if arr.ndim != 4:
        raise ValueError(f"gt_mask must have shape [S, K, H, W], got {arr.shape}.")
    num_slices, k_in, orig_h, orig_w = arr.shape
    padded = np.zeros((num_slices, num_classes, bucket_size, bucket_size), dtype=np.float32)
    k_copy = min(k_in, num_classes)
    padded[:, :k_copy, :orig_h, :orig_w] = arr[:, :k_copy, :orig_h, :orig_w]
    return torch.from_numpy(padded)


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


def _prepare_part_cache_item(
    phantom: SyntheticPhantom,
    model: TwoTowerModel,
    cfg: TwoTowerConfig,
    device: torch.device,
    dtype: torch.dtype,
    backend: str,
    prefix_cache: PrefixCache | None,
    cache_stats: dict[str, int],
) -> dict[str, Any]:
    """Precompute frozen Tower 1 features (R-T1-5) and optional prefix cache keys (R-TR-2) for a part."""
    stack = phantom.stack
    patch_size = model.backbone.patch_size
    slice_batch = cfg.runtime.slice_batch
    param_dtype = _backbone_param_dtype(model)

    live_mapped = apply_window_map(stack.values, cfg.intensity.windows, normalize_imagenet=True)
    live_cpu = torch.from_numpy(np.ascontiguousarray(live_mapped, dtype=np.float32))
    valid_cpu = torch.from_numpy(np.ascontiguousarray(stack.valid, dtype=np.bool_))
    padded_live, padded_valid, orig_hw = pad_to_bucket(
        live_cpu,
        valid_cpu,
        cfg.runtime.size_buckets,
        patch_size,
    )
    bucket_size = int(padded_live.shape[-1])
    grid_hw = (bucket_size // patch_size, bucket_size // patch_size)

    padded_gt = _pad_gt_mask_to_bucket(phantom.gt_mask, bucket_size, cfg.model.num_classes)
    soft_targets = compute_patch_soft_targets(padded_gt, patch_size)  # [S, M, K]
    patch_valid = (
        compute_patch_soft_targets(padded_valid[:, None, :, :].to(torch.float32), patch_size).squeeze(-1) > 0.0
    )  # [S, M]
    z_all = torch.from_numpy(np.ascontiguousarray(stack.z, dtype=np.float32))

    use_prior = bool(model.use_tower1 and len(model.inject_layers) > 0)
    macro_prior: PriorFeatures | None = None
    matched_batches: list[dict[str, Any] | None] = []
    prefix_keys: list[str] | None = None

    if use_prior:
        view_set, matched_sections = _build_prior_for_phantom(phantom, cfg)
        with torch.no_grad(), autocast_context(backend, dtype):
            macro_prior = encode_tower1_macro(
                model.backbone,
                view_set,
                model.inject_layers,
                cfg.model.R_max,
                device=device,
                dtype=dtype,
            ).to(device="cpu", dtype=torch.float32)

        padded_matched: torch.Tensor | None = None
        if matched_sections is not None and cfg.prior.mode == "nominal":
            matched_cpu = torch.from_numpy(np.ascontiguousarray(matched_sections, dtype=np.float32))
            padded_matched, _, _ = pad_to_bucket(
                matched_cpu,
                valid_cpu,
                cfg.runtime.size_buckets,
                patch_size,
            )

        first_inject = min(model.inject_layers)
        if prefix_cache is not None:
            bb_tag = model.backbone.model_name.replace(".", "_")
            prefix_keys = [
                f"{stack.part_id}_s{s_idx:04d}_{bb_tag}_b{bucket_size}_l{first_inject}"
                for s_idx in range(stack.num_slices)
            ]

        for b_idx, (batch_live, _batch_valid, n_real) in enumerate(
            iter_slice_batches(padded_live, padded_valid, slice_batch)
        ):
            start = b_idx * slice_batch
            end = start + n_real
            batch_z = torch.zeros((slice_batch,), dtype=torch.float32, device=device)
            batch_z[:n_real] = z_all[start:end].to(device=device)

            if padded_matched is not None:
                m_chunk, v_chunk, _ = pad_slice_batch(
                    padded_matched[start:end],
                    padded_valid[start:end],
                    slice_batch,
                )
                with torch.no_grad(), autocast_context(backend, dtype):
                    m_dict = encode_tower1_matched(
                        model.backbone,
                        m_chunk,
                        batch_z,
                        v_chunk,
                        model.inject_layers,
                        device=device,
                        dtype=dtype,
                    )
                # Store frozen matched features on CPU so multi-part training stays memory-safe
                matched_cpu_dict = {
                    "matched_tokens": {
                        layer: tok.detach().to(device="cpu", dtype=torch.float32)
                        for layer, tok in m_dict["matched_tokens"].items()
                    },
                    "matched_geom": m_dict["matched_geom"].detach().to(device="cpu", dtype=torch.float32),
                    "matched_view_types": m_dict["matched_view_types"].detach().to(device="cpu"),
                    "matched_mask": m_dict["matched_mask"].detach().to(device="cpu"),
                    "matched_retrieval_tokens": m_dict["matched_retrieval_tokens"].detach().to(
                        device="cpu", dtype=torch.float32
                    ),
                }
                matched_batches.append(matched_cpu_dict)
            else:
                matched_batches.append(None)

            # Populate prefix cache lazily on preparation (R-TR-2)
            if prefix_cache is not None and prefix_keys is not None:
                batch_slice_keys = prefix_keys[start:end]
                if all(k in prefix_cache for k in batch_slice_keys):
                    cache_stats["hits"] += n_real
                else:
                    cache_stats["misses"] += n_real
                    live_dev = batch_live.to(device=device, dtype=param_dtype)
                    with torch.no_grad(), autocast_context(backend, dtype):
                        pref = extract_prefix(
                            model.backbone,
                            live_dev,
                            first_inject,
                            grid_size=grid_hw,
                        )
                    for local_i, key in enumerate(batch_slice_keys):
                        if key not in prefix_cache:
                            stored = prefix_cache.put(key, pref[local_i])
                            if stored:
                                cache_stats["stored"] += 1
                            else:
                                cache_stats["skipped_budget"] += 1

    return {
        "phantom": phantom,
        "padded_live": padded_live,
        "padded_valid": padded_valid,
        "soft_targets": soft_targets,
        "patch_valid": patch_valid,
        "z_all": z_all,
        "orig_hw": orig_hw,
        "bucket_size": bucket_size,
        "grid_hw": grid_hw,
        "macro_prior": macro_prior,
        "matched_batches": matched_batches,
        "prefix_keys": prefix_keys,
    }


def _move_matched_dict(
    matched_cpu: dict[str, Any],
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    return {
        "matched_tokens": {
            layer: tok.to(device=device, dtype=dtype)
            for layer, tok in matched_cpu["matched_tokens"].items()
        },
        "matched_geom": matched_cpu["matched_geom"].to(device=device, dtype=torch.float32),
        "matched_view_types": matched_cpu["matched_view_types"].to(device=device),
        "matched_mask": matched_cpu["matched_mask"].to(device=device),
        "matched_retrieval_tokens": matched_cpu["matched_retrieval_tokens"].to(
            device=device, dtype=dtype
        ),
    }


def evaluate_model_on_phantoms(
    model: TwoTowerModel,
    phantoms: Sequence[SyntheticPhantom],
    cfg: TwoTowerConfig,
    device: torch.device | str,
    dtype: torch.dtype,
    backend: str = "cpu",
    *,
    prior_sources: Sequence[SyntheticPhantom] | None = None,
    use_refiner: bool = True,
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
        for idx, phantom in enumerate(phantoms):
            stack = phantom.stack
            prior_src = prior_sources[idx] if prior_sources is not None else phantom

            view_set: ViewSet | None = None
            matched_sections: np.ndarray | None = None
            if model.use_tower1:
                if cfg.prior.mode == "nominal":
                    view_set, matched_sections = render_prior_views(
                        prior_src.nominal_volume,
                        stack,
                        windows=cfg.intensity.windows,
                        n_views=cfg.prior.n_views,
                        view_kind=cfg.prior.view_kind,
                        h1=cfg.prior.H1,
                        include_matched_sections=True,
                    )
                else:
                    self_vol = extract_self_topology_volume(
                        prior_src.stack,
                        mu_nominal=cfg.prior.mu_nominal,
                    )
                    view_set, matched_sections = render_prior_views(
                        self_vol,
                        stack,
                        windows=cfg.intensity.windows,
                        n_views=cfg.prior.n_views,
                        view_kind=cfg.prior.view_kind,
                        h1=cfg.prior.H1,
                        include_matched_sections=False,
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
            valid_cpu = torch.from_numpy(np.ascontiguousarray(stack.valid, dtype=np.bool_))
            _, padded_valid, _ = pad_to_bucket(
                torch.zeros((stack.num_slices, 1, stack.height, stack.width), dtype=torch.float32),
                valid_cpu,
                cfg.runtime.size_buckets,
                patch_size,
            )
            padded_gt = _pad_gt_mask_to_bucket(phantom.gt_mask, bucket_size, cfg.model.num_classes)
            soft_targets = compute_patch_soft_targets(padded_gt, patch_size)  # [S, M, K]
            patch_valid = (
                compute_patch_soft_targets(
                    padded_valid[:, None, :, :].to(torch.float32),
                    patch_size,
                ).squeeze(-1)
                > 0.0
            )  # [S, M]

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

            if use_refiner:
                probs_up, _ret_up = upsample_dense_maps(
                    s1.logits,
                    s1.retrieval,
                    valid=stack.valid,
                    grid_hw=s1.grid_hw,
                    apply_sigmoid=True,
                    orig_hw=s1.orig_hw,
                    padded_hw=(bucket_size, bucket_size),
                )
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
                    max_crops=4,
                )
                if ref_batch is not None:
                    ref_in, ref_tgt, ref_msk = ref_batch
                    with torch.no_grad(), autocast_context(backend, dtype):
                        ref_logits = model.refiner(ref_in.to(device=torch_device, dtype=torch.float32))
                    ref_prob = torch.sigmoid(ref_logits.float()).cpu().numpy()
                    msk_np = ref_msk.numpy() > 0.5
                    tgt_np = ref_tgt.numpy()
                    if np.any(msk_np):
                        ref_dices.append(dice_score((ref_prob[msk_np] >= 0.5).astype(np.float32), tgt_np[msk_np]))
                else:
                    # Fallback slice-level Dice from upsampled maps
                    pred_any = (probs_up.max(axis=1) >= cfg.stage2.threshold).astype(np.float32)
                    gt_any = (phantom.gt_mask.max(axis=1) > 0.5).astype(np.float32)
                    ref_dices.append(dice_score(pred_any, gt_any))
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
    train_ids = {_extract_part_id(p) for p in train_parts}
    val_ids = {_extract_part_id(p) for p in val_parts}
    assert train_ids.isdisjoint(val_ids), (
        f"Train/val part_id overlap detected: {train_ids & val_ids}"
    )

    set_seed(seed)
    configure_compile_cache(cfg.runtime.compile_cache_dir)

    exec_backend = select_device(prefer=backend or cfg.runtime.backend, task="train")
    torch_device = get_torch_device(exec_backend)
    dtype = resolve_dtype(exec_backend, prefer_dtype=cfg.runtime.dtype)

    if reuse_backbone is not None:
        model = TwoTowerModel(
            backbone=reuse_backbone,
            inject_layers=cfg.model.inject_layers,
            heads=cfg.model.heads,
            tau_init=cfg.model.tau_init,
            num_classes=cfg.model.num_classes,
            use_tower1=use_tower1,
            retrieval_layer=cfg.heads.retrieval_layer,
        )
    else:
        model = TwoTowerModel.from_config(
            cfg,
            pretrained=pretrained,
            use_tower1=use_tower1,
            commercial=False,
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

    provenance = build_provenance(
        backend=exec_backend,
        dtype=dtype,
        backbone=model.backbone.model_name,
        license_id=backbone_license(model.backbone.model_name),
        weights_path=checkpoint_path,
        config_path=config_path,
    ).to_dict()

    prefix_cache: PrefixCache | None = None
    if use_prefix_cache and model.use_tower1 and len(model.inject_layers) > 0:
        cache_root = (
            Path(prefix_cache_dir)
            if prefix_cache_dir is not None
            else Path(cfg.runtime.compile_cache_dir).expanduser() / "prefix_cache"
        )
        prefix_cache = PrefixCache(cache_root, max_cache_gb=cfg.train.max_prefix_cache_gb)

    cache_stats: dict[str, int] = {"hits": 0, "misses": 0, "stored": 0, "skipped_budget": 0}
    prepared_train = [
        _prepare_part_cache_item(
            phantom,
            model,
            cfg,
            torch_device,
            dtype,
            exec_backend,
            prefix_cache,
            cache_stats,
        )
        for phantom in train_parts
    ]

    slice_batch = cfg.runtime.slice_batch
    steps_per_epoch = sum(
        math.ceil(item["phantom"].stack.num_slices / slice_batch) for item in prepared_train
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
        warmup_steps=cfg.train.warmup_steps,
    )

    use_grad_scaler = exec_backend == "cuda" and dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)

    param_dtype = _backbone_param_dtype(model)
    first_inject = min(model.inject_layers) if model.inject_layers else 0
    history: list[dict[str, float]] = []
    global_step = 0

    model.train()
    for epoch in range(epochs):
        part_order = list(range(len(prepared_train)))
        random.Random(seed + epoch * 997).shuffle(part_order)

        epoch_total_losses: list[float] = []
        epoch_cls_losses: list[float] = []
        epoch_ref_losses: list[float] = []

        for part_idx in part_order:
            item = prepared_train[part_idx]
            phantom: SyntheticPhantom = item["phantom"]
            stack = phantom.stack
            padded_live: torch.Tensor = item["padded_live"]
            padded_valid: torch.Tensor = item["padded_valid"]
            soft_targets: torch.Tensor = item["soft_targets"]
            patch_valid: torch.Tensor = item["patch_valid"]
            z_all: torch.Tensor = item["z_all"]
            grid_hw: tuple[int, int] = item["grid_hw"]
            bucket_size: int = item["bucket_size"]
            orig_hw: tuple[int, int] = item["orig_hw"]
            macro_prior_cpu: PriorFeatures | None = item["macro_prior"]
            matched_batches: list[dict[str, Any] | None] = item["matched_batches"]
            prefix_keys: list[str] | None = item["prefix_keys"]

            macro_prior_dev = (
                macro_prior_cpu.to(device=torch_device, dtype=param_dtype)
                if macro_prior_cpu is not None
                else None
            )

            for b_idx, (batch_live, _batch_valid, n_real) in enumerate(
                iter_slice_batches(padded_live, padded_valid, slice_batch)
            ):
                start = b_idx * slice_batch
                end = start + n_real

                batch_z = torch.zeros((slice_batch,), dtype=torch.float32, device=torch_device)
                batch_z[:n_real] = z_all[start:end].to(device=torch_device)

                slice_valid = torch.zeros((slice_batch,), dtype=torch.bool, device=torch_device)
                slice_valid[:n_real] = True

                num_patches = grid_hw[0] * grid_hw[1]
                batch_soft = torch.zeros(
                    (slice_batch, num_patches, cfg.model.num_classes),
                    dtype=torch.float32,
                    device=torch_device,
                )
                batch_soft[:n_real] = soft_targets[start:end].to(device=torch_device)

                batch_cls_mask = torch.zeros((slice_batch, num_patches), dtype=torch.bool, device=torch_device)
                batch_cls_mask[:n_real] = patch_valid[start:end].to(device=torch_device)

                batch_prior: PriorFeatures | None = macro_prior_dev
                if macro_prior_dev is not None and b_idx < len(matched_batches):
                    m_cpu = matched_batches[b_idx]
                    if m_cpu is not None:
                        batch_prior = macro_prior_dev.with_matched(
                            _move_matched_dict(m_cpu, torch_device, param_dtype)
                        )

                # Load cached prefix activations if available; otherwise run live_imgs (R-TR-2)
                batch_prefix: torch.Tensor | None = None
                live_dev: torch.Tensor | None = None
                if model.use_tower1 and prefix_cache is not None and prefix_keys is not None:
                    loaded_slices: list[torch.Tensor] = []
                    all_hit = True
                    for key in prefix_keys[start:end]:
                        cached = prefix_cache.get(key, device=torch_device, dtype=param_dtype)
                        if cached is None:
                            all_hit = False
                            break
                        loaded_slices.append(cached)
                    if all_hit and loaded_slices:
                        cache_stats["hits"] += n_real
                        t_seq, dim = loaded_slices[0].shape
                        batch_prefix = torch.zeros(
                            (slice_batch, t_seq, dim),
                            dtype=param_dtype,
                            device=torch_device,
                        )
                        batch_prefix[:n_real] = torch.stack(loaded_slices, dim=0)
                    else:
                        cache_stats["misses"] += n_real
                        live_dev = batch_live.to(device=torch_device, dtype=param_dtype)
                        with torch.no_grad(), autocast_context(exec_backend, dtype):
                            batch_prefix = extract_prefix(
                                model.backbone,
                                live_dev,
                                first_inject,
                                grid_size=grid_hw,
                            )
                        live_dev = None
                else:
                    live_dev = batch_live.to(device=torch_device, dtype=param_dtype)

                optimizer.zero_grad(set_to_none=True)
                with autocast_context(exec_backend, dtype):
                    outputs = model.forward_slices(
                        live_imgs=live_dev,
                        z_mm=batch_z,
                        prior=batch_prior,
                        prefix_tokens=batch_prefix,
                        retrieval_layer=cfg.heads.retrieval_layer,
                        return_retrieval=True,
                        grid_size=grid_hw,
                        slice_valid=slice_valid,
                    )

                    ref_batch = _extract_refiner_training_batch(
                        stack=stack,
                        gt_mask=phantom.gt_mask,
                        logits_batch=outputs["logits"],
                        retrieval_batch=outputs["retrieval"],
                        start_idx=start,
                        n_real=n_real,
                        grid_hw=grid_hw,
                        bucket_size=bucket_size,
                        orig_hw=orig_hw,
                    )
                    if ref_batch is not None and cfg.train.lambda_ref > 0.0:
                        ref_in, ref_tgt, ref_msk = ref_batch
                        ref_logits = model.refiner(ref_in.to(device=torch_device, dtype=param_dtype))
                        ref_targets_dev = ref_tgt.to(device=torch_device, dtype=torch.float32)
                        ref_mask_dev = ref_msk.to(device=torch_device, dtype=torch.float32)
                    else:
                        ref_logits = None
                        ref_targets_dev = None
                        ref_mask_dev = None

                    losses = combined_loss(
                        outputs["logits"],
                        batch_soft,
                        ref_logits=ref_logits,
                        ref_targets=ref_targets_dev,
                        lambda_cls=cfg.train.lambda_cls,
                        lambda_ref=cfg.train.lambda_ref,
                        cls_mask=batch_cls_mask,
                        ref_mask=ref_mask_dev,
                    )
                    loss_total = losses["total"]

                if use_grad_scaler:
                    scaler.scale(loss_total).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss_total.backward()
                    optimizer.step()
                scheduler.step()
                global_step += 1

                epoch_total_losses.append(float(loss_total.detach().cpu().item()))
                epoch_cls_losses.append(float(losses["cls"].detach().cpu().item()))
                epoch_ref_losses.append(float(losses["ref"].detach().cpu().item()))

        history.append(
            {
                "epoch": float(epoch + 1),
                "train_total_loss": float(np.mean(epoch_total_losses)),
                "train_cls_loss": float(np.mean(epoch_cls_losses)),
                "train_ref_loss": float(np.mean(epoch_ref_losses)),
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

    prefix_cache_bytes = prefix_cache.current_size_bytes() if prefix_cache is not None else 0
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
            "enabled": prefix_cache is not None,
            "bytes": int(prefix_cache_bytes),
            **cache_stats,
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
        key: _mean_std([run["val_metrics"][key] for run in per_seed])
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


def load_npz_dataset(data_dir: str | Path, num_classes: int = 3) -> list[SyntheticPhantom]:
    """Load real or pre-generated `.npz` parts from a directory into `SyntheticPhantom` containers."""
    import trimesh

    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")

    files = sorted(root.glob("*.npz"))
    if not files:
        raise ValueError(f"No .npz files found in {root}.")

    parts: list[SyntheticPhantom] = []
    for path in files:
        stack = load_path_a_file(path)
        with np.load(path, allow_pickle=False) as archive:
            if "gt_mask" in archive:
                gt_mask = np.asarray(archive["gt_mask"], dtype=np.float32)
            else:
                gt_mask = np.zeros((stack.num_slices, num_classes, stack.height, stack.width), dtype=np.float32)
            if "nominal_volume" in archive:
                nom_vol = np.asarray(archive["nominal_volume"], dtype=np.float32)
            else:
                nom_vol = stack.values[:, 0, :, :].copy()
            gt_inst = (
                np.asarray(archive["gt_instance_mask"], dtype=np.int32)
                if "gt_instance_mask" in archive
                else np.zeros(stack.shape, dtype=np.int32)
            )
        dummy_mesh = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
        parts.append(
            SyntheticPhantom(
                stack=stack,
                nominal_volume=nom_vol,
                nominal_mesh=dummy_mesh,
                gt_mask=gt_mask,
                gt_instance_mask=gt_inst,
                defects=[],
            )
        )
    return parts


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
    if args.mode is not None:
        overrides.setdefault("prior", {})["mode"] = args.mode
    if overrides:
        merged = cfg.model_dump()
        for sec, vals in overrides.items():
            merged[sec].update(vals)
        cfg = TwoTowerConfig.model_validate(merged)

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
