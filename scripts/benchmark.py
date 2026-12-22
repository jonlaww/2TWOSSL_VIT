from __future__ import annotations

import argparse
import gc
import json
import logging
import resource
import sys
import time
import tracemalloc
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from twotower.backend.device import (
    build_provenance,
    get_torch_device,
    is_available,
)
from twotower.backend.precision import autocast_context, module_param_dtype, resolve_dtype
from twotower.config import TwoTowerConfig, load_config, with_overrides
from twotower.data.batching import PaddedStack, pad_matched_sections, pad_stack, slice_batch_metadata
from twotower.data.intensity import iter_slice_batches, pad_slice_batch
from twotower.data.render_prior import render_configured_prior
from twotower.data.schema import SliceStack, ViewSet
from twotower.data.synthetic import generate_synthetic_phantom
from twotower.model.backbone import backbone_license
from twotower.model.tower1 import encode_tower1_macro, encode_tower1_matched
from twotower.model.twotower import TwoTowerModel

logger = logging.getLogger("twotower.scripts.benchmark")

CANDIDATE_BACKENDS: tuple[str, ...] = ("cpu", "mps", "cuda", "tpu")


def detect_available_backends(
    candidates: Sequence[str] = CANDIDATE_BACKENDS,
) -> list[str]:
    """Return the subset of candidate PyTorch backends available on this host."""
    return [b for b in candidates if is_available(b)]


def _sync_device(device: torch.device) -> None:
    dev_type = device.type
    if dev_type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    elif dev_type == "mps":
        mps_mod = getattr(torch, "mps", None)
        if mps_mod is not None and hasattr(mps_mod, "synchronize"):
            mps_mod.synchronize()
    elif dev_type == "tpu":
        tpu_mod = getattr(torch, "tpu", None)
        if tpu_mod is not None and hasattr(tpu_mod, "synchronize"):
            tpu_mod.synchronize()
            return
        try:
            import torch_xla.core.xla_model as xm  # type: ignore[import-not-found]

            xm.mark_step()
        except (ImportError, RuntimeError, AttributeError) as exc:
            logger.debug("TPU synchronization unavailable: %s", exc)


def _process_rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes; Linux reports KiB
    if sys.platform == "darwin":
        return float(usage) / (1024.0 * 1024.0)
    return float(usage) / 1024.0


def _reset_memory_tracker(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    elif device.type == "mps":
        mps_mod = getattr(torch, "mps", None)
        if mps_mod is not None and hasattr(mps_mod, "empty_cache"):
            mps_mod.empty_cache()


def _read_peak_memory_mb(device: torch.device, tracemalloc_peak_bytes: int) -> float:
    if device.type == "cuda" and torch.cuda.is_available():
        return float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
    if device.type == "mps":
        mps_mod = getattr(torch, "mps", None)
        cur = 0.0
        drv = 0.0
        if mps_mod is not None:
            if hasattr(mps_mod, "current_allocated_memory"):
                cur = float(mps_mod.current_allocated_memory()) / (1024.0 * 1024.0)
            if hasattr(mps_mod, "driver_allocated_memory"):
                drv = float(mps_mod.driver_allocated_memory()) / (1024.0 * 1024.0)
        if cur > 0.0 or drv > 0.0:
            return max(cur, drv)
    # Fallback for CPU / TPU host memory
    tm_mb = float(tracemalloc_peak_bytes) / (1024.0 * 1024.0)
    return max(tm_mb, _process_rss_mb())


def _profile_stage1_once(
    model: TwoTowerModel,
    padded: PaddedStack,
    padded_matched: torch.Tensor | None,
    view_set: ViewSet,
    cfg: TwoTowerConfig,
    device: torch.device,
    dtype: torch.dtype,
    backend: str,
) -> dict[str, float]:
    """Run one timed Stage 1 pass separating macro K/V encoding from the slice micro-batch loop."""
    slice_batch = cfg.runtime.slice_batch
    param_dtype = module_param_dtype(model.backbone)
    with torch.no_grad(), autocast_context(backend, dtype):
        # Phase 1: Macro encoding + macro K/V cache projection (amortized 1/S across slices)
        _sync_device(device)
        t_macro0 = time.perf_counter()
        prior_features = encode_tower1_macro(
            model.backbone,
            view_set,
            model.inject_layers,
            cfg.model.R_max,
            device=device,
            dtype=dtype,
        )
        base_provider = model.build_prior_provider(
            prior_features,
            batch_size=slice_batch,
            training=False,
        )
        base_provider.precompute_macro_kv(model.inject_layers)
        _sync_device(device)
        macro_ms = (time.perf_counter() - t_macro0) * 1000.0

        # Phase 2: Per-slice loop (matched encoding + Tower 2 + classification & retrieval heads)
        _sync_device(device)
        t_slice0 = time.perf_counter()
        for b_idx, (batch_live, _batch_valid, n_real) in enumerate(
            iter_slice_batches(padded.live, padded.valid, slice_batch)
        ):
            start = b_idx * slice_batch
            end = start + n_real
            batch_z, slice_valid = slice_batch_metadata(padded.z, start, n_real, slice_batch, device)
            live_dev = batch_live.to(device=device, dtype=param_dtype)

            if padded_matched is not None:
                m_chunk, v_chunk, _ = pad_slice_batch(
                    padded_matched[start:end],
                    padded.valid[start:end],
                    slice_batch,
                )
                matched_dict = encode_tower1_matched(
                    model.backbone,
                    m_chunk,
                    batch_z,
                    v_chunk,
                    model.inject_layers,
                    device=device,
                    dtype=dtype,
                )
                batch_prior = base_provider.with_matched_batch(
                    matched_dict,
                    batch_size=slice_batch,
                    slice_valid=slice_valid,
                )
            else:
                batch_prior = base_provider.with_matched_batch(
                    None,
                    batch_size=slice_batch,
                    slice_valid=slice_valid,
                )

            _ = model.forward_slices(
                live_dev,
                batch_z,
                batch_prior,
                retrieval_layer=cfg.heads.retrieval_layer,
                return_retrieval=True,
                grid_size=padded.grid_hw,
                slice_valid=slice_valid,
            )
        _sync_device(device)
        slice_loop_ms = (time.perf_counter() - t_slice0) * 1000.0

    num_slices = int(padded.live.shape[0])
    total_ms = macro_ms + slice_loop_ms
    return {
        "macro_encode_ms": float(macro_ms),
        "macro_amortized_ms_per_slice": float(macro_ms / max(1, num_slices)),
        "slice_loop_ms": float(slice_loop_ms),
        "slice_ms_per_slice": float(slice_loop_ms / max(1, num_slices)),
        "total_ms": float(total_ms),
        "total_ms_per_slice": float(total_ms / max(1, num_slices)),
    }


def benchmark_backend(
    backend: str,
    cfg: TwoTowerConfig,
    *,
    stack: SliceStack | None = None,
    view_set: ViewSet | None = None,
    matched_sections: np.ndarray | None = None,
    model: TwoTowerModel | None = None,
    pretrained: bool = False,
    shape: tuple[int, int, int] = (16, 64, 64),
    warmup: int = 1,
    iters: int = 3,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Profile Stage 1 latency, macro K/V amortization, and peak memory on a single backend (M6)."""
    if not is_available(backend):
        return {
            "backend": backend,
            "available": False,
            "status": "unavailable",
        }

    torch_device = get_torch_device(backend)
    dtype = resolve_dtype(backend, prefer_dtype=cfg.runtime.dtype)

    if stack is None or view_set is None:
        phantom = generate_synthetic_phantom(shape=shape, seed=0)
        stack = phantom.stack
        view_set, matched_sections = render_configured_prior(stack, cfg, phantom.nominal_volume)

    bench_model = model if model is not None else TwoTowerModel.from_config(cfg, pretrained=pretrained)
    bench_model.to(torch_device)
    bench_model.eval()

    provenance = build_provenance(
        backend=backend,
        dtype=dtype,
        backbone=bench_model.backbone.model_name,
        license_id=backbone_license(bench_model.backbone.model_name),
        config_path=config_path,
    ).to_dict()

    patch_size = bench_model.backbone.patch_size
    padded = pad_stack(stack, cfg, patch_size)
    padded_matched = (
        pad_matched_sections(matched_sections, stack, cfg, patch_size)
        if matched_sections is not None and cfg.prior.mode == "nominal"
        else None
    )

    # Warmup passes
    for _ in range(max(0, warmup)):
        _profile_stage1_once(
            bench_model,
            padded,
            padded_matched,
            view_set,
            cfg,
            torch_device,
            dtype,
            backend,
        )

    _reset_memory_tracker(torch_device)
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    else:
        tracemalloc.reset_peak()

    runs: list[dict[str, float]] = []
    for _ in range(max(1, iters)):
        runs.append(
            _profile_stage1_once(
                bench_model,
                padded,
                padded_matched,
                view_set,
                cfg,
                torch_device,
                dtype,
                backend,
            )
        )

    _, tm_peak = tracemalloc.get_traced_memory()
    if not was_tracing:
        tracemalloc.stop()
    peak_mem_mb = _read_peak_memory_mb(torch_device, tm_peak)

    def _avg(key: str) -> float:
        return float(np.mean([r[key] for r in runs]))

    def _std(key: str) -> float:
        return float(np.std([r[key] for r in runs], ddof=0))

    return {
        "backend": backend,
        "available": True,
        "status": "ok",
        "dtype": provenance["dtype"],
        "device_name": provenance["device_name"],
        "backbone": bench_model.backbone.model_name,
        "mode": cfg.prior.mode,
        "num_slices": int(stack.num_slices),
        "bucket_size": padded.bucket_size,
        "slice_batch": int(cfg.runtime.slice_batch),
        "n_views": int(cfg.prior.n_views),
        "r_max": int(cfg.model.R_max),
        "iters": int(max(1, iters)),
        "macro_encode_ms_mean": _avg("macro_encode_ms"),
        "macro_encode_ms_std": _std("macro_encode_ms"),
        "macro_amortized_ms_per_slice": _avg("macro_amortized_ms_per_slice"),
        "slice_ms_per_slice_mean": _avg("slice_ms_per_slice"),
        "slice_ms_per_slice_std": _std("slice_ms_per_slice"),
        "total_ms_per_slice_mean": _avg("total_ms_per_slice"),
        "total_ms_per_slice_std": _std("total_ms_per_slice"),
        "total_ms_mean": _avg("total_ms"),
        "peak_memory_mb": float(peak_mem_mb),
        "provenance": provenance,
    }


def format_benchmark_markdown(results: dict[str, Any]) -> str:
    """Format M6 multi-backend latency and peak-memory profiling results as Markdown."""
    lines: list[str] = [
        "# Two-Tower SSL ViT Backend Benchmark Report (M6)",
        "",
        f"- **Backbone**: `{results['backbone']}`",
        (
            f"- **Mode**: `{results['mode']}` | **Slices (S)**: `{results['num_slices']}` "
            f"| **N Views**: `{results['n_views']}` | **Slice Batch**: `{results['slice_batch']}`"
        ),
        "",
        "| Backend | Status | Dtype | Device | Total (ms/slice) | Slice Loop (ms/slice) | Macro Encode (ms) | Macro Amortized (ms/slice) | Peak Memory (MB) |",
        "| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]

    for entry in results["backends"]:
        if not entry.get("available", False):
            lines.append(
                f"| `{entry['backend']}` | unavailable | — | — | — | — | — | — | — |"
            )
            continue
        lines.append(
            f"| `{entry['backend']}` | ok | `{entry['dtype']}` | {entry['device_name']} "
            f"| {entry['total_ms_per_slice_mean']:.2f} ± {entry['total_ms_per_slice_std']:.2f} "
            f"| {entry['slice_ms_per_slice_mean']:.2f} ± {entry['slice_ms_per_slice_std']:.2f} "
            f"| {entry['macro_encode_ms_mean']:.2f} "
            f"| {entry['macro_amortized_ms_per_slice']:.2f} "
            f"| {entry['peak_memory_mb']:.1f} |"
        )

    lines.append("")
    return "\n".join(lines)


def run_benchmarks(
    cfg: TwoTowerConfig,
    *,
    backends: Sequence[str] | None = None,
    include_unavailable: bool = True,
    shape: tuple[int, int, int] = (16, 64, 64),
    warmup: int = 1,
    iters: int = 3,
    pretrained: bool = False,
    output_dir: str | Path | None = None,
    config_path: str | Path | None = None,
    model: TwoTowerModel | None = None,
) -> dict[str, Any]:
    """Benchmark latency and peak memory across all available (or specified) backends (M6)."""
    if backends is not None:
        target_backends = list(backends)
    else:
        target_backends = (
            list(CANDIDATE_BACKENDS)
            if include_unavailable
            else detect_available_backends(CANDIDATE_BACKENDS)
        )

    phantom = generate_synthetic_phantom(shape=shape, seed=0)
    stack = phantom.stack
    view_set, matched_sections = render_configured_prior(stack, cfg, phantom.nominal_volume)

    shared_model = model
    if shared_model is None and any(is_available(b) for b in target_backends):
        shared_model = TwoTowerModel.from_config(cfg, pretrained=pretrained, use_tower1=True)

    entries: list[dict[str, Any]] = []
    for backend in target_backends:
        logger.info("Benchmarking backend=%s", backend)
        entry = benchmark_backend(
            backend=backend,
            cfg=cfg,
            stack=stack,
            view_set=view_set,
            matched_sections=matched_sections,
            model=shared_model,
            pretrained=pretrained,
            shape=shape,
            warmup=warmup,
            iters=iters,
            config_path=config_path,
        )
        entries.append(entry)

    results: dict[str, Any] = {
        "milestone": "M6",
        "backbone": shared_model.backbone.model_name if shared_model is not None else cfg.model.backbone,
        "mode": cfg.prior.mode,
        "num_slices": int(stack.num_slices),
        "shape": [int(x) for x in shape],
        "n_views": int(cfg.prior.n_views),
        "slice_batch": int(cfg.runtime.slice_batch),
        "available_backends": [e["backend"] for e in entries if e.get("available")],
        "backends": entries,
    }

    markdown = format_benchmark_markdown(results)
    results["markdown"] = markdown

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        json_path = out / "benchmark_results.json"
        md_path = out / "benchmark_report.md"
        with json_path.open("w", encoding="utf-8") as handle:
            json.dump({k: v for k, v in results.items() if k != "markdown"}, handle, indent=2)
        md_path.write_text(markdown, encoding="utf-8")
        results["json_path"] = str(json_path)
        results["markdown_path"] = str(md_path)
        logger.info("Wrote benchmark JSON to %s and Markdown summary to %s", json_path, md_path)

    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark Two-Tower SSL ViT latency (ms/slice, macro amortization) and peak memory per backend (M6)."
    )
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    parser.add_argument(
        "--backends",
        type=str,
        nargs="+",
        choices=CANDIDATE_BACKENDS,
        default=None,
        help="Backends to benchmark (defaults to probing cpu, mps, cuda, tpu).",
    )
    parser.add_argument(
        "--shape",
        type=int,
        nargs=3,
        default=(16, 64, 64),
        metavar=("S", "H", "W"),
        help="Synthetic phantom volume shape (S H W).",
    )
    parser.add_argument("--warmup", type=int, default=1, help="Warmup iterations per backend.")
    parser.add_argument("--iters", type=int, default=3, help="Timed iterations per backend.")
    parser.add_argument("--backbone", type=str, default=None, help="Override model.backbone.")
    parser.add_argument("--h1", type=int, default=None, help="Override prior.H1 macro view size.")
    parser.add_argument("--mode", type=str, choices=("nominal", "self"), default=None, help="Override prior.mode.")
    parser.add_argument("--n-views", type=int, default=None, help="Override prior.n_views.")
    parser.add_argument("--size-buckets", type=int, nargs="+", default=None, help="Override runtime.size_buckets.")
    parser.add_argument("--slice-batch", type=int, default=None, help="Override runtime.slice_batch.")
    parser.add_argument("--no-pretrained", action="store_true", help="Do not download pretrained backbone weights.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/benchmark",
        help="Directory for benchmark_results.json and benchmark_report.md.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)

    cfg = with_overrides(
        load_config(args.config),
        runtime={"size_buckets": args.size_buckets, "slice_batch": args.slice_batch},
        model={"backbone": args.backbone},
        prior={"H1": args.h1, "mode": args.mode, "n_views": args.n_views},
    )

    return run_benchmarks(
        cfg=cfg,
        backends=args.backends,
        shape=tuple(int(x) for x in args.shape),
        warmup=args.warmup,
        iters=args.iters,
        pretrained=not args.no_pretrained,
        output_dir=args.output_dir,
        config_path=args.config,
    )


if __name__ == "__main__":
    main()
