from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import trimesh
from safetensors.torch import load_file as safetensors_load_file

from twotower.config import TwoTowerConfig, load_config
from twotower.data.path_a import load_path_a_file
from twotower.data.path_b import load_sequence_path_b
from twotower.data.schema import SliceStack
from twotower.model.backbone import check_commercial_license
from twotower.model.twotower import TwoTowerModel
from twotower.pipeline.run import PipelineResult, run_pipeline

logger = logging.getLogger("twotower.scripts.infer")


def _extract_scalar(arr: np.ndarray) -> Any:
    val = arr.item() if arr.ndim == 0 else arr
    if isinstance(val, bytes):
        return val.decode("utf-8")
    return val


def load_input_stack(
    input_path: str | Path,
    cfg: TwoTowerConfig,
) -> tuple[SliceStack, np.ndarray | None]:
    """Load a calibrated `SliceStack` from Path A or Path B `.npz`/`.npy` input (R-DT-2, R-IN-1, R-IN-2).

    Returns `(stack, nominal_volume_or_none)` where `nominal_volume` is extracted if embedded in `.npz`.
    """
    path = Path(input_path)
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")

    nominal_volume: np.ndarray | None = None
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            keys = set(archive.files)
            if "nominal_volume" in keys:
                nominal_volume = np.asarray(archive["nominal_volume"], dtype=np.float32)

            is_path_b = bool(keys & {"positions_mm", "poses", "encoder_mm"}) or (
                "frames" in keys and "volume" not in keys
            )
            if is_path_b:
                frame_key = next(
                    (k for k in ("frames", "slices", "values", "volume") if k in keys),
                    None,
                )
                pos_key = next(
                    (k for k in ("positions_mm", "poses", "encoder_mm") if k in keys),
                    None,
                )
                if frame_key is None or pos_key is None:
                    raise KeyError(
                        f"Path B .npz '{path}' requires frame and position arrays "
                        f"(e.g. 'frames' and 'positions_mm'); found keys {sorted(keys)}."
                    )
                frames = np.asarray(archive[frame_key], dtype=np.float32)
                positions_mm = np.asarray(archive[pos_key], dtype=np.float64)

                meta: dict[str, Any] = {}
                if "metadata" in keys:
                    raw_meta = _extract_scalar(archive["metadata"])
                    if isinstance(raw_meta, str):
                        parsed = json.loads(raw_meta)
                        if isinstance(parsed, dict):
                            meta.update(parsed)

                raw_sp = (
                    archive["spacing_mm"]
                    if "spacing_mm" in keys
                    else (
                        archive["spacing"]
                        if "spacing" in keys
                        else meta.get("spacing_mm", meta.get("spacing"))
                    )
                )
                if raw_sp is None:
                    raise ValueError(f"Path B input '{path}' is missing 'spacing_mm' metadata.")
                sp_vals = tuple(float(v) for v in np.asarray(raw_sp).ravel())
                if len(sp_vals) == 3:
                    spacing_2d = (sp_vals[1], sp_vals[2])
                elif len(sp_vals) == 2:
                    spacing_2d = (sp_vals[0], sp_vals[1])
                else:
                    raise ValueError(f"Invalid spacing_mm length {len(sp_vals)} in '{path}'.")

                raw_th = (
                    _extract_scalar(archive["slice_thickness_mm"])
                    if "slice_thickness_mm" in keys
                    else (
                        _extract_scalar(archive["thickness"])
                        if "thickness" in keys
                        else meta.get("slice_thickness_mm", meta.get("thickness"))
                    )
                )
                if raw_th is None:
                    raise ValueError(f"Path B input '{path}' is missing 'slice_thickness_mm' metadata.")
                thickness_mm = float(np.median(np.asarray(raw_th, dtype=np.float64)))

                raw_pid = (
                    _extract_scalar(archive["part_id"])
                    if "part_id" in keys
                    else meta.get("part_id", path.stem)
                )
                stack = load_sequence_path_b(
                    frames=frames,
                    positions_mm=positions_mm,
                    spacing_mm=spacing_2d,
                    slice_thickness_mm=thickness_mm,
                    resample_mm=cfg.ingest.resample_mm,
                    max_backtrack_mm=cfg.ingest.max_backtrack_mm,
                    part_id=str(raw_pid),
                )
                return stack, nominal_volume

    stack = load_path_a_file(path)
    return stack, nominal_volume


def load_mesh(mesh_path: str | Path) -> trimesh.Trimesh:
    """Load a nominal CAD mesh via `trimesh`, merging multi-mesh scenes into a single `Trimesh`."""
    path = Path(mesh_path)
    if not path.is_file():
        raise FileNotFoundError(f"Nominal mesh file not found: {path}")
    loaded = trimesh.load(str(path), force="mesh")
    if isinstance(loaded, trimesh.Scene):
        geoms = list(loaded.geometry.values())
        if not geoms:
            raise ValueError(f"Loaded scene '{path}' contains no mesh geometry.")
        loaded = trimesh.util.concatenate(geoms)
    if not isinstance(loaded, trimesh.Trimesh):
        raise TypeError(f"Expected trimesh.Trimesh from '{path}', got {type(loaded).__name__}.")
    return loaded


def load_weights(model: TwoTowerModel, weights_path: str | Path) -> None:
    """Load trained adapter/head/refiner weights from `.safetensors` or `.pt`."""
    path = Path(weights_path)
    if not path.is_file():
        raise FileNotFoundError(f"Weights file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".safetensors":
        state_dict = safetensors_load_file(str(path), device="cpu")
    elif suffix in (".pt", ".pth"):
        loaded = torch.load(str(path), map_location="cpu", weights_only=True)
        state_dict = loaded["state_dict"] if isinstance(loaded, dict) and "state_dict" in loaded else loaded
    else:
        raise ValueError(f"Unsupported weights format {suffix!r}; expected '.safetensors' or '.pt'.")
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    logger.info(
        "Loaded weights from %s (missing=%d, unexpected=%d)",
        path,
        len(missing),
        len(unexpected),
    )


def run_inference(
    cfg: TwoTowerConfig,
    *,
    input_path: str | Path | None = None,
    stack: SliceStack | None = None,
    mesh_path: str | Path | None = None,
    nominal_mesh: trimesh.Trimesh | None = None,
    nominal_volume: np.ndarray | None = None,
    mode: str | None = None,
    backend: str | None = None,
    weights_path: str | Path | None = None,
    output_path: str | Path | None = None,
    config_path: str | Path | None = None,
    commercial: bool = False,
    pretrained: bool = True,
    request_outer_surface_delta: bool = False,
    use_refiner_model: bool = True,
    skip_registration: bool = False,
    model: TwoTowerModel | None = None,
) -> PipelineResult:
    """Execute end-to-end Two-Tower inference with R-BB-4 commercial license enforcement.

    Raises `PermissionError` before model loading if `commercial=True` is combined with
    a DINOv3 backbone and `cfg.legal.dinov3_reviewed` is False (R-BB-4).
    """
    resolved_cfg = cfg
    if mode is not None and mode != cfg.prior.mode:
        dumped = cfg.model_dump()
        dumped["prior"]["mode"] = mode
        resolved_cfg = TwoTowerConfig.model_validate(dumped)

    # R-BB-4: Enforce commercial license gate up front before any backbone instantiation.
    check_commercial_license(
        resolved_cfg.model.backbone,
        dinov3_reviewed=resolved_cfg.legal.dinov3_reviewed,
        commercial=commercial,
    )

    if stack is None:
        if input_path is None:
            raise ValueError("Either input_path or stack must be provided to run_inference.")
        stack, embedded_nom = load_input_stack(input_path, resolved_cfg)
        if nominal_volume is None and embedded_nom is not None:
            nominal_volume = embedded_nom

    if nominal_mesh is None and mesh_path is not None:
        nominal_mesh = load_mesh(mesh_path)

    if model is None:
        model = TwoTowerModel.from_config(
            resolved_cfg,
            pretrained=pretrained,
            use_tower1=True,
            commercial=commercial,
        )
        if weights_path is not None:
            load_weights(model, weights_path)

    result = run_pipeline(
        stack=stack,
        model=model,
        cfg=resolved_cfg,
        nominal_mesh=nominal_mesh,
        nominal_volume=nominal_volume,
        backend=backend,
        weights_path=weights_path,
        config_path=config_path,
        request_outer_surface_delta=request_outer_surface_delta,
        use_refiner_model=use_refiner_model,
        skip_registration=skip_registration,
    )

    if output_path is not None:
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = [rec.to_json_dict() for rec in result.records]
        with dest.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        logger.info("Wrote %d MeasurementRecord(s) to %s", len(payload), dest)

    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run end-to-end Two-Tower SSL ViT volumetric inference and metrology (§4, §7.7)."
    )
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    parser.add_argument("--input", type=str, required=True, help="Input Path A or Path B .npz/.npy file.")
    parser.add_argument("--mesh", type=str, default=None, help="Optional nominal CAD mesh (.stl/.obj/.ply).")
    parser.add_argument(
        "--mode",
        type=str,
        choices=("nominal", "self"),
        default=None,
        help="Prior mode: 'nominal' or 'self'.",
    )
    parser.add_argument(
        "--backend",
        type=str,
        choices=("auto", "tpu", "cuda", "mlx", "mps", "cpu"),
        default=None,
        help="Execution backend override.",
    )
    parser.add_argument("--weights", type=str, default=None, help="Trained weights (.safetensors or .pt).")
    parser.add_argument("--output", type=str, required=True, help="Output JSON path for MeasurementRecords.")
    parser.add_argument(
        "--commercial",
        action="store_true",
        help="Enforce R-BB-4 commercial license gate (blocks unreviewed DINOv3).",
    )
    parser.add_argument("--no-pretrained", action="store_true", help="Do not download pretrained backbone weights.")
    parser.add_argument("--backbone", type=str, default=None, help="Optional model.backbone override.")
    parser.add_argument("--h1", type=int, default=None, help="Override prior.H1 macro view size.")
    parser.add_argument("--size-buckets", type=int, nargs="+", default=None, help="Override runtime.size_buckets.")
    parser.add_argument(
        "--request-outer-surface-delta",
        action="store_true",
        help="Request outer-surface delta measurement (triggers collect_different_data in self mode).",
    )
    parser.add_argument(
        "--skip-registration",
        action="store_true",
        help="Treat nominal mesh as already aligned to the scan coordinate frame.",
    )
    parser.add_argument(
        "--no-refiner",
        action="store_true",
        help="Disable Stage 3 CNN refiner and use upsampled probabilities directly.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> PipelineResult:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)

    cfg = load_config(args.config)
    overrides: dict[str, Any] = {}
    if args.backbone is not None:
        overrides.setdefault("model", {})["backbone"] = args.backbone
    if args.h1 is not None:
        overrides.setdefault("prior", {})["H1"] = int(args.h1)
    if args.size_buckets is not None:
        overrides.setdefault("runtime", {})["size_buckets"] = list(args.size_buckets)
    if overrides:
        dumped = cfg.model_dump()
        for sec, vals in overrides.items():
            dumped[sec].update(vals)
        cfg = TwoTowerConfig.model_validate(dumped)

    return run_inference(
        cfg=cfg,
        input_path=args.input,
        mesh_path=args.mesh,
        mode=args.mode,
        backend=args.backend,
        weights_path=args.weights,
        output_path=args.output,
        config_path=args.config,
        commercial=args.commercial,
        pretrained=not args.no_pretrained,
        request_outer_surface_delta=args.request_outer_surface_delta,
        use_refiner_model=not args.no_refiner,
        skip_registration=args.skip_registration,
    )


if __name__ == "__main__":
    main()
