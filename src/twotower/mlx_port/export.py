from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from twotower.model.adapter import GatedCrossAttention
from twotower.model.backbone import FrozenDINOBackbone
from twotower.model.geometry import LiveGeometryMLP, PriorGeometryMLP
from twotower.model.refiner import Stride1CNNRefiner

EXPORT_FORMAT_VERSION = "twotower.mlx_port.v1"

_EXPORT_DTYPES: dict[str, torch.dtype] = {
    "fp32": torch.float32,
    "float32": torch.float32,
    "fp16": torch.float16,
    "float16": torch.float16,
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
}


def _resolve_export_dtype(dtype: torch.dtype | str) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        if dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ValueError(
                f"Unsupported export dtype {dtype}; expected float32, float16, or bfloat16."
            )
        return dtype
    key = dtype.lower()
    if key not in _EXPORT_DTYPES:
        raise ValueError(
            f"Unsupported export dtype '{dtype}'; expected one of {sorted(_EXPORT_DTYPES)}."
        )
    return _EXPORT_DTYPES[key]


def _is_descendant(prefix: str, ancestor: str) -> bool:
    if ancestor == "":
        return prefix != ""
    return prefix.startswith(f"{ancestor}.")


def _detect_classification_head(module: nn.Module) -> dict[str, Any] | None:
    """Detect a LayerNorm -> Linear(D, K) classification head (R-HD-1) regardless of attribute names."""
    cls_name = type(module).__name__.lower()
    is_named_head = any(
        token in cls_name for token in ("classificationhead", "clshead", "patchhead", "linearhead")
    )

    norms: list[tuple[str, nn.LayerNorm]] = []
    linears: list[tuple[str, nn.Linear]] = []
    for sub_name, sub_mod in module.named_modules():
        if sub_name == "":
            continue
        if isinstance(sub_mod, nn.LayerNorm):
            norms.append((sub_name, sub_mod))
        elif isinstance(sub_mod, nn.Linear):
            linears.append((sub_name, sub_mod))
        elif not isinstance(sub_mod, (nn.Sequential, nn.Dropout, nn.Identity)) and not is_named_head:
            return None

    if len(norms) != 1 or len(linears) != 1:
        return None

    norm_key, norm_mod = norms[0]
    linear_key, linear_mod = linears[0]
    if len(norm_mod.normalized_shape) != 1:
        return None
    dim = int(norm_mod.normalized_shape[0])
    if int(linear_mod.in_features) != dim:
        return None

    return {
        "type": "ClassificationHead",
        "dim": dim,
        "num_classes": int(linear_mod.out_features),
        "norm_key": norm_key,
        "linear_key": linear_key,
        "has_bias": linear_mod.bias is not None,
    }


def _extract_arch_config(model: nn.Module) -> dict[str, Any]:
    """Introspect a PyTorch model to produce deterministic MLX reconstruction metadata."""
    arch: dict[str, Any] = {
        "format": EXPORT_FORMAT_VERSION,
        "model_class": type(model).__name__,
    }
    modules_manifest: list[dict[str, Any]] = []
    claimed_prefixes: list[str] = []
    inject_layers_found: list[int] = []

    def _already_claimed(prefix: str) -> bool:
        return any(prefix == p or _is_descendant(prefix, p) for p in claimed_prefixes)

    for prefix, mod in model.named_modules():
        if _already_claimed(prefix):
            continue

        if isinstance(mod, FrozenDINOBackbone):
            arch["backbone"] = mod.model_name
            arch["backbone_license"] = mod.license_id
            arch["dim"] = int(mod.embed_dim)
            arch["patch_size"] = int(mod.patch_size)
            arch["n_blocks"] = int(mod.n_blocks)
            arch["n_special"] = int(mod.n_special)
            claimed_prefixes.append(prefix)
            continue

        if isinstance(mod, GatedCrossAttention):
            dim = int(mod.h * mod.dh)
            modules_manifest.append(
                {
                    "type": "GatedCrossAttention",
                    "prefix": prefix,
                    "dim": dim,
                    "heads": int(mod.h),
                    "tau_min": float(mod.tau_min),
                    "tau_max": float(mod.tau_max),
                }
            )
            arch.setdefault("dim", dim)
            arch.setdefault("heads", int(mod.h))
            # Recover integer layer index from prefixes like "adapters.4" or "4"
            last_part = prefix.rsplit(".", maxsplit=1)[-1] if prefix else ""
            if last_part.isdigit():
                inject_layers_found.append(int(last_part))
            claimed_prefixes.append(prefix)
            continue

        if isinstance(mod, PriorGeometryMLP):
            first_linear = mod.mlp[0]
            assert isinstance(first_linear, nn.Linear)
            modules_manifest.append(
                {
                    "type": "PriorGeometryMLP",
                    "prefix": prefix,
                    "dim": int(mod.dim),
                    "n_bands": int(mod.n_bands),
                    "hidden_dim": int(first_linear.out_features),
                    "view_type_dim": int(mod.view_type_embed.embedding_dim),
                    "missing_dim": int(mod.missing_embed.shape[1]),
                    "num_view_types": int(mod.view_type_embed.num_embeddings),
                }
            )
            arch.setdefault("dim", int(mod.dim))
            claimed_prefixes.append(prefix)
            continue

        if isinstance(mod, LiveGeometryMLP):
            first_linear = mod.mlp[0]
            assert isinstance(first_linear, nn.Linear)
            modules_manifest.append(
                {
                    "type": "LiveGeometryMLP",
                    "prefix": prefix,
                    "dim": int(mod.dim),
                    "n_bands": int(mod.n_bands),
                    "hidden_dim": int(first_linear.out_features),
                    "missing_dim": int(mod.missing_embed.shape[1]),
                }
            )
            arch.setdefault("dim", int(mod.dim))
            claimed_prefixes.append(prefix)
            continue

        if isinstance(mod, Stride1CNNRefiner):
            modules_manifest.append(
                {
                    "type": "Stride1CNNRefiner",
                    "prefix": prefix,
                    "in_channels": int(mod.in_channels),
                    "channels": int(mod.channels),
                    "num_groups": int(mod.num_groups),
                    "dilations": [int(d) for d in mod.dilations],
                }
            )
            claimed_prefixes.append(prefix)
            continue

        head_info = _detect_classification_head(mod)
        if head_info is not None:
            head_info["prefix"] = prefix
            modules_manifest.append(head_info)
            arch.setdefault("dim", int(head_info["dim"]))
            arch.setdefault("num_classes", int(head_info["num_classes"]))
            claimed_prefixes.append(prefix)

    # Pull any explicit top-level attributes from composite TwoTower models if present.
    if hasattr(model, "inject_layers"):
        raw_layers = model.inject_layers
        if isinstance(raw_layers, (list, tuple)):
            arch["inject_layers"] = sorted(int(i) for i in raw_layers)
    elif inject_layers_found:
        arch["inject_layers"] = sorted(set(inject_layers_found))

    for attr_name, key in (
        ("embed_dim", "dim"),
        ("num_classes", "num_classes"),
        ("patch_size", "patch_size"),
        ("n_special", "n_special"),
        ("n_blocks", "n_blocks"),
        ("heads", "heads"),
    ):
        if key not in arch and hasattr(model, attr_name):
            val = getattr(model, attr_name)
            if isinstance(val, int) and not isinstance(val, bool):
                arch[key] = val

    arch["modules"] = modules_manifest
    return arch


def export_weights_safetensors(
    model: nn.Module,
    output_path: str | Path,
    metadata: dict[str, str] | None = None,
    *,
    dtype: torch.dtype | str = "fp32",
) -> Path:
    """Export PyTorch `state_dict` tensors and architecture metadata to `.safetensors` (D-2).

    Works purely with PyTorch and `safetensors` without requiring `mlx` to be installed.

    Args:
        model:       PyTorch module whose state dict should be exported.
        output_path: Destination `.safetensors` path (parent directories created automatically).
        metadata:    Optional string metadata dictionary merged onto auto-inferred architecture fields.
        dtype:       Floating-point export precision (`"fp32"`, `"fp16"`, `"bf16"`, or `torch.dtype`).
    Returns:
        Resolved `Path` to the written `.safetensors` file.
    """
    target_dtype = _resolve_export_dtype(dtype)
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    state = model.state_dict()
    tensors: dict[str, torch.Tensor] = {}
    seen_ptrs: set[int] = set()

    for name, tensor in state.items():
        t = tensor.detach().cpu()
        if t.is_floating_point():
            t = t.to(dtype=target_dtype)
        t = t.contiguous()
        ptr = int(t.data_ptr())
        if ptr in seen_ptrs:
            t = t.clone()
            ptr = int(t.data_ptr())
        seen_ptrs.add(ptr)
        tensors[name] = t

    arch_config = _extract_arch_config(model)
    dtype_name = str(target_dtype).replace("torch.", "")
    arch_config["export_dtype"] = dtype_name
    arch_config["num_tensors"] = len(tensors)

    meta: dict[str, str] = {
        "format": EXPORT_FORMAT_VERSION,
        "model_class": type(model).__name__,
        "export_dtype": dtype_name,
        "num_tensors": str(len(tensors)),
        "arch_config": json.dumps(arch_config, sort_keys=True),
    }

    for scalar_key in ("dim", "heads", "num_classes", "patch_size", "n_special", "n_blocks", "backbone"):
        if scalar_key in arch_config:
            meta[scalar_key] = str(arch_config[scalar_key])
    if "inject_layers" in arch_config:
        meta["inject_layers"] = json.dumps(arch_config["inject_layers"])

    if metadata is not None:
        for k, v in metadata.items():
            meta[str(k)] = str(v)

    save_file(tensors, str(dest), metadata=meta)
    return dest


def load_exported_metadata(path: str | Path) -> dict[str, str]:
    """Read header metadata from an exported `.safetensors` checkpoint without loading weights."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Exported safetensors file not found: {file_path}")
    with safe_open(str(file_path), framework="numpy") as handle:
        raw = handle.metadata()
    return dict(raw) if raw is not None else {}


def parse_arch_config(metadata: dict[str, str]) -> dict[str, Any]:
    """Parse the serialized `arch_config` JSON dictionary from exported safetensors metadata."""
    raw = metadata.get("arch_config")
    if not raw:
        return {}
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise TypeError(f"Expected JSON object for 'arch_config', got {type(parsed).__name__}.")
    return parsed


__all__ = [
    "EXPORT_FORMAT_VERSION",
    "export_weights_safetensors",
    "load_exported_metadata",
    "parse_arch_config",
]
