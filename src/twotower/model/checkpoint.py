from __future__ import annotations

import logging
from pathlib import Path

import torch
from safetensors.torch import load_file as safetensors_load_file

from twotower.mlx_port.export import export_weights_safetensors
from twotower.model.twotower import TwoTowerModel

logger = logging.getLogger("twotower.model.checkpoint")


def save_checkpoint(
    model: TwoTowerModel,
    output_path: str | Path,
    metadata: dict[str, str] | None = None,
) -> Path:
    """Save model weights to `.pt`/`.pth`, or to `.safetensors` for any other suffix (D-2)."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.suffix.lower() in (".pt", ".pth"):
        state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        torch.save({"state_dict": state, "metadata": dict(metadata or {})}, dest)
        return dest
    return export_weights_safetensors(model, dest, metadata=metadata, dtype="fp32")


def load_checkpoint(model: TwoTowerModel, weights_path: str | Path) -> tuple[list[str], list[str]]:
    """Load `.safetensors` or `.pt`/`.pth` weights; return `(missing_keys, unexpected_keys)`."""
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
    logger.info("Loaded weights from %s (missing=%d, unexpected=%d)", path, len(missing), len(unexpected))
    if missing or unexpected:
        logger.warning(
            "%s does not match the model; unmatched weights keep their current values. missing=%s unexpected=%s",
            path,
            list(missing)[:8],
            list(unexpected)[:8],
        )
    return list(missing), list(unexpected)


__all__ = ["load_checkpoint", "save_checkpoint"]
