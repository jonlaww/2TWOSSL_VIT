from __future__ import annotations

import logging

import torch

from twotower.backend.device import get_torch_device, select_device
from twotower.backend.precision import resolve_dtype

logger = logging.getLogger("twotower.backend")


def resolve_torch_runtime(
    prefer_backend: str | None,
    prefer_dtype: str = "auto",
    task: str = "infer",
) -> tuple[str, torch.device, torch.dtype]:
    """Resolve `(backend, torch.device, dtype)` for a PyTorch code path (R-BE-1..3).

    Backends without a `torch.device` (e.g. an auto-selected 'mlx') fall back to the
    training priority order.
    """
    backend = select_device(prefer=prefer_backend, task=task)
    try:
        device = get_torch_device(backend)
    except RuntimeError:
        selected = backend
        backend = select_device(prefer=None, task="train")
        device = get_torch_device(backend)
        logger.warning(
            "Selected inference backend '%s' does not provide a torch.device; running PyTorch on '%s'.",
            selected,
            backend,
        )
    return backend, device, resolve_dtype(backend, prefer_dtype=prefer_dtype)


__all__ = ["resolve_torch_runtime"]
