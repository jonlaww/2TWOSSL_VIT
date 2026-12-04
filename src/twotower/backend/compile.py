from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import torch

T = TypeVar("T", bound=Callable)


def configure_compile_cache(cache_dir: str | Path = "~/.cache/twotower/xla") -> Path:
    """Create the persistent compile-cache directory (§7.2, §7.8) and point compilers at it.

    TORCHINDUCTOR_CACHE_DIR is PyTorch's documented variable for the CUDA/CPU compiler.
    TODO(M0, on TPU hardware): TorchTPU's cache setting is unverified. Read the
    google-pytorch/torch_tpu documentation and set its real option here.
    """
    resolved = Path(cache_dir).expanduser().resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(resolved / "inductor"))
    return resolved


def maybe_compile(module: T, backend: str, enabled: bool = False) -> T:
    """Compile a model with the backend's compiler. No branching inside forward (R-BE-3)."""
    if not enabled or backend in ("cpu", "mps", "mlx"):
        return module
    if backend == "tpu":
        return torch.compile(module, backend="tpu")  # type: ignore[return-value]
    if backend == "cuda":
        return torch.compile(module, backend="inductor")  # type: ignore[return-value]
    return module
