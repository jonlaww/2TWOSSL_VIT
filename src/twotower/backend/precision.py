from __future__ import annotations

import contextlib
import logging
from collections.abc import Iterator

import torch
import torch.nn.functional as F

logger = logging.getLogger("twotower.backend")

_DTYPES = {
    "fp32": torch.float32,
    "float32": torch.float32,
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp16": torch.float16,
    "float16": torch.float16,
}


def resolve_dtype(backend: str, prefer_dtype: str = "auto") -> torch.dtype:
    """Resolve compute dtype per §7.2 backend table."""
    if prefer_dtype != "auto":
        if prefer_dtype not in _DTYPES:
            raise ValueError(f"Unknown dtype '{prefer_dtype}'.")
        return _DTYPES[prefer_dtype]
    if backend == "tpu":
        return torch.bfloat16
    if backend == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32  # mps and cpu default to fp32 (§7.2); mlx sets its own dtype


@contextlib.contextmanager
def autocast_context(backend: str, dtype: torch.dtype) -> Iterator[None]:
    """Mixed-precision wrapper: no-op for fp32 and MLX, torch.autocast elsewhere.

    The autocast object is built before the yield. An error raised by the caller's
    code inside the block therefore propagates unchanged.
    """
    if dtype == torch.float32 or backend == "mlx":
        yield
        return
    try:
        ctx: contextlib.AbstractContextManager = torch.autocast(device_type=backend, dtype=dtype)
    except RuntimeError:
        # TODO(M0, on TPU hardware): confirm the autocast device_type that TorchTPU registers.
        logger.warning("torch.autocast does not accept device_type='%s'; running without autocast.", backend)
        ctx = contextlib.nullcontext()
    with ctx:
        yield


def fp32_autocast_off(device: torch.device) -> contextlib.AbstractContextManager[None]:
    """Disable autocast device-agnostically so the enclosed ops run in fp32 (R-BE-3, R-BE-6)."""
    if torch.amp.is_autocast_available(device.type):
        return torch.autocast(device_type=device.type, enabled=False)
    return contextlib.nullcontext()


def module_param_dtype(module: torch.nn.Module) -> torch.dtype:
    """Return the dtype of `module`'s first parameter (fp32 if it has none)."""
    first_param = next(module.parameters(), None)
    return first_param.dtype if first_param is not None else torch.float32


def fp32_l2_normalize(x: torch.Tensor, dim: int = -1, eps: float = 1e-12) -> torch.Tensor:
    """R-BE-6: Always execute L2 normalization in fp32, even inside bf16/fp16 autocast."""
    return F.normalize(x.float(), p=2.0, dim=dim, eps=eps)


def fp32_cosine_similarity_matrix(f: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """R-BE-6 & §4 Stage 1: Compute dense cosine similarity <f_hat, g_hat> in fp32.

    Args:
        f: [..., M, D] live patch features
        g: [..., R, D] prior patch features
    Returns:
        sim: [..., M, R] fp32 cosine similarity in [-1, 1]
    """
    f_hat = fp32_l2_normalize(f, dim=-1)
    g_hat = fp32_l2_normalize(g, dim=-1)
    return torch.matmul(f_hat, g_hat.transpose(-2, -1))
