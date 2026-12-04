from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import logging
import os
import platform
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

logger = logging.getLogger("twotower.backend")

VALID_BACKENDS = ("tpu", "cuda", "mlx", "mps", "cpu")


def _is_apple_silicon() -> bool:
    return platform.system() == "Darwin" and platform.machine() == "arm64"


def _tpu_available() -> bool:
    try:  # TorchTPU autoloads when its wheel is installed
        torch.empty(1, device="tpu")
        return True
    except (RuntimeError, AssertionError, TypeError):
        return False


def is_available(backend: str) -> bool:
    """True if the named backend can run on this machine."""
    if backend == "cpu":
        return True
    if backend == "tpu":
        return _tpu_available()
    if backend == "cuda":
        return torch.cuda.is_available()
    if backend == "mps":
        return _is_apple_silicon() and torch.backends.mps.is_available()
    if backend == "mlx":
        return _is_apple_silicon() and importlib.util.find_spec("mlx") is not None
    return False


def select_device(prefer: str | None = None, task: str = "train") -> str:
    """Return one of: 'tpu', 'cuda', 'mlx', 'mps', 'cpu' per §7.2 priority."""
    prefer = prefer or os.environ.get("TWOTOWER_BACKEND")
    if prefer and prefer != "auto":
        if prefer not in VALID_BACKENDS:
            raise ValueError(f"Unsupported backend '{prefer}'. Expected one of {VALID_BACKENDS}.")
        if prefer == "mlx" and task == "train":
            raise ValueError("Backend 'mlx' is inference-only in v1 (D-2); use 'mps' for training.")
        if not is_available(prefer):
            raise RuntimeError(f"Backend '{prefer}' was requested but is not available on this machine.")
        return prefer

    if _tpu_available():
        return "tpu"
    if torch.cuda.is_available():
        return "cuda"
    if task == "infer" and is_available("mlx"):
        return "mlx"
    if is_available("mps"):
        return "mps"
    return "cpu"


def get_torch_device(backend: str) -> torch.device:
    """Convert resolved backend string to a torch.device (for PyTorch paths)."""
    if backend == "mlx":
        raise RuntimeError("MLX backend uses mlx.core arrays, not torch.device.")
    return torch.device(backend)


@dataclass(frozen=True)
class ProvenanceRecord:
    backend: str
    dtype: str
    device_name: str
    torch_version: str
    timm_version: str
    backbone: str
    license: str
    weights_sha256: str
    config_sha256: str
    code_version: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def sha256_file(path: str | Path | None) -> str:
    """Compute hex SHA-256 of a file on disk, or 'none' if absent."""
    if path is None:
        return "none"
    p = Path(path)
    if not p.is_file():
        return "none"
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_revision() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            cwd=Path(__file__).resolve().parent,  # the code's repo, not the caller's directory
        )
        return out.strip()
    except (subprocess.CalledProcessError, OSError):
        return "unknown"


def _resolve_device_name(backend: str) -> str:
    if backend == "cuda" and torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    if backend == "tpu":
        return "Google Cloud TPU (TorchTPU)"
    if backend in ("mlx", "mps"):
        return f"Apple Silicon ({platform.machine()})"
    return platform.processor() or platform.machine() or "CPU"


def build_provenance(
    backend: str,
    dtype: torch.dtype | str,
    backbone: str = "uninitialized",
    license_id: str = "Apache-2.0",
    weights_path: str | Path | None = None,
    config_path: str | Path | None = None,
) -> ProvenanceRecord:
    """Build and log runtime provenance per R-BE-2 and §7.7."""
    try:
        timm_ver = importlib.metadata.version("timm")
    except importlib.metadata.PackageNotFoundError:
        timm_ver = "not-installed"

    dtype_str = str(dtype).replace("torch.", "")
    rec = ProvenanceRecord(
        backend=backend,
        dtype=dtype_str,
        device_name=_resolve_device_name(backend),
        torch_version=torch.__version__,
        timm_version=timm_ver,
        backbone=backbone,
        license=license_id,
        weights_sha256=sha256_file(weights_path),
        config_sha256=sha256_file(config_path),
        code_version=_git_revision(),
    )
    logger.info(
        "Initialized TwoTower runtime | backend=%s dtype=%s device='%s' torch=%s timm=%s git=%s",
        rec.backend,
        rec.dtype,
        rec.device_name,
        rec.torch_version,
        rec.timm_version,
        rec.code_version,
    )
    return rec
