from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator


class RuntimeConfig(BaseModel):
    """Runtime execution, device selection, and static-shape bucketing (§7.2, R-DT-3)."""

    model_config = ConfigDict(extra="forbid")

    backend: Literal["auto", "tpu", "cuda", "mlx", "mps", "cpu"] = "auto"
    dtype: Literal["auto", "fp32", "fp16", "bf16", "float32", "float16", "bfloat16"] = "auto"
    size_buckets: list[int] = Field(default_factory=lambda: [512, 1024, 2048])
    slice_batch: int = Field(default=8, ge=1)
    compile_cache_dir: str = "~/.cache/twotower/xla"

    @field_validator("size_buckets")
    @classmethod
    def _validate_size_buckets(cls, v: list[int]) -> list[int]:
        if not v:
            raise ValueError("runtime.size_buckets must contain at least one positive integer.")
        if any(b <= 0 for b in v):
            raise ValueError("runtime.size_buckets values must all be strictly positive.")
        return v


class ModelConfig(BaseModel):
    """Frozen SSL backbone and gated cross-attention adapter parameters (§7.5.2–7.5.4)."""

    model_config = ConfigDict(extra="forbid")

    backbone: str = "vit_base_patch16_dinov3.lvd1689m"
    inject_layers: list[int] = Field(default_factory=lambda: [4, 8])
    heads: int = Field(default=12, ge=1)
    tau_init: float = Field(default=0.1, gt=0.0)
    R_max: int = Field(default=4864, ge=1)
    num_classes: int = Field(default=3, ge=1)

    @field_validator("inject_layers")
    @classmethod
    def _validate_inject_layers(cls, v: list[int]) -> list[int]:
        if any(layer < 0 for layer in v):
            raise ValueError("model.inject_layers indices must be non-negative.")
        if len(set(v)) != len(v):
            raise ValueError("model.inject_layers must not contain duplicate layer indices.")
        return v


class HeadsConfig(BaseModel):
    """Task head configuration (R-HD-1, R-HD-2)."""

    model_config = ConfigDict(extra="forbid")

    retrieval_layer: Literal["final", "prefix"] = "final"


class PriorConfig(BaseModel):
    """Tower 1 prior conditioning mode, rendering, and registration limits (§7.5.1)."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["nominal", "self"] = "nominal"
    n_views: int = Field(default=16, ge=0)
    view_kind: Literal["projection", "shell"] = "projection"
    H1: int = Field(default=256, ge=1)
    mu_nominal: float = Field(default=1.0, gt=0.0)
    max_icp_rms_mm: float = Field(default=0.1, gt=0.0)


class IntensityConfig(BaseModel):
    """Three-channel physical-unit intensity window map (R-DT-4)."""

    model_config = ConfigDict(extra="forbid")

    windows: list[tuple[float, float]] = Field(
        default_factory=lambda: [(0.5, 1.0), (1.0, 0.5), (1.2, 1.0)]
    )

    @field_validator("windows")
    @classmethod
    def _validate_windows(cls, v: list[tuple[float, float]]) -> list[tuple[float, float]]:
        if len(v) != 3:
            raise ValueError(f"intensity.windows must specify 3 (center, width) pairs, got {len(v)}.")
        for idx, (center, width) in enumerate(v):
            if width <= 0.0:
                raise ValueError(
                    f"intensity.windows[{idx}] width must be strictly positive, got ({center}, {width})."
                )
        return v


class IngestConfig(BaseModel):
    """Ingestion and Path B resampling thresholds (R-IN-1, R-IN-2)."""

    model_config = ConfigDict(extra="forbid")

    resample_mm: float = Field(default=0.5, gt=0.0)
    max_backtrack_mm: float = Field(default=0.05, ge=0.0)


class Stage2Config(BaseModel):
    """Stage 2 3D candidate grouping and ROI extraction settings (R-S2-1..4)."""

    model_config = ConfigDict(extra="forbid")

    threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    min_slices: int = Field(default=2, ge=1)
    margin_mm: float = Field(default=2.0, ge=0.0)
    retrieval_anomaly_threshold: float | None = Field(default=None, ge=0.0, le=2.0)


class Stage3Config(BaseModel):
    """Stage 3 edge refinement and reciprocal edge matching settings (R-S3-1..6)."""

    model_config = ConfigDict(extra="forbid")

    match_radius_px: float = Field(default=2.0, gt=0.0)
    min_match_fraction: float = Field(default=0.6, ge=0.0, le=1.0)
    canny_sigma: float = Field(default=1.0, gt=0.0)


class TrainConfig(BaseModel):
    """Training hyperparameters and prefix cache budget (§7.6)."""

    model_config = ConfigDict(extra="forbid")

    lr_adapter: float = Field(default=1.0e-4, gt=0.0)
    lr_refiner: float = Field(default=3.0e-4, gt=0.0)
    weight_decay: float = Field(default=0.05, ge=0.0)
    warmup_steps: int = Field(default=500, ge=0)
    lambda_cls: float = Field(default=1.0, ge=0.0)
    lambda_ref: float = Field(default=1.0, ge=0.0)
    seeds: list[int] = Field(default_factory=lambda: [0, 1, 2])
    max_prefix_cache_gb: float = Field(default=50.0, ge=0.0)


class BaselineConfig(BaseModel):
    """Training-free memory-bank baseline parameters (R-HD-3)."""

    model_config = ConfigDict(extra="forbid")

    bank_size: int = Field(default=100000, ge=1)


class LegalConfig(BaseModel):
    """License compliance gates (R-BB-4)."""

    model_config = ConfigDict(extra="forbid")

    dinov3_reviewed: bool = False


class TwoTowerConfig(BaseModel):
    """Top-level configuration schema matching configs/default.yaml (§7.8)."""

    model_config = ConfigDict(extra="forbid")

    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    heads: HeadsConfig = Field(default_factory=HeadsConfig)
    prior: PriorConfig = Field(default_factory=PriorConfig)
    intensity: IntensityConfig = Field(default_factory=IntensityConfig)
    ingest: IngestConfig = Field(default_factory=IngestConfig)
    stage2: Stage2Config = Field(default_factory=Stage2Config)
    stage3: Stage3Config = Field(default_factory=Stage3Config)
    train: TrainConfig = Field(default_factory=TrainConfig)
    baseline: BaselineConfig = Field(default_factory=BaselineConfig)
    legal: LegalConfig = Field(default_factory=LegalConfig)


def _find_default_yaml() -> Path | None:
    candidates = [
        Path.cwd() / "configs" / "default.yaml",
        Path(__file__).resolve().parents[2] / "configs" / "default.yaml",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def with_overrides(cfg: TwoTowerConfig, **sections: dict[str, Any]) -> TwoTowerConfig:
    """Return a re-validated copy of `cfg` with per-section updates; `None` values mean "not given"."""
    merged = cfg.model_dump()
    for section, values in sections.items():
        merged[section].update({key: val for key, val in values.items() if val is not None})
    return TwoTowerConfig.model_validate(merged)


def load_config(path: str | Path | None = None) -> TwoTowerConfig:
    """Load and validate a TwoTowerConfig from YAML.

    When `path` is None, searches for `configs/default.yaml` in the current working
    directory and the repository root; if neither exists, returns built-in defaults.
    """
    if path is None:
        resolved = _find_default_yaml()
        if resolved is None:
            return TwoTowerConfig()
    else:
        resolved = Path(path)
        if not resolved.is_file():
            raise FileNotFoundError(f"Configuration file not found: {resolved}")

    with resolved.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise TypeError(f"Expected YAML mapping at top level of {resolved}, got {type(raw).__name__}.")

    return TwoTowerConfig.model_validate(raw)


__all__ = [
    "BaselineConfig",
    "HeadsConfig",
    "IngestConfig",
    "IntensityConfig",
    "LegalConfig",
    "ModelConfig",
    "PriorConfig",
    "RuntimeConfig",
    "Stage2Config",
    "Stage3Config",
    "TrainConfig",
    "TwoTowerConfig",
    "load_config",
    "with_overrides",
]
