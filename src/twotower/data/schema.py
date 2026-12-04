from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Status(StrEnum):
    """Standardized measurement and registration outcome statuses (§7.7)."""

    ACCEPT = "accept"
    REPEAT_CAPTURE = "repeat_capture"
    COLLECT_DIFFERENT_DATA = "collect_different_data"


STATUS_ACCEPT: str = Status.ACCEPT.value
STATUS_REPEAT_CAPTURE: str = Status.REPEAT_CAPTURE.value
STATUS_COLLECT_DIFFERENT_DATA: str = Status.COLLECT_DIFFERENT_DATA.value
VALID_STATUSES: tuple[str, str, str] = (
    STATUS_ACCEPT,
    STATUS_REPEAT_CAPTURE,
    STATUS_COLLECT_DIFFERENT_DATA,
)

VIEW_TYPE_FLAT: int = 0
VIEW_TYPE_PROJECTION: int = 1
VIEW_TYPE_SHELL: int = 2
VALID_VIEW_TYPES: tuple[int, int, int] = (
    VIEW_TYPE_FLAT,
    VIEW_TYPE_PROJECTION,
    VIEW_TYPE_SHELL,
)


def _as_numeric_array(arr: Any, dtype: np.dtype[Any] | type[np.floating[Any]], name: str) -> np.ndarray:
    out = np.asarray(arr)
    if not np.issubdtype(out.dtype, np.number):
        raise ValueError(f"{name} must be a numeric array, got dtype={out.dtype}.")
    return out.astype(dtype, copy=False)


def _as_bool_array(arr: Any, name: str) -> np.ndarray:
    out = np.asarray(arr)
    if out.dtype == np.bool_:
        return out
    if np.issubdtype(out.dtype, np.integer):
        if np.all((out == 0) | (out == 1)):
            return out.astype(np.bool_, copy=False)
        raise ValueError(f"{name} integer mask must contain only 0/1 values.")
    raise ValueError(f"{name} must be a boolean array, got dtype={out.dtype}.")


def _validate_bbox_mm(
    bbox: tuple[tuple[float, float, float], tuple[float, float, float]],
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    lo, hi = bbox
    for coord in (*lo, *hi):
        if not math.isfinite(coord):
            raise ValueError(f"roi_bbox_mm coordinates must be finite, got {bbox}.")
    if lo[0] > hi[0] or lo[1] > hi[1] or lo[2] > hi[2]:
        raise ValueError(f"roi_bbox_mm lower bounds must be <= upper bounds, got {bbox}.")
    return bbox


@dataclass(frozen=True)
class SliceStack:
    """Modality-agnostic 2D slice stack returned by Path A and Path B loaders (§7.4, R-DT-1..2).

    Attributes:
        values:    [S, 1, H2, W2] float32 in physical units (never pre-windowed).
        z:         [S] float64 physical slice positions in mm.
        thickness: [S] float64 slice sensitivity profile FWHM in mm (> 0).
        spacing:   (dy, dx) float64 in-plane pixel spacing in mm/px (> 0).
        valid:     [S, H2, W2] bool mask (False where padded).
        part_id:   Identifier string for the scanned part.
    """

    values: np.ndarray
    z: np.ndarray
    thickness: np.ndarray
    spacing: tuple[float, float]
    valid: np.ndarray
    part_id: str = "part000"

    def __post_init__(self) -> None:
        values = _as_numeric_array(self.values, np.float32, "SliceStack.values")
        if values.ndim != 4 or values.shape[1] != 1:
            raise ValueError(
                f"SliceStack.values must have shape [S, 1, H2, W2], got {values.shape}."
            )
        num_slices, _, h2, w2 = values.shape
        if num_slices < 1 or h2 < 1 or w2 < 1:
            raise ValueError(
                f"SliceStack.values spatial and slice dimensions must be >= 1, got {values.shape}."
            )

        z = _as_numeric_array(self.z, np.float64, "SliceStack.z")
        if z.ndim != 1 or z.shape != (num_slices,):
            raise ValueError(f"SliceStack.z must have shape [{num_slices}], got {z.shape}.")
        if not np.all(np.isfinite(z)):
            raise ValueError("SliceStack.z must contain only finite mm positions.")

        thickness = _as_numeric_array(self.thickness, np.float64, "SliceStack.thickness")
        if thickness.ndim != 1 or thickness.shape != (num_slices,):
            raise ValueError(
                f"SliceStack.thickness must have shape [{num_slices}], got {thickness.shape}."
            )
        if not np.all(np.isfinite(thickness)) or np.any(thickness <= 0.0):
            raise ValueError("SliceStack.thickness must be finite and strictly positive (mm).")

        if len(self.spacing) != 2:
            raise ValueError(f"SliceStack.spacing must be a (dy, dx) pair, got {self.spacing!r}.")
        dy, dx = float(self.spacing[0]), float(self.spacing[1])
        if not (math.isfinite(dy) and math.isfinite(dx)) or dy <= 0.0 or dx <= 0.0:
            raise ValueError(
                f"SliceStack.spacing (dy, dx) must be finite and strictly positive, got {(dy, dx)}."
            )

        valid = _as_bool_array(self.valid, "SliceStack.valid")
        if valid.ndim != 3 or valid.shape != (num_slices, h2, w2):
            raise ValueError(
                f"SliceStack.valid must have shape [{num_slices}, {h2}, {w2}], got {valid.shape}."
            )

        object.__setattr__(self, "values", values)
        object.__setattr__(self, "z", z)
        object.__setattr__(self, "thickness", thickness)
        object.__setattr__(self, "spacing", (dy, dx))
        object.__setattr__(self, "valid", valid)

    @property
    def num_slices(self) -> int:
        return int(self.values.shape[0])

    @property
    def height(self) -> int:
        return int(self.values.shape[2])

    @property
    def width(self) -> int:
        return int(self.values.shape[3])

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.num_slices, self.height, self.width)


@dataclass(frozen=True)
class ViewSet:
    """Macro-scale prior views for Tower 1 (§7.4, R-IN-4, R-DT-1).

    Attributes:
        images:     [V, 3, H1, W1] float32 window-mapped views (per §7.4) or
                    [V, 1, H1, W1] float32 single-channel physical renders prior to mapping.
        geom:       [V, 4] float32 view metadata `(theta_rad, z_mm_or_nan, view_type, scale)`,
                    where `view_type` in {0=flat, 1=projection, 2=shell} and `scale > 0`.
        alpha:      [V, H1, W1] float32 foreground coverage in [0, 1] driving token pruning.
        raw_images: Optional [V, 1, H1, W1] float32 physical-unit renders before window mapping.
    """

    images: np.ndarray
    geom: np.ndarray
    alpha: np.ndarray
    raw_images: np.ndarray | None = None

    def __post_init__(self) -> None:
        images = _as_numeric_array(self.images, np.float32, "ViewSet.images")
        if images.ndim != 4 or images.shape[1] not in (1, 3):
            raise ValueError(
                f"ViewSet.images must have shape [V, 3, H1, W1] or [V, 1, H1, W1], got {images.shape}."
            )
        num_views, _, h1, w1 = images.shape
        if num_views < 1 or h1 < 1 or w1 < 1:
            raise ValueError(
                f"ViewSet.images view and spatial dimensions must be >= 1, got {images.shape}."
            )

        geom = _as_numeric_array(self.geom, np.float32, "ViewSet.geom")
        if geom.ndim != 2 or geom.shape != (num_views, 4):
            raise ValueError(f"ViewSet.geom must have shape [{num_views}, 4], got {geom.shape}.")

        theta = geom[:, 0]
        z_col = geom[:, 1]
        view_type = geom[:, 2]
        scale = geom[:, 3]

        if not np.all(np.isfinite(theta)):
            raise ValueError("ViewSet.geom[:, 0] (theta_rad) must be finite.")
        if np.any(np.isinf(z_col)):
            raise ValueError("ViewSet.geom[:, 1] (z_mm) must be finite or NaN, not +/-inf.")
        if not np.all(np.isfinite(view_type)):
            raise ValueError("ViewSet.geom[:, 2] (view_type) must be finite.")
        vt_rounded = np.rint(view_type)
        if not np.allclose(view_type, vt_rounded, atol=1e-6) or not np.all(
            np.isin(vt_rounded.astype(np.int64), VALID_VIEW_TYPES)
        ):
            raise ValueError(
                f"ViewSet.geom[:, 2] (view_type) must contain only values in {VALID_VIEW_TYPES}."
            )
        if not np.all(np.isfinite(scale)) or np.any(scale <= 0.0):
            raise ValueError("ViewSet.geom[:, 3] (scale) must be finite and strictly positive.")

        alpha = _as_numeric_array(self.alpha, np.float32, "ViewSet.alpha")
        if alpha.ndim != 3 or alpha.shape != (num_views, h1, w1):
            raise ValueError(
                f"ViewSet.alpha must have shape [{num_views}, {h1}, {w1}], got {alpha.shape}."
            )
        if not np.all(np.isfinite(alpha)) or float(alpha.min()) < 0.0 or float(alpha.max()) > 1.0:
            raise ValueError("ViewSet.alpha values must be finite and within [0, 1].")

        raw_images = self.raw_images
        if raw_images is not None:
            raw_images = _as_numeric_array(raw_images, np.float32, "ViewSet.raw_images")
            if raw_images.ndim != 4 or raw_images.shape != (num_views, 1, h1, w1):
                raise ValueError(
                    f"ViewSet.raw_images must have shape [{num_views}, 1, {h1}, {w1}], "
                    f"got {raw_images.shape}."
                )

        object.__setattr__(self, "images", images)
        object.__setattr__(self, "geom", geom)
        object.__setattr__(self, "alpha", alpha)
        object.__setattr__(self, "raw_images", raw_images)

    @property
    def num_views(self) -> int:
        return int(self.images.shape[0])

    @property
    def height(self) -> int:
        return int(self.images.shape[2])

    @property
    def width(self) -> int:
        return int(self.images.shape[3])


@dataclass(frozen=True)
class RegistrationResult:
    """Rigid SE(3) CAD-to-scan registration output (R-IN-3)."""

    transform: np.ndarray
    rms_mm: float
    status: str
    reason: str = ""

    def __post_init__(self) -> None:
        transform = _as_numeric_array(self.transform, np.float64, "RegistrationResult.transform")
        if transform.shape != (4, 4):
            raise ValueError(f"RegistrationResult.transform must have shape (4, 4), got {transform.shape}.")
        if not np.all(np.isfinite(transform)):
            raise ValueError("RegistrationResult.transform must contain only finite entries.")
        if not np.allclose(transform[3, :], [0.0, 0.0, 0.0, 1.0], atol=1e-5):
            raise ValueError("RegistrationResult.transform bottom row must be [0, 0, 0, 1].")
        rot = transform[:3, :3]
        if not np.allclose(rot.T @ rot, np.eye(3), atol=1e-3):
            raise ValueError("RegistrationResult.transform upper-left 3x3 block must be orthonormal (SO(3)).")
        if not math.isclose(float(np.linalg.det(rot)), 1.0, abs_tol=1e-3):
            raise ValueError("RegistrationResult.transform rotation determinant must be +1 (SE(3)).")

        rms_mm = float(self.rms_mm)
        if not math.isfinite(rms_mm) or rms_mm < 0.0:
            raise ValueError(f"RegistrationResult.rms_mm must be finite and >= 0, got {rms_mm}.")

        valid_reg_statuses = (STATUS_ACCEPT, STATUS_REPEAT_CAPTURE)
        if self.status not in valid_reg_statuses:
            raise ValueError(
                f"RegistrationResult.status must be one of {valid_reg_statuses}, got {self.status!r}."
            )

        object.__setattr__(self, "transform", transform)
        object.__setattr__(self, "rms_mm", rms_mm)


class ROI(BaseModel):
    """3D candidate Region of Interest emitted by Stage 2 grouping (§7.4, R-S2-4)."""

    model_config = ConfigDict(frozen=True)

    bbox_mm: tuple[tuple[float, float, float], tuple[float, float, float]]
    slice_range: tuple[int, int]
    class_id: int = Field(ge=0)
    score: float
    class_name: str = ""
    status: Literal["accept", "repeat_capture", "collect_different_data"] = "accept"
    reason: str = ""
    bbox_px: tuple[int, int, int, int] | None = None

    @field_validator("bbox_mm")
    @classmethod
    def _check_bbox_mm(
        cls, v: tuple[tuple[float, float, float], tuple[float, float, float]]
    ) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        return _validate_bbox_mm(v)

    @field_validator("slice_range")
    @classmethod
    def _check_slice_range(cls, v: tuple[int, int]) -> tuple[int, int]:
        s_start, s_end = v
        if s_start < 0 or s_end <= s_start:
            raise ValueError(
                f"ROI.slice_range must satisfy 0 <= s_start < s_end_exclusive, got {v}."
            )
        return v

    @field_validator("score")
    @classmethod
    def _check_score(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError(f"ROI.score must be finite, got {v}.")
        return v

    @field_validator("bbox_px")
    @classmethod
    def _check_bbox_px(cls, v: tuple[int, int, int, int] | None) -> tuple[int, int, int, int] | None:
        if v is None:
            return None
        y0, x0, y1, x1 = v
        if y0 < 0 or x0 < 0 or y1 < y0 or x1 < x0:
            raise ValueError(
                f"ROI.bbox_px (y0, x0, y1, x1) must satisfy 0 <= y0 <= y1 and 0 <= x0 <= x1, got {v}."
            )
        return v


class VolumeEstimate(BaseModel):
    """Volumetric estimate with independent statistical and systematic uncertainty bounds (R-S3-6)."""

    model_config = ConfigDict(frozen=True)

    value: float = Field(ge=0.0)
    sigma_stat: float = Field(ge=0.0)
    sigma_sys: float = Field(ge=0.0)


class ScalarEstimate(BaseModel):
    """Scalar measurement with 1-sigma uncertainty (§7.7)."""

    model_config = ConfigDict(frozen=True)

    value: float
    sigma: float = Field(ge=0.0)


class MeasurementRecord(BaseModel):
    """Final physical 3D metrology output record matching the §7.7 JSON contract."""

    model_config = ConfigDict(frozen=True, populate_by_name=True)

    target_id: str
    class_name: str = Field(alias="class")
    score: float
    mode: Literal["nominal", "self"]
    roi_bbox_mm: tuple[tuple[float, float, float], tuple[float, float, float]]
    volume_mm3: VolumeEstimate
    surface_area_mm2: ScalarEstimate
    principal_axes: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ]
    delta_to_nominal_mm: ScalarEstimate | None = None
    sigma_xy_mm: float = Field(ge=0.0)
    sigma_z_mm: float = Field(ge=0.0)
    match_fraction: float = Field(ge=0.0, le=1.0)
    status: Literal["accept", "repeat_capture", "collect_different_data"]
    reason: str = ""
    provenance: dict[str, str] = Field(default_factory=dict)

    @field_validator("roi_bbox_mm")
    @classmethod
    def _check_roi_bbox(
        cls, v: tuple[tuple[float, float, float], tuple[float, float, float]]
    ) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        return _validate_bbox_mm(v)

    @field_validator("surface_area_mm2")
    @classmethod
    def _check_surface_area(cls, v: ScalarEstimate) -> ScalarEstimate:
        if v.value < 0.0:
            raise ValueError(f"surface_area_mm2.value must be >= 0, got {v.value}.")
        return v

    @model_validator(mode="after")
    def _check_finite_fields(self) -> MeasurementRecord:
        if not math.isfinite(self.score):
            raise ValueError(f"MeasurementRecord.score must be finite, got {self.score}.")
        for axis in self.principal_axes:
            if not all(math.isfinite(c) for c in axis):
                raise ValueError(f"principal_axes entries must be finite, got {self.principal_axes}.")
        return self

    def to_json_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary using the §7.7 alias ('class')."""
        return self.model_dump(by_alias=True, mode="json")

    def to_json(self, **kwargs: Any) -> str:
        """Serialize to a JSON string using the §7.7 alias ('class')."""
        return self.model_dump_json(by_alias=True, **kwargs)


__all__ = [
    "ROI",
    "STATUS_ACCEPT",
    "STATUS_COLLECT_DIFFERENT_DATA",
    "STATUS_REPEAT_CAPTURE",
    "VALID_STATUSES",
    "VALID_VIEW_TYPES",
    "VIEW_TYPE_FLAT",
    "VIEW_TYPE_PROJECTION",
    "VIEW_TYPE_SHELL",
    "MeasurementRecord",
    "RegistrationResult",
    "ScalarEstimate",
    "SliceStack",
    "Status",
    "ViewSet",
    "VolumeEstimate",
]
