from __future__ import annotations

import copy
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from twotower.mlx_port.export import export_weights_safetensors
from twotower.mlx_port.model_mlx import (
    MLX_AVAILABLE,
    MLXClassificationHead,
    MLXGatedCrossAttention,
    MLXLiveGeometryMLP,
    MLXPriorGeometryMLP,
    MLXStride1CNNRefiner,
    _require_mlx,
    load_mlx_modules_from_safetensors,
)
from twotower.model.adapter import GatedCrossAttention
from twotower.model.geometry import LiveGeometryMLP, PriorGeometryMLP
from twotower.model.refiner import Stride1CNNRefiner

if MLX_AVAILABLE:
    import mlx.core as mx
else:
    mx = None  # type: ignore[assignment]


@dataclass(frozen=True)
class ParityReport:
    """Numerical parity report comparing a candidate backend against CPU fp32 (D-6, T-7, T-8)."""

    max_abs_diff: float
    mean_cosine: float
    passed: bool
    threshold_abs_diff: float
    threshold_cosine: float
    num_fixtures: int = 1
    details: dict[str, Any] = field(default_factory=dict)


def _to_numpy_f64(value: np.ndarray | torch.Tensor | Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().to(dtype=torch.float64).numpy()
    if isinstance(value, np.ndarray):
        return value.astype(np.float64, copy=False)
    return np.asarray(value, dtype=np.float64)


def check_tensor_parity(
    ref_cpu_fp32: np.ndarray | torch.Tensor | Any,
    candidate: np.ndarray | torch.Tensor | Any,
    max_abs_diff_tol: float = 1e-3,
    min_cosine_tol: float = 0.9999,
) -> ParityReport:
    """Compare a candidate tensor against a CPU fp32 reference tensor (D-6, T-7, T-8).

    Reusable for both:
      - T-7 (accelerator backend parity): `min_cosine_tol=0.999` (e.g. `max_abs_diff_tol=float("inf")`).
      - T-8 (MLX parity): `max_abs_diff_tol=1e-3` and `min_cosine_tol=0.9999`.

    Cosine similarity is computed in float64 along the last dimension when `ndim >= 2` and
    `shape[-1] > 1`, or globally across all elements otherwise. Exact zero-vector pairs
    receive cosine similarity `1.0`.
    """
    ref = _to_numpy_f64(ref_cpu_fp32)
    cand = _to_numpy_f64(candidate)

    if ref.shape != cand.shape:
        raise ValueError(f"Tensor shape mismatch: reference {ref.shape} vs candidate {cand.shape}.")
    if ref.size == 0:
        raise ValueError("Cannot compute parity on empty tensors.")

    if not (np.all(np.isfinite(ref)) and np.all(np.isfinite(cand))):
        return ParityReport(
            max_abs_diff=float("inf"),
            mean_cosine=0.0,
            passed=False,
            threshold_abs_diff=float(max_abs_diff_tol),
            threshold_cosine=float(min_cosine_tol),
            num_fixtures=1,
            details={"reason": "non-finite values detected", "shape": tuple(int(s) for s in ref.shape)},
        )

    max_abs_diff = float(np.max(np.abs(ref - cand)))

    if ref.ndim >= 2 and ref.shape[-1] > 1:
        ref_2d = ref.reshape(-1, ref.shape[-1])
        cand_2d = cand.reshape(-1, cand.shape[-1])
    else:
        ref_2d = ref.reshape(1, -1)
        cand_2d = cand.reshape(1, -1)

    eps = 1e-12
    ref_norms = np.linalg.norm(ref_2d, axis=-1)
    cand_norms = np.linalg.norm(cand_2d, axis=-1)
    dots = np.sum(ref_2d * cand_2d, axis=-1)

    both_zero = (ref_norms <= eps) & (cand_norms <= eps)
    either_zero = (ref_norms <= eps) | (cand_norms <= eps)
    denom = np.maximum(ref_norms * cand_norms, eps)
    cosines = np.where(both_zero, 1.0, np.where(either_zero, 0.0, dots / denom))
    cosines = np.clip(cosines, -1.0, 1.0)
    mean_cosine = float(np.mean(cosines))

    passed = (max_abs_diff <= max_abs_diff_tol) and (mean_cosine >= min_cosine_tol)
    return ParityReport(
        max_abs_diff=max_abs_diff,
        mean_cosine=mean_cosine,
        passed=passed,
        threshold_abs_diff=float(max_abs_diff_tol),
        threshold_cosine=float(min_cosine_tol),
        num_fixtures=1,
        details={
            "shape": tuple(int(s) for s in ref.shape),
            "min_cosine": float(np.min(cosines)),
        },
    )


def _to_torch_cpu(val: Any) -> torch.Tensor:
    if isinstance(val, torch.Tensor):
        t = val.detach().cpu()
        return t.to(dtype=torch.float32) if t.is_floating_point() else t
    arr = np.asarray(val)
    if np.issubdtype(arr.dtype, np.floating):
        arr = arr.astype(np.float32, copy=False)
    return torch.from_numpy(arr.copy())


def _to_mlx_array(val: Any) -> Any:
    if isinstance(val, torch.Tensor):
        arr = val.detach().cpu().numpy()
    else:
        arr = np.asarray(val)
    if np.issubdtype(arr.dtype, np.floating):
        arr = arr.astype(np.float32, copy=False)
    elif arr.dtype == np.int64:
        arr = arr.astype(np.int32, copy=False)
    return mx.array(arr)


def _prepare_cpu_fp32_model(model: nn.Module) -> nn.Module:
    try:
        ref = copy.deepcopy(model)
    except (copy.Error, TypeError, RuntimeError):
        ref = model
    ref = ref.to(device=torch.device("cpu"))
    for p in ref.parameters():
        if p.is_floating_point() and p.dtype != torch.float32:
            p.data = p.data.to(dtype=torch.float32)
    for b in ref.buffers():
        if b.is_floating_point() and b.dtype != torch.float32:
            b.data = b.data.to(dtype=torch.float32)
    ref.eval()
    return ref


def _resolve_submodule(root: nn.Module, prefix: str) -> nn.Module:
    if not prefix or prefix == "root":
        return root
    return root.get_submodule(prefix)


def _run_single_module_pair(
    torch_mod: nn.Module,
    mlx_mod: Any,
    inputs: Mapping[str, Any],
) -> tuple[torch.Tensor, Any]:
    with torch.no_grad():
        if isinstance(torch_mod, GatedCrossAttention) or isinstance(mlx_mod, MLXGatedCrossAttention):
            if "k" in inputs and "v" in inputs:
                t_out = torch_mod(
                    _to_torch_cpu(inputs["x2"]),
                    _to_torch_cpu(inputs["g2"]),
                    _to_torch_cpu(inputs["k"]),
                    _to_torch_cpu(inputs["v"]),
                    _to_torch_cpu(inputs["kv_mask"]),
                )
                m_out = mlx_mod(
                    _to_mlx_array(inputs["x2"]),
                    _to_mlx_array(inputs["g2"]),
                    _to_mlx_array(inputs["k"]),
                    _to_mlx_array(inputs["v"]),
                    _to_mlx_array(inputs["kv_mask"]),
                )
                return t_out, m_out
            if "x1" in inputs and "g1" in inputs:
                tk, tv = torch_mod.project_kv(_to_torch_cpu(inputs["x1"]), _to_torch_cpu(inputs["g1"]))
                t_out = torch_mod(
                    _to_torch_cpu(inputs["x2"]),
                    _to_torch_cpu(inputs["g2"]),
                    tk,
                    tv,
                    _to_torch_cpu(inputs["kv_mask"]),
                )
                mk, mv = mlx_mod.project_kv(_to_mlx_array(inputs["x1"]), _to_mlx_array(inputs["g1"]))
                m_out = mlx_mod(
                    _to_mlx_array(inputs["x2"]),
                    _to_mlx_array(inputs["g2"]),
                    mk,
                    mv,
                    _to_mlx_array(inputs["kv_mask"]),
                )
                return t_out, m_out
            raise KeyError("GatedCrossAttention fixture requires ('x2', 'g2', 'kv_mask') plus ('k', 'v') or ('x1', 'g1').")

        if isinstance(torch_mod, PriorGeometryMLP) or isinstance(mlx_mod, MLXPriorGeometryMLP):
            t_out = torch_mod(_to_torch_cpu(inputs["coords"]), _to_torch_cpu(inputs["view_type"]).long())
            m_out = mlx_mod(_to_mlx_array(inputs["coords"]), _to_mlx_array(inputs["view_type"]))
            return t_out, m_out

        if isinstance(torch_mod, LiveGeometryMLP) or isinstance(mlx_mod, MLXLiveGeometryMLP):
            t_out = torch_mod(_to_torch_cpu(inputs["coords"]))
            m_out = mlx_mod(_to_mlx_array(inputs["coords"]))
            return t_out, m_out

        if isinstance(torch_mod, Stride1CNNRefiner) or isinstance(mlx_mod, MLXStride1CNNRefiner):
            key = "x" if "x" in inputs else "crop"
            t_out = torch_mod(_to_torch_cpu(inputs[key]))
            m_out = mlx_mod(_to_mlx_array(inputs[key]))
            return t_out, m_out

        if isinstance(mlx_mod, MLXClassificationHead):
            key = "x" if "x" in inputs else "tokens"
            t_out = torch_mod(_to_torch_cpu(inputs[key]))
            m_out = mlx_mod(_to_mlx_array(inputs[key]))
            return t_out, m_out

    raise TypeError(
        f"Unsupported module pair for parity dispatch: PyTorch={type(torch_mod).__name__}, "
        f"MLX={type(mlx_mod).__name__}."
    )


def _run_composite_pair(
    torch_model: nn.Module,
    mlx_modules: Mapping[str, Any],
    fixture: Mapping[str, Any],
) -> tuple[torch.Tensor, Any]:
    """Run an end-to-end trainable-component fixture (geometry -> adapters -> head) on both backends."""
    prior_key = next((k for k, m in mlx_modules.items() if isinstance(m, MLXPriorGeometryMLP)), None)
    live_key = next((k for k, m in mlx_modules.items() if isinstance(m, MLXLiveGeometryMLP)), None)
    adapter_keys = [k for k, m in mlx_modules.items() if isinstance(m, MLXGatedCrossAttention)]
    head_key = next((k for k, m in mlx_modules.items() if isinstance(m, MLXClassificationHead)), None)

    if not adapter_keys:
        raise ValueError(
            "Composite parity check requires either an explicit fixture['module'] key or "
            "at least one GatedCrossAttention adapter in the exported model."
        )

    with torch.no_grad():
        t_x1 = _to_torch_cpu(fixture["x1"])
        t_x2 = _to_torch_cpu(fixture["x2"])
        t_mask = _to_torch_cpu(fixture["kv_mask"])
        m_x1 = _to_mlx_array(fixture["x1"])
        m_x2 = _to_mlx_array(fixture["x2"])
        m_mask = _to_mlx_array(fixture["kv_mask"])

        if prior_key is not None and "prior_coords" in fixture:
            t_prior = _resolve_submodule(torch_model, prior_key)
            t_g1 = t_prior(
                _to_torch_cpu(fixture["prior_coords"]),
                _to_torch_cpu(fixture["prior_view_type"]).long(),
            )
            m_g1 = mlx_modules[prior_key](
                _to_mlx_array(fixture["prior_coords"]),
                _to_mlx_array(fixture["prior_view_type"]),
            )
        else:
            t_g1 = _to_torch_cpu(fixture["g1"])
            m_g1 = _to_mlx_array(fixture["g1"])

        if live_key is not None and "live_coords" in fixture:
            t_live = _resolve_submodule(torch_model, live_key)
            t_g2 = t_live(_to_torch_cpu(fixture["live_coords"]))
            m_g2 = mlx_modules[live_key](_to_mlx_array(fixture["live_coords"]))
        else:
            t_g2 = _to_torch_cpu(fixture["g2"])
            m_g2 = _to_mlx_array(fixture["g2"])

        t_cur, m_cur = t_x2, m_x2
        for a_key in adapter_keys:
            t_ad = _resolve_submodule(torch_model, a_key)
            m_ad = mlx_modules[a_key]
            assert isinstance(t_ad, GatedCrossAttention)
            tk, tv = t_ad.project_kv(t_x1, t_g1)
            t_cur = t_ad(t_cur, t_g2, tk, tv, t_mask)
            mk, mv = m_ad.project_kv(m_x1, m_g1)
            m_cur = m_ad(m_cur, m_g2, mk, mv, m_mask)

        if head_key is not None:
            t_head = _resolve_submodule(torch_model, head_key)
            t_cur = t_head(t_cur)
            m_cur = mlx_modules[head_key](m_cur)

        return t_cur, m_cur


def run_mlx_parity_check(
    torch_model: nn.Module,
    fixtures: Sequence[dict[str, Any]],
    *,
    max_abs_diff_tol: float = 1e-3,
    min_cosine_tol: float = 0.9999,
    export_dtype: torch.dtype | str = "fp32",
    weights_path: str | Path | None = None,
    compile_mlx: bool = False,
) -> ParityReport:
    """Export PyTorch weights to safetensors and verify MLX parity vs CPU fp32 (T-8, D-2, D-6).

    Args:
        torch_model:      PyTorch module (standalone or composite Two-Tower model).
        fixtures:         Sequence of fixture input dictionaries (3 fixtures per T-8).
        max_abs_diff_tol: Maximum allowable element-wise absolute error (default `1e-3`).
        min_cosine_tol:   Minimum allowable mean cosine similarity (default `0.9999`).
        export_dtype:     Export precision for safetensors weights (`"fp32"`, `"fp16"`, `"bf16"`).
        weights_path:     Optional explicit `.safetensors` path; uses a temporary directory if omitted.
        compile_mlx:      If True, enables `mx.compile` on loaded MLX modules (§7.2).
    Returns:
        Aggregated `ParityReport` across all fixtures.
    """
    _require_mlx()
    if not fixtures:
        raise ValueError("fixtures must contain at least one input dictionary.")

    ref_model = _prepare_cpu_fp32_model(torch_model)

    def _run_with_path(ckpt_path: Path) -> ParityReport:
        export_weights_safetensors(ref_model, ckpt_path, dtype=export_dtype)
        mlx_modules = load_mlx_modules_from_safetensors(ckpt_path, compile_modules=compile_mlx)
        if not mlx_modules:
            raise ValueError(
                f"No supported MLX mirror modules were reconstructed from {type(torch_model).__name__}."
            )

        per_fixture: list[dict[str, Any]] = []
        reports: list[ParityReport] = []

        for idx, fixture in enumerate(fixtures):
            if "module" in fixture:
                mod_key = str(fixture["module"])
                if mod_key not in mlx_modules:
                    raise KeyError(
                        f"Fixture {idx} requested module '{mod_key}', available: {sorted(mlx_modules)}."
                    )
                sub_inputs = fixture.get("inputs", fixture)
                t_sub = _resolve_submodule(ref_model, mod_key)
                t_out, m_out = _run_single_module_pair(t_sub, mlx_modules[mod_key], sub_inputs)
            elif len(mlx_modules) == 1:
                only_key = next(iter(mlx_modules))
                t_sub = _resolve_submodule(ref_model, only_key)
                t_out, m_out = _run_single_module_pair(t_sub, mlx_modules[only_key], fixture)
            else:
                t_out, m_out = _run_composite_pair(ref_model, mlx_modules, fixture)

            mx.eval(m_out)
            rep = check_tensor_parity(
                t_out,
                np.asarray(m_out, dtype=np.float64),
                max_abs_diff_tol=max_abs_diff_tol,
                min_cosine_tol=min_cosine_tol,
            )
            reports.append(rep)
            per_fixture.append(
                {
                    "fixture_index": idx,
                    "max_abs_diff": rep.max_abs_diff,
                    "mean_cosine": rep.mean_cosine,
                    "passed": rep.passed,
                }
            )

        overall_max_abs_diff = max(r.max_abs_diff for r in reports)
        overall_mean_cosine = float(np.mean([r.mean_cosine for r in reports]))
        overall_passed = (
            all(r.passed for r in reports)
            and (overall_max_abs_diff <= max_abs_diff_tol)
            and (overall_mean_cosine >= min_cosine_tol)
        )
        return ParityReport(
            max_abs_diff=overall_max_abs_diff,
            mean_cosine=overall_mean_cosine,
            passed=overall_passed,
            threshold_abs_diff=float(max_abs_diff_tol),
            threshold_cosine=float(min_cosine_tol),
            num_fixtures=len(reports),
            details={
                "export_dtype": str(export_dtype),
                "compile_mlx": compile_mlx,
                "per_fixture": per_fixture,
            },
        )

    if weights_path is not None:
        return _run_with_path(Path(weights_path))

    with tempfile.TemporaryDirectory(prefix="twotower_mlx_parity_") as tmp_dir:
        return _run_with_path(Path(tmp_dir) / "weights.safetensors")


__all__ = [
    "ParityReport",
    "check_tensor_parity",
    "run_mlx_parity_check",
]
