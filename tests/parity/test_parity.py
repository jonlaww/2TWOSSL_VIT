from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from safetensors.torch import load_file as safetensors_load_file
from torch import nn

from twotower.backend.device import get_torch_device, is_available
from twotower.backend.precision import autocast_context, resolve_dtype
from twotower.data.schema import VIEW_TYPE_FLAT, VIEW_TYPE_PROJECTION, ViewSet
from twotower.mlx_port import (
    EXPORT_FORMAT_VERSION,
    MLX_AVAILABLE,
    check_tensor_parity,
    export_weights_safetensors,
    load_exported_metadata,
    parse_arch_config,
    run_mlx_parity_check,
)
from twotower.model.adapter import GatedCrossAttention
from twotower.model.backbone import FrozenDINOBackbone
from twotower.model.geometry import LiveGeometryMLP, PriorGeometryMLP
from twotower.model.heads import ClassificationHead
from twotower.model.refiner import Stride1CNNRefiner
from twotower.model.tower1 import encode_tower1_macro, encode_tower1_matched
from twotower.model.twotower import TwoTowerModel

_FAST_BACKBONE = "vit_small_patch16_dinov3"
_ACCELERATORS = ("mps", "cuda", "tpu")


def _build_small_twotower(seed: int = 0) -> TwoTowerModel:
    """Create a small, fast TwoTowerModel with pretrained=False and active (non-zero alpha) adapters."""
    torch.manual_seed(seed)
    backbone = FrozenDINOBackbone(_FAST_BACKBONE, pretrained=False)
    model = TwoTowerModel(
        backbone=backbone,
        inject_layers=[4, 8],
        heads=6,
        tau_init=0.1,
        num_classes=3,
        use_tower1=True,
        retrieval_layer="final",
    )
    with torch.no_grad():
        for idx, adapter in enumerate(model.adapters.values()):
            assert isinstance(adapter, GatedCrossAttention)
            adapter.alpha.fill_(0.35 + 0.1 * idx)
    model.eval()
    return model


def _build_three_twotower_fixtures() -> list[dict[str, Any]]:
    """Build 3 diverse synthetic Two-Tower fixtures covering nominal, self-topology, and dummy-slice paths."""
    fixtures: list[dict[str, Any]] = []
    specs = [
        {"seed": 11, "use_matched": True, "slice_valid": [True, True], "fg_fraction": 1.0},
        {"seed": 22, "use_matched": False, "slice_valid": [True, True], "fg_fraction": 0.5},
        {"seed": 33, "use_matched": True, "slice_valid": [True, False], "fg_fraction": 0.75},
    ]

    for spec in specs:
        rng = np.random.default_rng(int(spec["seed"]))
        v_views, h1, w1 = 4, 32, 32
        batch_size, h2, w2 = 2, 64, 64

        view_imgs = rng.standard_normal((v_views, 3, h1, w1)).astype(np.float32)
        view_geom = np.array(
            [
                [0.0, 0.0, float(VIEW_TYPE_FLAT), 1.0],
                [0.0, 1.0, float(VIEW_TYPE_FLAT), 1.0],
                [0.0, 2.0, float(VIEW_TYPE_FLAT), 1.0],
                [0.785, np.nan, float(VIEW_TYPE_PROJECTION), 1.0],
            ],
            dtype=np.float32,
        )
        alpha = np.zeros((v_views, h1, w1), dtype=np.float32)
        active_h = max(16, round(h1 * float(spec["fg_fraction"])))
        alpha[:, :active_h, :] = 1.0

        view_set = ViewSet(images=view_imgs, geom=view_geom, alpha=alpha)
        live_imgs = torch.from_numpy(rng.standard_normal((batch_size, 3, h2, w2)).astype(np.float32))
        matched_imgs = (
            torch.from_numpy(rng.standard_normal((batch_size, 3, h2, w2)).astype(np.float32))
            if spec["use_matched"]
            else None
        )
        z_mm = torch.tensor([1.0 + 0.5 * int(spec["seed"]), 1.5 + 0.5 * int(spec["seed"])], dtype=torch.float32)
        valid_mask = torch.ones((batch_size, h2, w2), dtype=torch.bool)
        slice_valid = torch.tensor(spec["slice_valid"], dtype=torch.bool)

        fixtures.append(
            {
                "view_set": view_set,
                "live_imgs": live_imgs,
                "matched_imgs": matched_imgs,
                "z_mm": z_mm,
                "valid_mask": valid_mask,
                "slice_valid": slice_valid,
                "r_max": 16,
            }
        )
    return fixtures


def _run_twotower_fixture(
    model: TwoTowerModel,
    fixture: dict[str, Any],
    backend: str,
    dtype: torch.dtype,
) -> dict[str, torch.Tensor]:
    device = get_torch_device(backend)
    with torch.no_grad(), autocast_context(backend, dtype):
        prior = encode_tower1_macro(
            model.backbone,
            fixture["view_set"],
            inject_layers=model.inject_layers,
            r_max=int(fixture["r_max"]),
            device=device,
            dtype=dtype,
        )
        matched_imgs: torch.Tensor | None = fixture["matched_imgs"]
        if matched_imgs is not None:
            matched = encode_tower1_matched(
                model.backbone,
                matched_imgs.to(device=device),
                fixture["z_mm"].to(device=device),
                fixture["valid_mask"].to(device=device),
                inject_layers=model.inject_layers,
                device=device,
                dtype=dtype,
            )
            prior = prior.with_matched(matched)

        outputs = model.forward_slices(
            fixture["live_imgs"].to(device=device),
            fixture["z_mm"].to(device=device),
            prior,
            slice_valid=fixture["slice_valid"].to(device=device),
        )
    return {k: v.detach().to(device="cpu", dtype=torch.float32) for k, v in outputs.items()}


def test_t7_backend_parity_vs_cpu_fp32() -> None:
    """T-7: Compare TwoTower final patch tokens on every available PyTorch accelerator vs CPU fp32 (3 fixtures)."""
    cpu_model = _build_small_twotower(seed=42)
    fixtures = _build_three_twotower_fixtures()

    cpu_outputs = [
        _run_twotower_fixture(cpu_model, fx, backend="cpu", dtype=torch.float32) for fx in fixtures
    ]

    # Always validate CPU fp32 reference outputs and check_tensor_parity invariants.
    for idx, out in enumerate(cpu_outputs):
        tokens = out["tokens"]
        assert tokens.shape == (2, 16, cpu_model.backbone.embed_dim)
        assert torch.isfinite(tokens).all(), f"Non-finite CPU tokens on fixture {idx}"
        assert torch.isfinite(out["logits"]).all()
        assert torch.isfinite(out["retrieval"]).all()
        self_rep = check_tensor_parity(tokens, tokens, max_abs_diff_tol=1e-6, min_cosine_tol=0.999999)
        assert self_rep.passed
        assert self_rep.max_abs_diff == 0.0
        assert self_rep.mean_cosine == pytest.approx(1.0, abs=1e-9)

    # Validate parity on every available PyTorch accelerator (MPS on Apple Silicon, CUDA, TPU).
    available_accels = [b for b in _ACCELERATORS if is_available(b)]
    for backend in available_accels:
        device = get_torch_device(backend)
        dtype = resolve_dtype(backend)
        accel_model = copy.deepcopy(cpu_model).to(device=device)
        accel_model.eval()

        for idx, (fx, ref_out) in enumerate(zip(fixtures, cpu_outputs, strict=True)):
            cand_out = _run_twotower_fixture(accel_model, fx, backend=backend, dtype=dtype)
            report = check_tensor_parity(
                ref_out["tokens"],
                cand_out["tokens"],
                max_abs_diff_tol=float("inf"),
                min_cosine_tol=0.999,
            )
            assert report.passed, (
                f"T-7 parity failed on {backend} ({dtype}) fixture {idx}: "
                f"mean_cosine={report.mean_cosine:.6f} < 0.999, max_abs_diff={report.max_abs_diff:.4e}"
            )
            assert report.mean_cosine >= 0.999
            assert torch.isfinite(cand_out["logits"]).all()
            assert torch.isfinite(cand_out["retrieval"]).all()

            logits_rep = check_tensor_parity(
                ref_out["logits"],
                cand_out["logits"],
                max_abs_diff_tol=float("inf"),
                min_cosine_tol=0.999,
            )
            assert logits_rep.passed


def test_t8_export_weights_safetensors_metadata_roundtrip(tmp_path: Path) -> None:
    """T-8 (all platforms): export_weights_safetensors exports weights and reloads architecture metadata cleanly."""
    model = _build_small_twotower(seed=7)
    out_path = tmp_path / "twotower_fp32.safetensors"

    written = export_weights_safetensors(
        model,
        out_path,
        metadata={"experiment": "t8_unit", "mode": "nominal"},
        dtype="fp32",
    )
    assert written == out_path
    assert out_path.is_file()

    meta = load_exported_metadata(out_path)
    assert meta["format"] == EXPORT_FORMAT_VERSION
    assert meta["model_class"] == "TwoTowerModel"
    assert meta["export_dtype"] == "float32"
    assert meta["experiment"] == "t8_unit"
    assert meta["mode"] == "nominal"

    arch = parse_arch_config(meta)
    assert arch["format"] == EXPORT_FORMAT_VERSION
    assert arch["backbone"] == _FAST_BACKBONE
    assert arch["dim"] == model.backbone.embed_dim
    assert arch["patch_size"] == model.backbone.patch_size
    assert arch["n_blocks"] == model.backbone.n_blocks
    assert arch["inject_layers"] == [4, 8]
    assert arch["num_classes"] == 3

    module_types = {entry["type"] for entry in arch["modules"]}
    assert {
        "PriorGeometryMLP",
        "LiveGeometryMLP",
        "GatedCrossAttention",
        "ClassificationHead",
        "Stride1CNNRefiner",
    }.issubset(module_types)

    # Verify exported tensors match the PyTorch state_dict exactly.
    loaded_tensors = safetensors_load_file(str(out_path), device="cpu")
    ref_state = model.state_dict()
    assert set(loaded_tensors.keys()) == set(ref_state.keys())
    for key, ref_t in ref_state.items():
        assert loaded_tensors[key].shape == ref_t.shape
        assert torch.equal(loaded_tensors[key], ref_t.detach().cpu())

    # Verify fp16 export preserves dtype metadata cleanly.
    fp16_path = tmp_path / "twotower_fp16.safetensors"
    export_weights_safetensors(model, fp16_path, dtype="fp16")
    fp16_meta = load_exported_metadata(fp16_path)
    assert fp16_meta["export_dtype"] == "float16"


class _SmallTrainableTwoTowerHead(nn.Module):
    """Lightweight composite module mirroring TwoTower's trainable MLX-ported pipeline."""

    def __init__(self, dim: int = 32, heads: int = 4, num_classes: int = 3) -> None:
        super().__init__()
        self.inject_layers = [4, 8]
        self.g1_mlp = PriorGeometryMLP(dim=dim, n_bands=4, hidden_dim=32)
        self.g2_mlp = LiveGeometryMLP(dim=dim, n_bands=4, hidden_dim=32)
        self.adapters = nn.ModuleDict(
            {
                "4": GatedCrossAttention(dim=dim, heads=heads, tau_init=0.1),
                "8": GatedCrossAttention(dim=dim, heads=heads, tau_init=0.15),
            }
        )
        with torch.no_grad():
            self.adapters["4"].alpha.fill_(0.4)
            self.adapters["8"].alpha.fill_(-0.3)
        self.cls_head = ClassificationHead(dim=dim, num_classes=num_classes)


def test_t8_mlx_vs_pytorch_cpu_fp32_parity() -> None:
    """T-8: Full MLX vs PyTorch CPU fp32 parity (max_abs_diff <= 1e-3, mean_cosine >= 0.9999 on 3 fixtures)."""
    if not MLX_AVAILABLE:
        pytest.skip("mlx not installed")

    torch.manual_seed(99)
    dim = 32
    composite = _SmallTrainableTwoTowerHead(dim=dim, heads=4, num_classes=3)
    composite.eval()

    composite_fixtures: list[dict[str, Any]] = []
    for idx in range(3):
        rng = np.random.default_rng(500 + idx)
        b, m, r = 2, 16, 12
        prior_coords = rng.uniform(-1.0, 1.0, size=(b, r, 4)).astype(np.float32)
        prior_coords[:, 0:3, 1] = np.nan  # test NaN z-coordinate handling for projections
        prior_vt = rng.integers(0, 3, size=(b, r), dtype=np.int64)
        live_coords = rng.uniform(-1.0, 1.0, size=(b, m, 3)).astype(np.float32)
        kv_mask = np.ones((b, r), dtype=np.bool_)
        kv_mask[:, -2:] = False
        if idx == 2:
            kv_mask[1, :] = False  # padded dummy slice safe-mask guard (R-AD-2)

        composite_fixtures.append(
            {
                "x1": rng.standard_normal((b, r, dim)).astype(np.float32),
                "x2": rng.standard_normal((b, m, dim)).astype(np.float32),
                "prior_coords": prior_coords,
                "prior_view_type": prior_vt,
                "live_coords": live_coords,
                "kv_mask": kv_mask,
            }
        )

    comp_report = run_mlx_parity_check(
        composite,
        composite_fixtures,
        max_abs_diff_tol=1e-3,
        min_cosine_tol=0.9999,
        export_dtype="fp32",
    )
    assert comp_report.passed, (
        f"T-8 composite MLX parity failed: max_abs_diff={comp_report.max_abs_diff:.4e}, "
        f"mean_cosine={comp_report.mean_cosine:.6f}"
    )
    assert comp_report.num_fixtures == 3
    assert comp_report.max_abs_diff <= 1e-3
    assert comp_report.mean_cosine >= 0.9999

    # Also verify Stride1CNNRefiner parity across 3 fixtures.
    refiner = Stride1CNNRefiner(in_channels=4, channels=32, num_groups=8)
    refiner.eval()
    refiner_fixtures = [
        {"x": np.random.default_rng(600 + i).standard_normal((2, 4, 32, 32)).astype(np.float32)}
        for i in range(3)
    ]
    ref_report = run_mlx_parity_check(
        refiner,
        refiner_fixtures,
        max_abs_diff_tol=1e-3,
        min_cosine_tol=0.9999,
        export_dtype="fp32",
    )
    assert ref_report.passed, (
        f"T-8 refiner MLX parity failed: max_abs_diff={ref_report.max_abs_diff:.4e}, "
        f"mean_cosine={ref_report.mean_cosine:.6f}"
    )
    assert ref_report.num_fixtures == 3
    assert ref_report.max_abs_diff <= 1e-3
    assert ref_report.mean_cosine >= 0.9999
