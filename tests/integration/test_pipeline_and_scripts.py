from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
import torch
import yaml

from twotower.config import TwoTowerConfig, load_config
from twotower.data.schema import (
    STATUS_COLLECT_DIFFERENT_DATA,
    MeasurementRecord,
)
from twotower.data.synthetic import generate_synthetic_phantom
from twotower.model.backbone import (
    LICENSE_DINOV2,
    LICENSE_DINOV3,
    FrozenDINOBackbone,
)
from twotower.model.twotower import TwoTowerModel
from twotower.pipeline.run import PipelineResult, run_pipeline
from twotower.retrieval.memory_bank import MemoryBankBaseline

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"

FAST_DINOV3_BACKBONE = "vit_small_patch16_dinov3.lvd1689m"
FAST_DINOV2_BACKBONE = "vit_small_patch14_dinov2.lvd142m"

EXPECTED_RECORD_KEYS = {
    "target_id",
    "class",
    "score",
    "mode",
    "roi_bbox_mm",
    "volume_mm3",
    "surface_area_mm2",
    "principal_axes",
    "delta_to_nominal_mm",
    "sigma_xy_mm",
    "sigma_z_mm",
    "match_fraction",
    "status",
    "reason",
    "provenance",
}

EXPECTED_PROVENANCE_KEYS = {
    "backend",
    "dtype",
    "device_name",
    "backbone",
    "license",
    "weights_sha256",
    "config_sha256",
    "code_version",
    "torch_version",
}


def _load_script_module(script_name: str) -> ModuleType:
    """Import a CLI script from `scripts/<script_name>.py` without mutating `sys.path`."""
    script_path = SCRIPTS_DIR / f"{script_name}.py"
    if not script_path.is_file():
        raise FileNotFoundError(f"Script not found: {script_path}")
    spec = importlib.util.spec_from_file_location(f"twotower_script_{script_name}", script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to build module spec for {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_fast_config(
    *,
    mode: str = "nominal",
    backbone: str = FAST_DINOV3_BACKBONE,
    size_buckets: list[int] | None = None,
    h1: int = 32,
    r_max: int = 32,
    n_views: int = 2,
    slice_batch: int = 4,
    dinov3_reviewed: bool = False,
    stage2_threshold: float = 0.5,
) -> TwoTowerConfig:
    cfg = load_config(None)
    dumped = cfg.model_dump()
    dumped["runtime"]["backend"] = "cpu"
    dumped["runtime"]["dtype"] = "fp32"
    dumped["runtime"]["size_buckets"] = size_buckets if size_buckets is not None else [64]
    dumped["runtime"]["slice_batch"] = slice_batch
    dumped["model"]["backbone"] = backbone
    dumped["model"]["inject_layers"] = [4, 8]
    dumped["model"]["heads"] = 6
    dumped["model"]["R_max"] = r_max
    dumped["prior"]["mode"] = mode
    dumped["prior"]["n_views"] = n_views
    dumped["prior"]["H1"] = h1
    dumped["stage2"]["threshold"] = stage2_threshold
    dumped["stage2"]["min_slices"] = 2
    dumped["train"]["seeds"] = [0]
    dumped["train"]["warmup_steps"] = 1
    dumped["legal"]["dinov3_reviewed"] = dinov3_reviewed
    return TwoTowerConfig.model_validate(dumped)


def _write_config_yaml(cfg: TwoTowerConfig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(cfg.model_dump(), handle, sort_keys=False)
    return path


@pytest.fixture(scope="module")
def fast_dinov3_backbone() -> FrozenDINOBackbone:
    return FrozenDINOBackbone(FAST_DINOV3_BACKBONE, pretrained=False)


def _assert_valid_measurement_record(
    rec: MeasurementRecord,
    *,
    expected_mode: str,
    expected_backbone: str,
    expected_license: str,
) -> None:
    json_str = rec.to_json()
    parsed = json.loads(json_str)
    assert set(parsed.keys()) == EXPECTED_RECORD_KEYS
    assert "class_name" not in parsed
    assert parsed["mode"] == expected_mode

    # Validate §7.7 provenance fields (R-BE-2, R-BB-4)
    prov = parsed["provenance"]
    assert EXPECTED_PROVENANCE_KEYS.issubset(prov.keys())
    assert prov["backend"] == "cpu"
    assert prov["dtype"] == "float32"
    assert prov["backbone"] == expected_backbone
    assert prov["license"] == expected_license
    assert prov["code_version"]

    # Round-trip deserialization matches original record exactly
    restored = MeasurementRecord.model_validate_json(json_str)
    assert restored == rec


def test_run_pipeline_end_to_end_nominal_and_self_modes(
    fast_dinov3_backbone: FrozenDINOBackbone,
    tmp_path: Path,
) -> None:
    """End-to-end `run_pipeline` smoke test in BOTH `nominal` and `self` (Self-Topology) modes."""
    phantom = generate_synthetic_phantom(
        shape=(12, 48, 48),
        spacing_mm=(0.5, 0.5, 0.5),
        slice_thickness_mm=0.5,
        noise_sigma=0.015,
        n_pores=1,
        n_inclusions=0,
        n_surface=0,
        part_type="box",
        seed=12,
    )

    torch.manual_seed(0)
    model = TwoTowerModel(
        backbone=fast_dinov3_backbone,
        inject_layers=[4, 8],
        heads=6,
        tau_init=0.1,
        num_classes=3,
        use_tower1=True,
        retrieval_layer="final",
    )
    # Bias class-0 logits slightly positive so Stage 2 reliably emits at least one 3D candidate ROI
    # and Stage 3 metrology + MeasurementRecord JSON serialization are exercised end-to-end.
    with torch.no_grad():
        model.cls_head.proj.bias.copy_(torch.tensor([1.2, -3.0, -3.0], dtype=torch.float32))
    model.eval()

    # --- 1. Nominal-Prior Mode ---
    cfg_nominal = _make_fast_config(mode="nominal", n_views=2, h1=32, r_max=32, slice_batch=4)
    cfg_nominal_path = _write_config_yaml(cfg_nominal, tmp_path / "nominal.yaml")

    res_nom = run_pipeline(
        stack=phantom.stack,
        model=model,
        cfg=cfg_nominal,
        nominal_mesh=phantom.nominal_mesh,
        nominal_volume=phantom.nominal_volume,
        backend="cpu",
        config_path=cfg_nominal_path,
        use_refiner_model=True,
        skip_registration=True,
    )
    assert isinstance(res_nom, PipelineResult)
    assert res_nom.probs.shape == (12, 3, 48, 48)
    assert res_nom.probs.dtype == np.float32
    assert res_nom.retrieval.shape == (12, 1, 48, 48)
    assert res_nom.retrieval.dtype == np.float32
    assert np.isfinite(res_nom.probs).all()
    assert np.isfinite(res_nom.retrieval).all()
    assert len(res_nom.rois) >= 1
    assert len(res_nom.records) == len(res_nom.rois)
    assert len(res_nom.provenance["config_sha256"]) == 64

    for rec in res_nom.records:
        _assert_valid_measurement_record(
            rec,
            expected_mode="nominal",
            expected_backbone=FAST_DINOV3_BACKBONE,
            expected_license=LICENSE_DINOV3,
        )
        assert rec.delta_to_nominal_mm is not None

    # --- 2. Self-Topology Mode ---
    cfg_self = _make_fast_config(mode="self", n_views=2, h1=32, r_max=32, slice_batch=4)
    cfg_self_path = _write_config_yaml(cfg_self, tmp_path / "self.yaml")

    res_self = run_pipeline(
        stack=phantom.stack,
        model=model,
        cfg=cfg_self,
        nominal_mesh=None,
        nominal_volume=None,
        backend="cpu",
        config_path=cfg_self_path,
        use_refiner_model=True,
    )
    assert isinstance(res_self, PipelineResult)
    assert res_self.probs.shape == (12, 3, 48, 48)
    assert res_self.retrieval.shape == (12, 1, 48, 48)
    assert len(res_self.rois) >= 1
    assert len(res_self.records) == len(res_self.rois)
    assert len(res_self.provenance["config_sha256"]) == 64

    for rec in res_self.records:
        _assert_valid_measurement_record(
            rec,
            expected_mode="self",
            expected_backbone=FAST_DINOV3_BACKBONE,
            expected_license=LICENSE_DINOV3,
        )
        assert rec.delta_to_nominal_mm is None

    # --- 3. Self-Topology Mode with outer-surface delta request -> collect_different_data (R-IN-5) ---
    res_self_delta = run_pipeline(
        stack=phantom.stack,
        model=model,
        cfg=cfg_self,
        backend="cpu",
        config_path=cfg_self_path,
        request_outer_surface_delta=True,
        use_refiner_model=False,
    )
    assert len(res_self_delta.records) >= 1
    for rec in res_self_delta.records:
        assert rec.status == STATUS_COLLECT_DIFFERENT_DATA
        assert "Self-Topology" in rec.reason
        assert rec.delta_to_nominal_mm is None


def test_t12_prior_reliance_controls_ablate_script(tmp_path: Path) -> None:
    """T-12: `scripts/ablate.py` runs Full Nominal, No-Tower-1 (adapters={}), Wrong-Part-Tower-1,
    Self-Topology, and an N-view sweep, writing both the comparison Markdown table and JSON report.
    """
    ablate_mod = _load_script_module("ablate")
    cfg = _make_fast_config(mode="nominal", n_views=4, h1=32, r_max=32, slice_batch=4)
    cfg_path = _write_config_yaml(cfg, tmp_path / "ablate_cfg.yaml")
    out_dir = tmp_path / "ablations"

    results: dict[str, Any] = ablate_mod.main(
        [
            "--config",
            str(cfg_path),
            "--n-views",
            "0",
            "4",
            "--seeds",
            "0",
            "--n-parts",
            "4",
            "--shape",
            "8",
            "48",
            "48",
            "--epochs",
            "1",
            "--backend",
            "cpu",
            "--no-pretrained",
            "--output-dir",
            str(out_dir),
        ]
    )

    json_path = out_dir / "ablation_results.json"
    md_path = out_dir / "ablation_report.md"
    assert json_path.is_file(), "T-12 failed: ablation_results.json was not written."
    assert md_path.is_file(), "T-12 failed: ablation_report.md was not written."
    assert results["json_path"] == str(json_path)
    assert results["markdown_path"] == str(md_path)

    # Validate persisted JSON report contents
    saved_json = json.loads(json_path.read_text(encoding="utf-8"))
    assert saved_json["milestone"] == "M6"
    assert saved_json["seeds"] == [0]
    assert saved_json["n_views_list"] == [0, 4]

    # R-TR-5: part-level split has zero overlap
    train_ids = set(saved_json["train_part_ids"])
    val_ids = set(saved_json["val_part_ids"])
    assert len(train_ids) >= 1 and len(val_ids) >= 1
    assert train_ids.isdisjoint(val_ids)

    # T-12 required prior-reliance controls
    expected_controls = {"full_nominal", "no_tower1", "wrong_part_tower1", "self_topology"}
    assert set(saved_json["prior_controls"].keys()) == expected_controls
    for cond_name in expected_controls:
        cond = saved_json["prior_controls"][cond_name]
        assert len(cond["per_seed"]) == 1
        agg = cond["aggregate"]
        for metric_key in (
            "patch_auroc",
            "recall_at_1pct_fpr",
            "roi_recall",
            "roi_fp_per_part",
            "dice",
            "stage1_ms_per_slice",
            "prior_render_ms_per_part",
        ):
            assert metric_key in agg
            assert "mean" in agg[metric_key] and "std" in agg[metric_key]

    # M6 N-view sweep entries (N=0 -> V=3 tri-planar flats, N=4 -> V=7)
    sweep = saved_json["view_count_sweep"]
    assert set(sweep.keys()) == {"0", "4"}
    assert sweep["0"]["total_macro_views"] == 3
    assert sweep["4"]["total_macro_views"] == 7

    # Provenance fields present in JSON
    assert EXPECTED_PROVENANCE_KEYS.issubset(saved_json["provenance"].keys())
    assert saved_json["provenance"]["backend"] == "cpu"
    assert len(saved_json["provenance"]["config_sha256"]) == 64

    # Validate Markdown comparison table contains all 4 controls and N-view sweep rows
    md_text = md_path.read_text(encoding="utf-8")
    assert "## 1. Prior-Reliance Controls & Mode Comparison" in md_text
    assert "## 2. View-Count Sweep" in md_text
    for cond_name in expected_controls:
        assert f"| `{cond_name}` |" in md_text
    assert "| 0 | 3 |" in md_text
    assert "| 4 | 7 |" in md_text


def test_infer_script_commercial_license_gate_and_smoke(tmp_path: Path) -> None:
    """R-BB-4: `scripts/infer.py --commercial` blocks DINOv3 without `legal.dinov3_reviewed: true`
    and succeeds once reviewed (or on Apache-2.0 DINOv2).
    """
    infer_mod = _load_script_module("infer")

    # Save a small synthetic Path A `.npz` file
    phantom = generate_synthetic_phantom(
        shape=(8, 48, 48),
        spacing_mm=(0.5, 0.5, 0.5),
        slice_thickness_mm=0.5,
        noise_sigma=0.015,
        n_pores=1,
        n_inclusions=0,
        n_surface=0,
        part_type="box",
        seed=5,
    )
    input_npz = tmp_path / "scan_part.npz"
    np.savez(
        input_npz,
        volume=phantom.stack.values[:, 0, :, :],
        nominal_volume=phantom.nominal_volume,
        spacing_mm=np.array([0.5, 0.5, 0.5], dtype=np.float64),
        slice_thickness_mm=0.5,
        part_id="infer_test_part",
    )

    # 1. Blocked: DINOv3 + --commercial + dinov3_reviewed=False -> PermissionError
    cfg_blocked = _make_fast_config(
        mode="self",
        backbone=FAST_DINOV3_BACKBONE,
        dinov3_reviewed=False,
    )
    cfg_blocked_path = _write_config_yaml(cfg_blocked, tmp_path / "cfg_blocked.yaml")
    out_blocked = tmp_path / "out_blocked.json"

    with pytest.raises(PermissionError, match="DINOv3"):
        infer_mod.main(
            [
                "--config",
                str(cfg_blocked_path),
                "--input",
                str(input_npz),
                "--output",
                str(out_blocked),
                "--mode",
                "self",
                "--backend",
                "cpu",
                "--commercial",
                "--no-pretrained",
            ]
        )
    assert not out_blocked.exists()

    # 2. Allowed: DINOv3 + --commercial + dinov3_reviewed=True -> succeeds and writes JSON
    cfg_reviewed = _make_fast_config(
        mode="self",
        backbone=FAST_DINOV3_BACKBONE,
        dinov3_reviewed=True,
    )
    cfg_reviewed_path = _write_config_yaml(cfg_reviewed, tmp_path / "cfg_reviewed.yaml")
    out_reviewed = tmp_path / "out_reviewed.json"

    res_reviewed = infer_mod.main(
        [
            "--config",
            str(cfg_reviewed_path),
            "--input",
            str(input_npz),
            "--output",
            str(out_reviewed),
            "--mode",
            "self",
            "--backend",
            "cpu",
            "--commercial",
            "--no-pretrained",
            "--request-outer-surface-delta",
        ]
    )
    assert out_reviewed.is_file()
    payload = json.loads(out_reviewed.read_text(encoding="utf-8"))
    assert isinstance(payload, list) and len(payload) >= 1
    assert payload[0]["status"] == STATUS_COLLECT_DIFFERENT_DATA
    assert payload[0]["provenance"]["license"] == LICENSE_DINOV3
    assert isinstance(res_reviewed, PipelineResult)

    # 3. Allowed: DINOv2 (Apache-2.0) + --commercial + dinov3_reviewed=False
    cfg_dinov2 = _make_fast_config(
        mode="self",
        backbone=FAST_DINOV2_BACKBONE,
        size_buckets=[56],
        h1=28,
        dinov3_reviewed=False,
    )
    cfg_dinov2_path = _write_config_yaml(cfg_dinov2, tmp_path / "cfg_dinov2.yaml")
    out_dinov2 = tmp_path / "out_dinov2.json"

    res_dinov2 = infer_mod.main(
        [
            "--config",
            str(cfg_dinov2_path),
            "--input",
            str(input_npz),
            "--output",
            str(out_dinov2),
            "--mode",
            "self",
            "--backend",
            "cpu",
            "--commercial",
            "--no-pretrained",
        ]
    )
    assert out_dinov2.is_file()
    assert res_dinov2.provenance["license"] == LICENSE_DINOV2


def test_train_script_single_step_smoke(tmp_path: Path) -> None:
    """Smoke test `scripts/train.py` for 1 fast synthetic optimizer step with `--no-pretrained`."""
    train_mod = _load_script_module("train")
    cfg = _make_fast_config(
        mode="nominal",
        n_views=2,
        h1=32,
        r_max=32,
        slice_batch=8,
    )
    cfg_path = _write_config_yaml(cfg, tmp_path / "train_cfg.yaml")
    out_dir = tmp_path / "train_out"
    prefix_dir = tmp_path / "prefix_cache"

    summary = train_mod.main(
        [
            "--config",
            str(cfg_path),
            "--synthetic",
            "--n-parts",
            "2",
            "--shape",
            "8",
            "48",
            "48",
            "--val-fraction",
            "0.5",
            "--epochs",
            "1",
            "--seeds",
            "0",
            "--backend",
            "cpu",
            "--no-pretrained",
            "--prefix-cache-dir",
            str(prefix_dir),
            "--output-dir",
            str(out_dir),
        ]
    )

    assert summary["seeds"] == [0]
    assert set(summary["train_part_ids"]).isdisjoint(set(summary["val_part_ids"]))
    assert len(summary["per_seed"]) == 1
    seed_run = summary["per_seed"][0]
    assert seed_run["total_steps"] == 1
    assert seed_run["parameter_counts"]["trainable"] > 0
    assert seed_run["parameter_counts"]["frozen"] > 0
    assert (
        seed_run["parameter_counts"]["trainable"] + seed_run["parameter_counts"]["frozen"]
        == seed_run["parameter_counts"]["total"]
    )
    assert seed_run["prefix_cache"]["enabled"] is True
    assert seed_run["prefix_cache"]["stored"] > 0

    # Artifacts saved to disk
    ckpt_path = out_dir / "twotower_seed0.safetensors"
    metrics_path = out_dir / "train_metrics.json"
    assert ckpt_path.is_file()
    assert metrics_path.is_file()
    loaded_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert "aggregate" in loaded_metrics
    assert "patch_auroc" in loaded_metrics["aggregate"]
    assert "recall_at_1pct_fpr" in loaded_metrics["aggregate"]
    assert EXPECTED_PROVENANCE_KEYS.issubset(loaded_metrics["provenance"].keys())


def test_baseline_script_smoke(tmp_path: Path) -> None:
    """Smoke test `scripts/baseline.py` with `--no-pretrained` and safetensors bank persistence."""
    baseline_mod = _load_script_module("baseline")
    cfg = _make_fast_config(mode="nominal", slice_batch=4)
    cfg_path = _write_config_yaml(cfg, tmp_path / "baseline_cfg.yaml")
    report_path = tmp_path / "baseline_report.json"
    bank_path = tmp_path / "memory_bank.safetensors"

    report = baseline_mod.main(
        [
            "--config",
            str(cfg_path),
            "--synthetic",
            "--n-good",
            "2",
            "--n-eval",
            "2",
            "--shape",
            "8",
            "48",
            "48",
            "--seeds",
            "0",
            "--bank-size",
            "24",
            "--backend",
            "cpu",
            "--no-pretrained",
            "--save-bank",
            str(bank_path),
            "--output",
            str(report_path),
        ]
    )

    assert report_path.is_file()
    assert bank_path.is_file()
    assert report["milestone"] == "M2"
    assert set(report["good_part_ids"]).isdisjoint(set(report["eval_part_ids"]))
    assert len(report["per_seed"]) == 1
    assert report["per_seed"][0]["bank_entries"] <= 24

    saved_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert "patch_auroc" in saved_report["aggregate"]
    assert "recall_at_1pct_fpr" in saved_report["aggregate"]
    assert EXPECTED_PROVENANCE_KEYS.issubset(saved_report["provenance"].keys())

    reloaded_bank = MemoryBankBaseline.load(bank_path)
    assert reloaded_bank.is_fitted
    assert reloaded_bank.num_entries == report["per_seed"][0]["bank_entries"]


def test_benchmark_script_smoke(tmp_path: Path) -> None:
    """Smoke test `scripts/benchmark.py` on CPU with `--no-pretrained`."""
    benchmark_mod = _load_script_module("benchmark")
    cfg = _make_fast_config(mode="nominal", n_views=2, h1=32, r_max=32, slice_batch=4)
    cfg_path = _write_config_yaml(cfg, tmp_path / "bench_cfg.yaml")
    out_dir = tmp_path / "bench_out"

    results = benchmark_mod.main(
        [
            "--config",
            str(cfg_path),
            "--backends",
            "cpu",
            "--shape",
            "8",
            "48",
            "48",
            "--warmup",
            "0",
            "--iters",
            "1",
            "--no-pretrained",
            "--output-dir",
            str(out_dir),
        ]
    )

    assert (out_dir / "benchmark_results.json").is_file()
    assert (out_dir / "benchmark_report.md").is_file()
    assert results["available_backends"] == ["cpu"]
    cpu_entry = results["backends"][0]
    assert cpu_entry["status"] == "ok"
    assert cpu_entry["total_ms_per_slice_mean"] > 0.0
    assert cpu_entry["peak_memory_mb"] > 0.0
