from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from twotower.backend.device import sha256_file
from twotower.config import Stage3Config, TwoTowerConfig, load_config, with_overrides
from twotower.data.dataset import split_parts
from twotower.data.schema import ROI, STATUS_ACCEPT, STATUS_REPEAT_CAPTURE, SliceStack
from twotower.data.synthetic import SyntheticPhantom, generate_phantom_dataset
from twotower.metrics.detection import evaluate_3d_roi_detection_by_part
from twotower.model.backbone import FrozenDINOBackbone
from twotower.model.twotower import PrefixCache, TwoTowerModel
from twotower.pipeline.stage3_metrology import refine_and_measure_roi
from twotower.training.parts import iter_train_batches, prepare_part
from twotower.training.prefix import PrefixStore

CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def cfg() -> TwoTowerConfig:
    return with_overrides(
        load_config(None),
        runtime={"backend": "cpu", "dtype": "fp32", "size_buckets": [64], "slice_batch": 4},
        model={"backbone": "vit_small_patch16_dinov3.lvd1689m", "heads": 6, "R_max": 32},
        prior={"n_views": 2, "H1": 32},
    )


def _phantom(seed: int) -> SyntheticPhantom:
    return generate_phantom_dataset(n_parts=1, seed=seed, shape=(6, 48, 48))[0]


def _model(cfg: TwoTowerConfig, seed: int) -> TwoTowerModel:
    torch.manual_seed(seed)
    return TwoTowerModel.from_config(cfg, backbone=FrozenDINOBackbone(cfg.model.backbone, pretrained=False))


def test_prefix_cache_is_not_reused_for_other_weights_or_scans(cfg: TwoTowerConfig, tmp_path: Path) -> None:
    """The on-disk cache outlives a run, so equal part IDs must not imply equal activations."""

    def populate(model: TwoTowerModel, phantom: SyntheticPhantom) -> tuple[dict[str, int], torch.Tensor]:
        store = PrefixStore(PrefixCache(tmp_path), model, 4, device=CPU, dtype=torch.float32, backend="cpu")
        part = prepare_part(phantom, model, cfg, device=CPU, dtype=torch.float32, backend="cpu")
        keys = store.keys(part)
        store.populate(part, keys)
        stats = dict(store.stats)
        return stats, store.load(part, keys, next(iter_train_batches(part, model, 4, CPU)))

    model_a, model_b = _model(cfg, 1), _model(cfg, 2)
    first, second = _phantom(0), _phantom(7)
    assert first.stack.part_id == second.stack.part_id

    cold, prefix_a = populate(model_a, first)
    assert (cold["hits"], cold["misses"]) == (0, 6)
    warm, prefix_warm = populate(model_a, first)
    assert (warm["hits"], warm["misses"]) == (6, 0)
    assert torch.equal(prefix_a, prefix_warm)

    other_weights, prefix_b = populate(model_b, first)
    assert (other_weights["hits"], other_weights["misses"]) == (0, 6)
    assert not torch.allclose(prefix_a, prefix_b)
    other_scan, _ = populate(model_a, second)
    assert (other_scan["hits"], other_scan["misses"]) == (0, 6)


@pytest.mark.parametrize("inner_radius", [0.0, 10.0])
def test_volume_excludes_holes(inner_radius: float) -> None:
    """A ring's hole is subtracted from the Cavalieri volume, not added to it."""
    yy, xx = np.mgrid[:64, :64]
    radius = np.hypot(yy - 32, xx - 32)
    section = (radius <= 20.0) & (radius >= inner_radius)
    volume = np.repeat(section[None], 6, axis=0).astype(np.float32)
    stack = SliceStack(
        values=volume[:, None],
        z=np.arange(6, dtype=np.float64),
        thickness=np.ones(6),
        spacing=(1.0, 1.0),
        valid=np.ones(volume.shape, dtype=np.bool_),
        part_id="ring",
    )
    record = refine_and_measure_roi(
        ROI(
            bbox_mm=((0.0, 0.0, 0.0), (64.0, 64.0, 5.0)),
            slice_range=(0, 6),
            class_id=0,
            score=1.0,
            class_name="pore",
            bbox_px=(2, 2, 62, 62),
        ),
        stack,
        volume[:, None],
        np.zeros((6, 1, 64, 64), dtype=np.float32),
        refiner=None,
        cfg=Stage3Config(),
        mode="self",
        provenance={},
    )
    assert record.volume_mm3.value == pytest.approx(float(volume.sum()), rel=0.03)


def test_roi_detection_does_not_match_across_parts() -> None:
    """A prediction on part A must not count as finding a defect that only part B has."""
    roi = ROI(bbox_mm=((4.0, 4.0, 4.0), (6.0, 6.0, 6.0)), slice_range=(0, 2), class_id=0, score=0.9)
    defect = {"center_mm": (5.0, 5.0, 5.0), "radius_mm": 1.0, "class_id": 0}

    crossed = evaluate_3d_roi_detection_by_part([([roi], []), ([], [defect])])
    assert crossed["recall"] == 0.0
    assert crossed["false_positives_per_part"] == 0.5

    same_part = evaluate_3d_roi_detection_by_part([([roi], [defect]), ([], [])])
    assert same_part["recall"] == 1.0
    assert same_part["false_positives_per_part"] == 0.0


def test_train_provenance_hashes_the_checkpoint_it_wrote(cfg: TwoTowerConfig, tmp_path: Path) -> None:
    path = Path(__file__).resolve().parents[2] / "scripts" / "train.py"
    spec = importlib.util.spec_from_file_location("twotower_script_train_provenance", path)
    assert spec is not None and spec.loader is not None
    train = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train)

    parts = generate_phantom_dataset(n_parts=2, seed=0, shape=(6, 48, 48))
    summary = train.train_multi_seed(
        parts, cfg, seeds=[0], epochs=1, backend="cpu", use_prefix_cache=False, output_dir=tmp_path
    )
    expected = sha256_file(tmp_path / "twotower_seed0.safetensors")
    assert summary["provenance"]["weights_sha256"] == expected
    saved = json.loads((tmp_path / "train_metrics.json").read_text(encoding="utf-8"))
    assert saved["provenance"]["weights_sha256"] == expected


def test_split_parts_keeps_part_ids_together() -> None:
    parts = generate_phantom_dataset(n_parts=4, seed=0, shape=(6, 48, 48))
    train, val = split_parts([*parts, *parts], val_fraction=0.25, seed=0)
    assert (len(train), len(val)) == (6, 2)
    assert {p.stack.part_id for p in train}.isdisjoint({p.stack.part_id for p in val})


def test_with_overrides_ignores_none_and_revalidates(cfg: TwoTowerConfig) -> None:
    out = with_overrides(cfg, runtime={"slice_batch": 2, "backend": None})
    assert (out.runtime.slice_batch, out.runtime.backend) == (2, "cpu")
    with pytest.raises(ValueError):
        with_overrides(cfg, runtime={"slice_batch": 0})


@pytest.mark.parametrize(
    ("where", "target", "truncated"),
    [
        ("inside", (slice(2, 6), slice(20, 40), slice(20, 40)), False),
        ("across the full width", (slice(2, 6), slice(20, 40), slice(0, 64)), True),
        ("one side", (slice(2, 6), slice(20, 40), slice(44, 64)), True),
        ("first slice", (slice(0, 6), slice(20, 40), slice(20, 40)), True),
        ("last slice", (slice(2, 8), slice(20, 40), slice(20, 40)), True),
        ("invalid pixels", (slice(2, 6), slice(20, 40), slice(20, 40)), True),
    ],
)
def test_target_cut_off_by_scan_edge_is_flagged_for_rescan(
    where: str, target: tuple[slice, slice, slice], truncated: bool
) -> None:
    volume = np.zeros((8, 64, 64), dtype=np.float32)
    volume[target] = 1.0
    valid = np.ones(volume.shape, dtype=np.bool_)
    if where == "invalid pixels":
        valid[:, :, 40:] = False
    stack = SliceStack(
        values=volume[:, None],
        z=np.arange(8, dtype=np.float64),
        thickness=np.ones(8),
        spacing=(1.0, 1.0),
        valid=valid,
        part_id="edge",
    )
    # The crop has no margin in z, as in Stage 2, so touching the crop alone must not count.
    zs, ys, xs = target
    record = refine_and_measure_roi(
        ROI(
            bbox_mm=((0.0, 0.0, 0.0), (64.0, 64.0, 7.0)),
            slice_range=(zs.start, zs.stop),
            class_id=0,
            score=1.0,
            class_name="pore",
            bbox_px=(ys.start - 4, max(0, xs.start - 4), ys.stop + 4, min(64, xs.stop + 4)),
        ),
        stack,
        volume[:, None],
        np.zeros((8, 1, 64, 64), dtype=np.float32),
        refiner=None,
        cfg=Stage3Config(min_match_fraction=0.0),
        mode="self",
        provenance={},
    )
    assert record.status == (STATUS_REPEAT_CAPTURE if truncated else STATUS_ACCEPT)
    assert ("cut off by the edge of the scan" in record.reason) == truncated
