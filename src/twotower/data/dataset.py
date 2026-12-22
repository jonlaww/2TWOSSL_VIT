from __future__ import annotations

import math
import random
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import trimesh

from twotower.data.path_a import load_path_a_file
from twotower.data.schema import SliceStack
from twotower.data.synthetic import SyntheticPhantom


def assert_disjoint_parts(train_ids: set[str], val_ids: set[str]) -> None:
    """R-TR-5 leakage guard: no part_id may appear on both sides of a split."""
    overlap = train_ids & val_ids
    if overlap:
        raise ValueError(f"part_id overlap between splits (R-TR-5): {sorted(overlap)}")


def split_parts(
    parts: Sequence[SyntheticPhantom],
    val_fraction: float = 0.25,
    seed: int = 0,
) -> tuple[list[SyntheticPhantom], list[SyntheticPhantom]]:
    """Split by `part_id` into `(train, val)`, so slices of one part never straddle the split (R-TR-5)."""
    if not parts:
        raise ValueError("parts must be non-empty.")
    if not math.isfinite(val_fraction) or not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}.")

    ids = sorted({p.stack.part_id for p in parts})
    if len(ids) < 2:
        raise ValueError(f"Part-level split requires at least 2 distinct part_ids, got {len(ids)}.")

    random.Random(int(seed)).shuffle(ids)
    n_val = max(1, min(len(ids) - 1, round(len(ids) * val_fraction)))
    val_ids = set(ids[:n_val])
    train = [p for p in parts if p.stack.part_id not in val_ids]
    val = [p for p in parts if p.stack.part_id in val_ids]
    return train, val


def _npz_files(data_dir: str | Path) -> list[Path]:
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")
    files = sorted(root.glob("*.npz"))
    if not files:
        raise ValueError(f"No .npz files found in {root}.")
    return files


def load_npz_stacks(data_dir: str | Path) -> list[SliceStack]:
    """Load every Path A `.npz` part in a directory."""
    return [load_path_a_file(path) for path in _npz_files(data_dir)]


def load_npz_dataset(data_dir: str | Path, num_classes: int = 3) -> list[SyntheticPhantom]:
    """Load labelled `.npz` parts into `SyntheticPhantom` containers.

    Missing `gt_mask` / `gt_instance_mask` default to all-background, and a missing
    `nominal_volume` defaults to the scan itself.
    """
    parts: list[SyntheticPhantom] = []
    for path in _npz_files(data_dir):
        stack = load_path_a_file(path)
        with np.load(path, allow_pickle=False) as archive:
            gt_mask = (
                np.asarray(archive["gt_mask"], dtype=np.float32)
                if "gt_mask" in archive
                else np.zeros((stack.num_slices, num_classes, stack.height, stack.width), dtype=np.float32)
            )
            nominal_volume = (
                np.asarray(archive["nominal_volume"], dtype=np.float32)
                if "nominal_volume" in archive
                else stack.values[:, 0].copy()
            )
            gt_instance_mask = (
                np.asarray(archive["gt_instance_mask"], dtype=np.int32)
                if "gt_instance_mask" in archive
                else np.zeros(stack.shape, dtype=np.int32)
            )
        parts.append(
            SyntheticPhantom(
                stack=stack,
                nominal_volume=nominal_volume,
                nominal_mesh=trimesh.creation.box(extents=(1.0, 1.0, 1.0)),  # placeholder; unused here
                gt_mask=gt_mask,
                gt_instance_mask=gt_instance_mask,
                defects=[],
            )
        )
    return parts


__all__ = [
    "assert_disjoint_parts",
    "load_npz_dataset",
    "load_npz_stacks",
    "split_parts",
]
