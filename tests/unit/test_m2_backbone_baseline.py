from __future__ import annotations

import numpy as np
import pytest
import torch

from twotower.config import TwoTowerConfig
from twotower.metrics.detection import patch_auroc, recall_at_fpr
from twotower.model.backbone import (
    LICENSE_DINOV2,
    LICENSE_DINOV3,
    FrozenDINOBackbone,
    backbone_license,
    check_commercial_license,
)
from twotower.model.twotower import PrefixCache, TwoTowerModel
from twotower.retrieval.memory_bank import MemoryBankBaseline, greedy_kcenter_coreset

DINOV2_NAME = "vit_small_patch14_dinov2.lvd142m"
DINOV3_NAME = "vit_small_plus_patch16_dinov3.lvd1689m"


@pytest.fixture(scope="module")
def dinov2_backbone() -> FrozenDINOBackbone:
    return FrozenDINOBackbone(DINOV2_NAME, pretrained=False)


@pytest.fixture(scope="module")
def dinov3_backbone() -> FrozenDINOBackbone:
    return FrozenDINOBackbone(DINOV3_NAME, pretrained=False)


@pytest.mark.parametrize(
    ("fixture_name", "expected_patch_size", "expected_n_special", "img_size"),
    [
        ("dinov2_backbone", 14, 1, 112),
        ("dinov3_backbone", 16, 5, 64),
    ],
)
def test_frozen_backbone_api_freeze_eval_and_exact_parity(
    request: pytest.FixtureRequest,
    fixture_name: str,
    expected_patch_size: int,
    expected_n_special: int,
    img_size: int,
) -> None:
    """R-BB-1..3 & D-5: Frozen params, locked eval mode, exact embed+block+norm parity, split/join."""
    bb: FrozenDINOBackbone = request.getfixturevalue(fixture_name)

    assert bb.patch_size == expected_patch_size
    assert bb.n_special == expected_n_special
    assert bb.n_blocks == 12
    assert bb.embed_dim == 384

    # All parameters must be frozen
    params = list(bb.parameters())
    assert len(params) > 0
    assert all(not p.requires_grad for p in params)

    # Permanently locked in eval() even after calling .train(True)
    assert not bb.training
    assert not bb.model.training
    bb.train(True)
    assert not bb.training
    assert not bb.model.training

    gen = torch.Generator().manual_seed(123)
    img = torch.randn(2, 3, img_size, img_size, generator=gen, dtype=torch.float32)

    with torch.no_grad():
        ref_features = bb.model.forward_features(img)

        x = bb.embed(img)
        for layer_idx in range(bb.n_blocks):
            x = bb.block(layer_idx, x)
        manual_features = bb.final_norm(x)

    max_diff = (manual_features - ref_features).abs().max().item()
    assert max_diff <= 1e-5, f"{bb.model_name} embed+block+final_norm mismatch: {max_diff:.2e}"

    # split / join round-trip preserves exact tokens and n_special count
    special, patch = bb.split(manual_features)
    expected_m = (img_size // expected_patch_size) ** 2
    assert special.shape == (2, expected_n_special, bb.embed_dim)
    assert patch.shape == (2, expected_m, bb.embed_dim)
    rejoined = bb.join(special, patch)
    assert torch.equal(rejoined, manual_features)

    # forward_plain matches split patch tokens under no_grad
    plain_patch = bb.forward_plain(img)
    assert not plain_patch.requires_grad
    assert (plain_patch - patch).abs().max().item() <= 1e-5


def test_r_bb_4_commercial_license_gate() -> None:
    """R-BB-4: DINOv2 Apache-2.0 passes --commercial; DINOv3 requires dinov3_reviewed=True."""
    assert backbone_license(DINOV2_NAME) == LICENSE_DINOV2
    assert backbone_license(DINOV3_NAME) == LICENSE_DINOV3

    # DINOv2 passes commercial mode without dinov3_reviewed
    check_commercial_license(DINOV2_NAME, dinov3_reviewed=False, commercial=True)

    # DINOv3 passes non-commercial mode without review
    check_commercial_license(DINOV3_NAME, dinov3_reviewed=False, commercial=False)

    # DINOv3 raises PermissionError in commercial mode when not reviewed
    with pytest.raises(PermissionError, match="DINOv3"):
        check_commercial_license(DINOV3_NAME, dinov3_reviewed=False, commercial=True)

    # DINOv3 passes commercial mode once dinov3_reviewed=True
    check_commercial_license(DINOV3_NAME, dinov3_reviewed=True, commercial=True)

    # TwoTowerModel.from_config enforces the same license gate before instantiating the backbone
    cfg_blocked = TwoTowerConfig()
    cfg_blocked.model.backbone = DINOV3_NAME
    cfg_blocked.model.heads = 6
    cfg_blocked.legal.dinov3_reviewed = False
    with pytest.raises(PermissionError, match="DINOv3"):
        TwoTowerModel.from_config(cfg_blocked, pretrained=False, commercial=True)

    cfg_allowed = TwoTowerConfig()
    cfg_allowed.model.backbone = DINOV3_NAME
    cfg_allowed.model.heads = 6
    cfg_allowed.legal.dinov3_reviewed = True
    model = TwoTowerModel.from_config(cfg_allowed, pretrained=False, commercial=True)
    assert model.backbone.license_id == LICENSE_DINOV3


def test_prefix_cache_roundtrip_and_size_cap(tmp_path) -> None:
    """R-TR-2: fp16 safetensors save/load round-trip, get_or_compute hit/miss, and size-cap enforcement."""
    cache_dir = tmp_path / "prefix_cache"
    cache = PrefixCache(cache_dir=cache_dir, max_cache_gb=0.01)

    gen = torch.Generator().manual_seed(99)
    prefix = torch.randn(21, 384, generator=gen, dtype=torch.float32)

    assert "part001_slice000" not in cache
    assert cache.get("part001_slice000") is None
    assert cache.put("part001_slice000", prefix) is True
    assert "part001_slice000" in cache
    assert cache.current_size_bytes() > 0

    loaded_fp16 = cache.get("part001_slice000")
    assert loaded_fp16 is not None
    assert loaded_fp16.dtype == torch.float16
    assert loaded_fp16.shape == prefix.shape
    assert torch.allclose(loaded_fp16.float(), prefix, atol=1e-2, rtol=1e-2)

    loaded_fp32 = cache.get("part001_slice000", dtype=torch.float32)
    assert loaded_fp32 is not None and loaded_fp32.dtype == torch.float32

    # get_or_compute computes on miss and serves cached tensor on hit
    calls = 0

    def _compute() -> torch.Tensor:
        nonlocal calls
        calls += 1
        return prefix

    out_miss = cache.get_or_compute("part001_slice001", _compute, dtype=torch.float32)
    out_hit = cache.get_or_compute("part001_slice001", _compute, dtype=torch.float32)
    assert calls == 1
    assert torch.allclose(out_miss, out_hit, atol=1e-2, rtol=1e-2)

    # Size-cap enforcement: tiny cap allows first entry (or rejects oversized entries)
    small_tensor = torch.randn(16, 64, dtype=torch.float32)  # 2048 bytes in fp16 + header (~2.2 KB)
    one_entry_gb = 3000.0 / float(1024**3)
    capped_cache = PrefixCache(cache_dir=tmp_path / "capped", max_cache_gb=one_entry_gb)
    assert capped_cache.put("entry_0", small_tensor) is True
    assert capped_cache.put("entry_1", small_tensor) is False
    assert "entry_1" not in capped_cache
    assert capped_cache.current_size_bytes() <= capped_cache.max_bytes

    # Zero-byte budget refuses writes cleanly and get_or_compute falls back on the fly
    zero_cache = PrefixCache(cache_dir=tmp_path / "zero_cap", max_cache_gb=0.0)
    assert zero_cache.put("entry_z", small_tensor) is False
    fallback = zero_cache.get_or_compute("entry_z", lambda: small_tensor)
    assert torch.equal(fallback, small_tensor)

    cache.clear()
    assert cache.current_size_bytes() == 0


def test_memory_bank_baseline_coreset_scoring_and_auroc(tmp_path) -> None:
    """R-HD-3: Coreset reduction, ~0 in-distribution score, high orthogonal anomaly score, AUROC > 0.95."""
    gen = torch.Generator().manual_seed(2026)
    dim = 32

    # Nominal features inhabit the first 8 orthogonal dimensions; anomalies inhabit dimensions 16..23
    nominal_centers = torch.eye(dim, dtype=torch.float32)[:8]
    nominal_train = []
    for c_idx in range(8):
        cluster = nominal_centers[c_idx].unsqueeze(0) + 0.04 * torch.randn(30, dim, generator=gen)
        nominal_train.append(cluster)
    train_feats = torch.cat(nominal_train, dim=0)  # [240, 32]

    # Direct coreset check
    coreset = greedy_kcenter_coreset(train_feats, target_size=32, seed=0)
    assert coreset.shape == (32, dim)
    assert coreset.dtype == torch.float32
    assert torch.allclose(coreset.norm(dim=-1), torch.ones(32), atol=1e-5)

    # Fit MemoryBankBaseline with coreset reduction (240 -> 48)
    baseline = MemoryBankBaseline(bank_size=48, chunk_size=16, seed=0).fit(train_feats)
    assert baseline.is_fitted
    assert len(baseline) == 48
    assert baseline.feature_dim == dim

    # Exact bank vectors score ~0
    assert baseline.bank is not None
    exact_scores = baseline.score(baseline.bank.unsqueeze(0))
    assert exact_scores.dtype == torch.float32
    assert float(exact_scores.max().item()) < 1e-5

    # In-distribution test patches vs orthogonal anomaly patches (passed in bf16 to test R-BE-6 fp32 scoring)
    in_dist = torch.cat(
        [
            nominal_centers[c_idx].unsqueeze(0) + 0.05 * torch.randn(10, dim, generator=gen)
            for c_idx in range(8)
        ],
        dim=0,
    )  # [80, 32]
    anom_centers = torch.eye(dim, dtype=torch.float32)[16:24]
    anomalies = torch.cat(
        [
            anom_centers[c_idx].unsqueeze(0) + 0.05 * torch.randn(10, dim, generator=gen)
            for c_idx in range(8)
        ],
        dim=0,
    )  # [80, 32]

    scores_nom = baseline.score(in_dist.unsqueeze(0).to(torch.bfloat16)).squeeze(0)
    scores_anom = baseline.score(anomalies.unsqueeze(0).to(torch.bfloat16)).squeeze(0)
    assert scores_nom.dtype == torch.float32
    assert scores_anom.dtype == torch.float32
    assert float(scores_nom.mean().item()) < 0.05
    assert float(scores_anom.mean().item()) > 0.85

    all_scores = torch.cat((scores_nom, scores_anom), dim=0).numpy()
    all_targets = np.concatenate((np.zeros(80, dtype=np.float32), np.ones(80, dtype=np.float32)))
    auroc = patch_auroc(all_scores, all_targets)
    rec = recall_at_fpr(all_scores, all_targets, max_fpr=0.01)
    assert auroc > 0.95, f"Expected patch AUROC > 0.95, got {auroc:.4f}"
    assert rec > 0.95, f"Expected recall@1%FPR > 0.95, got {rec:.4f}"

    # Safetensors save/load round-trip
    bank_path = tmp_path / "memory_bank.safetensors"
    baseline.save(bank_path)
    reloaded = MemoryBankBaseline.load(bank_path)
    combined_queries = torch.cat((in_dist, anomalies), dim=0).unsqueeze(0)
    expected_fp32 = baseline.score(combined_queries).squeeze(0)
    reloaded_scores = reloaded.score(combined_queries).squeeze(0)
    assert torch.allclose(reloaded_scores, expected_fp32, atol=1e-6)
