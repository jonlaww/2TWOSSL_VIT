from __future__ import annotations

import logging
import math

import numpy as np
import pytest
import torch

from twotower.data.schema import (
    VIEW_TYPE_FLAT,
    VIEW_TYPE_PROJECTION,
    VIEW_TYPE_SHELL,
    ViewSet,
)
from twotower.model.adapter import GatedCrossAttention
from twotower.model.backbone import FrozenDINOBackbone
from twotower.model.geometry import (
    LiveGeometryMLP,
    PriorGeometryMLP,
    build_live_geometry,
    build_prior_token_geometry,
)
from twotower.model.refiner import Stride1CNNRefiner
from twotower.model.tower1 import (
    PriorKVProvider,
    encode_tower1_macro,
    encode_tower1_matched,
    prune_macro_tokens,
)
from twotower.model.tower2 import extract_prefix, tower2_forward
from twotower.model.twotower import (
    TwoTowerModel,
    combined_loss,
    focal_bce_with_soft_targets,
    make_cosine_warmup_scheduler,
    refiner_bce_dice_loss,
)

DINOV3_FAST = "vit_small_plus_patch16_dinov3.lvd1689m"
INJECT_LAYERS = (4, 8)
IMG_SIZE = 64
PATCH_SIZE = 16
GRID_SIDE = IMG_SIZE // PATCH_SIZE  # 4
NUM_PATCHES = GRID_SIDE * GRID_SIDE  # 16


@pytest.fixture(scope="module")
def dinov3_bb() -> FrozenDINOBackbone:
    return FrozenDINOBackbone(DINOV3_FAST, pretrained=False)


def _make_synthetic_view_set(
    *,
    num_views: int = 5,
    h1: int = IMG_SIZE,
    fg_fraction: float = 0.4,
    seed: int = 0,
) -> ViewSet:
    rng = np.random.default_rng(seed)
    images = rng.normal(0.0, 1.0, size=(num_views, 3, h1, h1)).astype(np.float32)

    alpha = np.zeros((num_views, h1, h1), dtype=np.float32)
    side = max(1, min(h1, round(math.sqrt(fg_fraction) * h1)))
    start = (h1 - side) // 2
    alpha[:, start : start + side, start : start + side] = 1.0

    geom = np.zeros((num_views, 4), dtype=np.float32)
    for v_idx in range(num_views):
        if v_idx < 3:
            geom[v_idx] = (v_idx * 0.5 * math.pi, float(v_idx) * 2.0, float(VIEW_TYPE_FLAT), 0.5)
        else:
            theta = (v_idx - 3) * (math.pi / max(num_views - 3, 1))
            geom[v_idx] = (theta, float("nan"), float(VIEW_TYPE_PROJECTION), 0.5)
    return ViewSet(images=images, geom=geom, alpha=alpha)


def test_t3_adapter_identity_on_dinov3(dinov3_bb: FrozenDINOBackbone) -> None:
    """T-3 (R-T2-1): With alpha = 0, tower2_forward equals plain frozen DINOv3 backbone within 1e-5."""
    torch.manual_seed(0)
    model = TwoTowerModel(
        backbone=dinov3_bb,
        inject_layers=INJECT_LAYERS,
        heads=6,
        tau_init=0.1,
        num_classes=3,
    )
    model.eval()

    # Verify alpha initializes to exactly zero
    for adapter in model.adapters.values():
        assert isinstance(adapter, GatedCrossAttention)
        assert float(adapter.alpha.item()) == 0.0

    view_set = _make_synthetic_view_set(num_views=5, h1=IMG_SIZE, fg_fraction=0.5, seed=1)
    prior_macro = encode_tower1_macro(
        bb=dinov3_bb,
        view_set=view_set,
        inject_layers=INJECT_LAYERS,
        r_max=24,
        device="cpu",
        dtype=torch.float32,
    )

    gen = torch.Generator().manual_seed(11)
    live_img = torch.randn(2, 3, IMG_SIZE, IMG_SIZE, generator=gen, dtype=torch.float32)
    matched_img = torch.randn(2, 3, IMG_SIZE, IMG_SIZE, generator=gen, dtype=torch.float32)
    z_mm = torch.tensor([1.0, 2.5], dtype=torch.float32)
    valid_mask = torch.ones((2, IMG_SIZE, IMG_SIZE), dtype=torch.bool)

    matched = encode_tower1_matched(
        bb=dinov3_bb,
        matched_imgs=matched_img,
        z_mm=z_mm,
        valid_mask=valid_mask,
        inject_layers=INJECT_LAYERS,
        device="cpu",
        dtype=torch.float32,
    )
    prior_full = prior_macro.with_matched(matched)
    provider = model.build_prior_provider(prior_full, batch_size=2, training=False)

    g2 = model.g2_mlp(build_live_geometry(z_mm, grid_h=GRID_SIDE, grid_w=GRID_SIDE))

    with torch.no_grad():
        plain_out = dinov3_bb.forward_plain(live_img)
        t2_out = tower2_forward(dinov3_bb, model.adapters, live_img, g2, provider)
        slices_out = model.forward_slices(live_img, z_mm, prior_full)["tokens"]

        # Also check prefix-resume path produces identical output (R-TR-2)
        prefix = extract_prefix(dinov3_bb, live_img, first_inject_layer=min(INJECT_LAYERS))
        t2_prefix_out = tower2_forward(
            dinov3_bb,
            model.adapters,
            img=None,
            g2=g2,
            prior=provider,
            prefix_tokens=prefix,
            grid_size=(GRID_SIDE, GRID_SIDE),
        )

    assert (t2_out - plain_out).abs().max().item() <= 1e-5
    assert (slices_out - plain_out).abs().max().item() <= 1e-5
    assert (t2_prefix_out - plain_out).abs().max().item() <= 1e-5

    # Confirm non-zero alpha actively perturbs features (adapters are wired into the forward pass)
    for adapter in model.adapters.values():
        assert isinstance(adapter, GatedCrossAttention)
        adapter.alpha.data.fill_(0.5)
    with torch.no_grad():
        active_out = tower2_forward(dinov3_bb, model.adapters, live_img, g2, provider)
    assert (active_out - plain_out).abs().max().item() > 1e-4


def test_t4_static_shapes_across_different_foreground_counts(
    dinov3_bb: FrozenDINOBackbone,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """T-4: Two parts with very different foreground counts yield identical shapes (R_max, R_max+M) everywhere."""
    r_max = 24
    batch_size = 2
    heads = 6
    dh = dinov3_bb.embed_dim // heads

    model = TwoTowerModel(backbone=dinov3_bb, inject_layers=INJECT_LAYERS, heads=heads, num_classes=3)
    model.eval()

    # Part A: sparse foreground (only 5 foreground patches across 5 views < R_max)
    vs_sparse = _make_synthetic_view_set(num_views=5, h1=IMG_SIZE, fg_fraction=0.05, seed=2)
    # Part B: dense foreground (all 5 * 16 = 80 patches > R_max -> triggers truncation warning)
    vs_dense = _make_synthetic_view_set(num_views=5, h1=IMG_SIZE, fg_fraction=1.0, seed=3)

    prior_sparse = encode_tower1_macro(
        dinov3_bb, vs_sparse, INJECT_LAYERS, r_max=r_max, device="cpu", dtype=torch.float32
    )
    with caplog.at_level(logging.WARNING, logger="twotower.model.tower1"):
        prior_dense = encode_tower1_macro(
            dinov3_bb, vs_dense, INJECT_LAYERS, r_max=r_max, device="cpu", dtype=torch.float32
        )

    assert prior_sparse.n_foreground < r_max
    assert prior_dense.n_foreground > r_max
    assert any("exceeds R_max" in rec.message for rec in caplog.records)

    live_img = torch.randn(batch_size, 3, IMG_SIZE, IMG_SIZE, dtype=torch.float32)
    matched_img = torch.randn(batch_size, 3, IMG_SIZE, IMG_SIZE, dtype=torch.float32)
    z_mm = torch.tensor([0.0, 1.0], dtype=torch.float32)
    valid_mask = torch.ones((batch_size, IMG_SIZE, IMG_SIZE), dtype=torch.bool)
    matched = encode_tower1_matched(
        dinov3_bb, matched_img, z_mm, valid_mask, INJECT_LAYERS, device="cpu", dtype=torch.float32
    )

    # Check static shapes both without matched sections (R_max) and with matched sections (R_max + M)
    for use_matched, expected_r in ((False, r_max), (True, r_max + NUM_PATCHES)):
        shapes_per_part: list[dict[int, tuple[tuple[int, ...], ...]]] = []
        for base_prior in (prior_sparse, prior_dense):
            prior = base_prior.with_matched(matched) if use_matched else base_prior
            recorded: dict[int, tuple[tuple[int, ...], ...]] = {}
            hooks = []
            for layer_idx in INJECT_LAYERS:
                adapter = model.adapters[str(layer_idx)]

                def _hook(
                    _mod: torch.nn.Module,
                    inputs: tuple[torch.Tensor, ...],
                    _out: torch.Tensor,
                    lid: int = layer_idx,
                    rec_map: dict[int, tuple[tuple[int, ...], ...]] = recorded,
                ) -> None:
                    rec_map[lid] = tuple(tuple(t.shape) for t in inputs)

                hooks.append(adapter.register_forward_hook(_hook))

            try:
                with torch.no_grad():
                    model.forward_slices(live_img, z_mm, prior)
            finally:
                for h in hooks:
                    h.remove()

            for layer_idx in INJECT_LAYERS:
                x2_sh, g2_sh, k_sh, v_sh, mask_sh = recorded[layer_idx]
                assert x2_sh == (batch_size, NUM_PATCHES, dinov3_bb.embed_dim)
                assert g2_sh == (batch_size, NUM_PATCHES, dinov3_bb.embed_dim)
                assert k_sh == (batch_size, heads, expected_r, dh)
                assert v_sh == (batch_size, heads, expected_r, dh)
                assert mask_sh == (batch_size, expected_r)
            shapes_per_part.append(recorded)

        assert shapes_per_part[0] == shapes_per_part[1]


def test_t5_pruning_preserves_geometry_and_uses_single_shared_index_set() -> None:
    """T-5: Pruned tokens retain exact (theta, z, u, v) & view_type and share one index set across layers."""
    num_views = 4
    h1 = 64
    p = 16
    gh = gw = h1 // p  # 4
    r0 = gh * gw  # 16
    dim = 8
    r_max = 12

    # Distinct per-token features encoding (layer_id, flat_token_index) so any index mismatch is caught
    flat_ids = torch.arange(num_views * r0, dtype=torch.float32).view(num_views, r0, 1)
    layer4 = flat_ids.repeat(1, 1, dim) + 100.0
    layer8 = flat_ids.repeat(1, 1, dim) + 200.0
    retrieval = flat_ids.repeat(1, 1, dim) + 300.0

    # Non-uniform foreground coverage on 9 specific patches (< r_max so padding is also exercised)
    alpha = torch.zeros((num_views, h1, h1), dtype=torch.float32)
    fg_specs = [
        (0, 0, 1, 0.90),
        (0, 3, 2, 0.45),
        (1, 1, 1, 0.80),
        (1, 2, 3, 0.25),
        (2, 0, 0, 0.70),
        (2, 3, 3, 0.60),
        (3, 1, 2, 0.95),
        (3, 2, 0, 0.50),
        (3, 3, 1, 0.30),
    ]
    for v_idx, py, px, cov in fg_specs:
        alpha[v_idx, py * p : (py + 1) * p, px * p : (px + 1) * p] = cov

    view_geom = torch.tensor(
        [
            [0.0, 1.5, float(VIEW_TYPE_FLAT), 0.5],
            [0.5 * math.pi, 3.0, float(VIEW_TYPE_FLAT), 0.5],
            [0.25 * math.pi, float("nan"), float(VIEW_TYPE_PROJECTION), 0.5],
            [1.25 * math.pi, float("nan"), float(VIEW_TYPE_SHELL), 0.5],
        ],
        dtype=torch.float32,
    )

    prior = prune_macro_tokens(
        layer_tokens={4: layer4, 8: layer8},
        retrieval_tokens=retrieval,
        alpha=alpha,
        view_geom=view_geom,
        patch_size=p,
        r_max=r_max,
    )

    assert prior.n_foreground == len(fg_specs)
    assert int(prior.macro_mask.sum().item()) == len(fg_specs)
    assert prior.macro_mask[0, : len(fg_specs)].all()
    assert not prior.macro_mask[0, len(fg_specs) :].any()

    all_coords, all_view_types = build_prior_token_geometry(view_geom, grid_h=gh, grid_w=gw)
    kept_idx = prior.keep_indices[: len(fg_specs)]

    # Verify exact coordinate & view_type preservation (including z=NaN for projection/shell views)
    expected_coords = all_coords[kept_idx]
    expected_vt = all_view_types[kept_idx]
    assert torch.allclose(prior.macro_geom[0, : len(fg_specs)], expected_coords, equal_nan=True)
    assert torch.equal(prior.macro_view_types[0, : len(fg_specs)], expected_vt)
    assert torch.isnan(prior.macro_geom[0, : len(fg_specs), 1]).any()

    # Verify the exact same shared index set indexed layer 4, layer 8, and retrieval tokens
    assert torch.equal(prior.macro_tokens[4][0, : len(fg_specs)], layer4.reshape(-1, dim)[kept_idx])
    assert torch.equal(prior.macro_tokens[8][0, : len(fg_specs)], layer8.reshape(-1, dim)[kept_idx])
    assert torch.equal(prior.macro_retrieval_tokens[0, : len(fg_specs)], retrieval.reshape(-1, dim)[kept_idx])

    # Verify padded slots are zeroed
    assert (prior.macro_tokens[4][0, len(fg_specs) :] == 0.0).all()
    assert (prior.macro_tokens[8][0, len(fg_specs) :] == 0.0).all()


def test_geometry_mlp_nan_handling_and_gradients() -> None:
    """R-T1-1: z = NaN produces finite embeddings, finite gradients, and differs from z = 0.0."""
    torch.manual_seed(42)
    g1 = PriorGeometryMLP(dim=64, n_bands=4)
    g2 = LiveGeometryMLP(dim=64, n_bands=4)

    coords_nan = torch.tensor(
        [
            [0.5, float("nan"), -0.25, 0.75],
            [1.0, 2.0, 0.5, -0.5],
        ],
        dtype=torch.float32,
    )
    coords_zero = torch.tensor(
        [
            [0.5, 0.0, -0.25, 0.75],
            [1.0, 2.0, 0.5, -0.5],
        ],
        dtype=torch.float32,
    )
    view_types = torch.tensor([VIEW_TYPE_PROJECTION, VIEW_TYPE_FLAT], dtype=torch.long)

    out_nan = g1(coords_nan, view_types)
    out_zero = g1(coords_zero, view_types)
    assert out_nan.shape == (2, 64)
    assert torch.isfinite(out_nan).all()
    # Missing-flag embedding must distinguish z=NaN from z=0.0
    assert not torch.allclose(out_nan[0], out_zero[0], atol=1e-5)

    out_nan.sum().backward()
    assert g1.missing_embed.grad is not None and torch.isfinite(g1.missing_embed.grad).all()
    assert g1.missing_embed.grad[1].abs().sum().item() > 0.0

    # LiveGeometryMLP also handles NaN safely
    live_coords = torch.tensor([[float("nan"), 0.0, 0.5], [1.5, -0.5, 0.5]], dtype=torch.float32)
    out_g2 = g2(live_coords)
    assert out_g2.shape == (2, 64)
    assert torch.isfinite(out_g2).all()
    out_g2.sum().backward()
    assert g2.missing_embed.grad is not None and torch.isfinite(g2.missing_embed.grad).all()


def test_adapter_safe_mask_guard_no_nan_and_unchanged_dummy_slice() -> None:
    """R-AD-2: Padded dummy slice with all-False kv_mask returns unchanged with no NaN and finite grads."""
    torch.manual_seed(7)
    adapter = GatedCrossAttention(dim=64, heads=4, tau_init=0.1)

    x2 = torch.randn(2, 8, 64, dtype=torch.float32, requires_grad=True)
    g2 = torch.randn(2, 8, 64, dtype=torch.float32)
    x1 = torch.randn(2, 12, 64, dtype=torch.float32)
    g1 = torch.randn(2, 12, 64, dtype=torch.float32)
    k, v = adapter.project_kv(x1, g1)

    kv_mask = torch.zeros((2, 12), dtype=torch.bool)
    kv_mask[0, :6] = True  # Slice 0 real; slice 1 padded dummy (all-False)

    # 1. At init (alpha = 0): dummy slice is exact identity and finite
    out_init = adapter(x2, g2, k, v, kv_mask)
    assert torch.isfinite(out_init).all()
    assert torch.allclose(out_init[1], x2[1], atol=1e-6)

    # 2. With active gate (alpha != 0) and zero output bias: dummy slice is unchanged and ignores K/V
    adapter.alpha.data.fill_(0.6)
    with torch.no_grad():
        adapter.wo.bias.zero_()
    out_active = adapter(x2, g2, k, v, kv_mask)
    assert torch.isfinite(out_active).all()
    assert torch.allclose(out_active[1], x2[1], atol=1e-6)
    assert not torch.allclose(out_active[0], x2[0], atol=1e-4)

    # Backward pass with an all-False row must yield finite gradients everywhere
    out_active.sum().backward()
    assert x2.grad is not None and torch.isfinite(x2.grad).all()
    for param in adapter.parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all()


def test_caching_rule_training_grads_vs_inference_macro_cache(dinov3_bb: FrozenDINOBackbone) -> None:
    """R-T1-5: Training mode backprops through wk/wv/g1_mlp; inference mode caches macro K/V across slices."""
    torch.manual_seed(13)
    model = TwoTowerModel(backbone=dinov3_bb, inject_layers=INJECT_LAYERS, heads=6, num_classes=3)
    for adapter in model.adapters.values():
        assert isinstance(adapter, GatedCrossAttention)
        adapter.alpha.data.fill_(0.5)

    view_set = _make_synthetic_view_set(num_views=4, h1=IMG_SIZE, fg_fraction=0.5, seed=5)
    prior_macro = encode_tower1_macro(
        dinov3_bb, view_set, INJECT_LAYERS, r_max=20, device="cpu", dtype=torch.float32
    )

    live_img = torch.randn(2, 3, IMG_SIZE, IMG_SIZE, dtype=torch.float32)
    matched_img_1 = torch.randn(2, 3, IMG_SIZE, IMG_SIZE, dtype=torch.float32)
    matched_img_2 = torch.randn(2, 3, IMG_SIZE, IMG_SIZE, dtype=torch.float32)
    z_mm = torch.tensor([0.5, 1.0], dtype=torch.float32)
    valid_mask = torch.ones((2, IMG_SIZE, IMG_SIZE), dtype=torch.bool)
    matched_1 = encode_tower1_matched(
        dinov3_bb, matched_img_1, z_mm, valid_mask, INJECT_LAYERS, device="cpu", dtype=torch.float32
    )
    matched_2 = encode_tower1_matched(
        dinov3_bb, matched_img_2, z_mm + 1.0, valid_mask, INJECT_LAYERS, device="cpu", dtype=torch.float32
    )

    # --- Training mode: gradients flow through wk, wv, and g1_mlp ---
    model.train(True)
    model.zero_grad()
    train_provider = PriorKVProvider(
        prior=prior_macro.with_matched(matched_1),
        adapters=model.adapters,
        g1_mlp=model.g1_mlp,
        batch_size=2,
        training=True,
    )
    with pytest.raises(RuntimeError, match="inference mode"):
        train_provider.precompute_macro_kv()

    out_train = model.forward_slices(live_img, z_mm, train_provider)
    loss = out_train["logits"].pow(2).mean()
    loss.backward()

    for layer_idx in INJECT_LAYERS:
        adapter = model.adapters[str(layer_idx)]
        assert isinstance(adapter, GatedCrossAttention)
        assert adapter.wk.weight.grad is not None and adapter.wk.weight.grad.abs().sum().item() > 0.0
        assert adapter.wv.weight.grad is not None and adapter.wv.weight.grad.abs().sum().item() > 0.0

    g1_grad_norm = sum(p.grad.abs().sum().item() for p in model.g1_mlp.parameters() if p.grad is not None)
    assert g1_grad_norm > 0.0
    assert all(p.grad is None for p in model.backbone.parameters())

    # --- Inference mode: macro K/V projected once and cached across slice batches ---
    model.eval()
    call_counts: dict[int, int] = {layer_idx: 0 for layer_idx in INJECT_LAYERS}
    orig_project_kv = {}
    for layer_idx in INJECT_LAYERS:
        adapter = model.adapters[str(layer_idx)]
        orig_fn = adapter.project_kv
        orig_project_kv[layer_idx] = orig_fn

        def _make_spy(lid: int, fn):
            def _spy(x1: torch.Tensor, g1: torch.Tensor):
                call_counts[lid] += 1
                return fn(x1, g1)

            return _spy

        adapter.project_kv = _make_spy(layer_idx, orig_fn)  # type: ignore[method-assign]

    try:
        base_infer = model.build_prior_provider(prior_macro, batch_size=2, training=False)
        base_infer.precompute_macro_kv(INJECT_LAYERS)
        # Macro projected once per injection layer
        assert all(call_counts[lid] == 1 for lid in INJECT_LAYERS)

        # Slice batch 1: macro reused from cache, only matched projected (+1 per layer)
        batch1_provider = base_infer.with_matched_batch(matched_1, batch_size=2)
        with torch.no_grad():
            model.forward_slices(live_img, z_mm, batch1_provider)
        assert all(call_counts[lid] == 2 for lid in INJECT_LAYERS)

        # Slice batch 2: macro reused from cache, only matched projected (+1 per layer)
        batch2_provider = base_infer.with_matched_batch(matched_2, batch_size=2)
        with torch.no_grad():
            model.forward_slices(live_img, z_mm + 1.0, batch2_provider)
        assert all(call_counts[lid] == 3 for lid in INJECT_LAYERS)

        # Macro-only (Self-Topology) batch: zero additional projections!
        macro_only_provider = base_infer.with_matched_batch(None, batch_size=2)
        with torch.no_grad():
            model.forward_slices(live_img, z_mm, macro_only_provider)
        assert all(call_counts[lid] == 3 for lid in INJECT_LAYERS)
    finally:
        for layer_idx, orig_fn in orig_project_kv.items():
            model.adapters[str(layer_idx)].project_kv = orig_fn  # type: ignore[method-assign]


def test_optimizer_parameter_groups_and_cosine_warmup(dinov3_bb: FrozenDINOBackbone) -> None:
    """R-TR-4: alpha/log_tau have weight_decay=0.0; adapters use lr_adapter; refiner uses lr_refiner."""
    model = TwoTowerModel(backbone=dinov3_bb, inject_layers=INJECT_LAYERS, heads=6, num_classes=3)
    lr_adapter = 1.0e-4
    lr_refiner = 3.0e-4
    wd = 0.05

    optimizer = model.make_optimizer(lr_adapter=lr_adapter, lr_refiner=lr_refiner, weight_decay=wd)

    param_cfg: dict[int, tuple[float, float]] = {}
    for group in optimizer.param_groups:
        for param in group["params"]:
            param_cfg[id(param)] = (float(group["lr"]), float(group["weight_decay"]))

    # Frozen backbone parameters must never be in the optimizer
    for bb_param in model.backbone.parameters():
        assert id(bb_param) not in param_cfg

    # Adapters: alpha and log_tau have weight_decay == 0.0; linear projection weights have weight_decay == 0.05
    for adapter in model.adapters.values():
        assert isinstance(adapter, GatedCrossAttention)
        assert param_cfg[id(adapter.alpha)] == (lr_adapter, 0.0)
        assert param_cfg[id(adapter.log_tau)] == (lr_adapter, 0.0)
        assert param_cfg[id(adapter.wq.weight)] == (lr_adapter, wd)
        assert param_cfg[id(adapter.wk.weight)] == (lr_adapter, wd)
        assert param_cfg[id(adapter.wv.weight)] == (lr_adapter, wd)
        assert param_cfg[id(adapter.wo.weight)] == (lr_adapter, wd)
        assert param_cfg[id(adapter.wo.bias)] == (lr_adapter, 0.0)

    # Classification head uses lr_adapter
    assert param_cfg[id(model.cls_head.proj.weight)] == (lr_adapter, wd)

    # Refiner uses lr_refiner (decay on Conv2d weights, 0.0 on biases / GroupNorm)
    assert param_cfg[id(model.refiner.head.weight)] == (lr_refiner, wd)
    assert param_cfg[id(model.refiner.head.bias)] == (lr_refiner, 0.0)

    # Cosine warmup scheduler ramps linearly then decays
    scheduler = make_cosine_warmup_scheduler(optimizer, total_steps=20, warmup_steps=5)
    lrs: list[float] = []
    for _ in range(20):
        lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    assert lrs[0] < lrs[4]
    assert math.isclose(lrs[4], lr_adapter, rel_tol=1e-5)
    assert lrs[-1] < lrs[4]


def test_soft_target_focal_bce_and_refiner_bce_dice_losses_decrease() -> None:
    """R-TR-3: Soft-target focal BCE and refiner BCE+Dice losses are finite and decrease in a gradient step."""
    torch.manual_seed(0)

    # 1. Soft-target focal BCE on continuous coverage targets in [0, 1]
    logits = torch.randn(2, 16, 3, dtype=torch.float32, requires_grad=True)
    soft_targets = torch.tensor([0.0, 0.15, 0.5, 0.85, 1.0], dtype=torch.float32)
    soft_targets = soft_targets[torch.randint(0, 5, (2, 16, 3))]
    cls_mask = torch.ones((2, 16), dtype=torch.bool)
    cls_mask[1, 12:] = False

    opt_cls = torch.optim.AdamW([logits], lr=0.1)
    loss_cls_before = focal_bce_with_soft_targets(logits, soft_targets, mask=cls_mask)
    assert torch.isfinite(loss_cls_before)
    assert loss_cls_before.dtype == torch.float32
    opt_cls.zero_grad()
    loss_cls_before.backward()
    opt_cls.step()
    loss_cls_after = focal_bce_with_soft_targets(logits, soft_targets, mask=cls_mask)
    assert float(loss_cls_after.item()) < float(loss_cls_before.item())

    # 2. Refiner BCE + Dice loss on Stride1CNNRefiner
    refiner = Stride1CNNRefiner(in_channels=4, channels=16, num_groups=8)
    assert refiner.receptive_field == 21
    crop = torch.randn(2, 4, 32, 32, dtype=torch.float32)
    ref_targets = torch.zeros((2, 1, 32, 32), dtype=torch.float32)
    ref_targets[:, :, 10:22, 10:22] = 1.0

    opt_ref = torch.optim.AdamW(refiner.parameters(), lr=1e-2)
    loss_ref_before = refiner_bce_dice_loss(refiner(crop), ref_targets)
    assert torch.isfinite(loss_ref_before)
    assert loss_ref_before.dtype == torch.float32
    opt_ref.zero_grad()
    loss_ref_before.backward()
    opt_ref.step()
    loss_ref_after = refiner_bce_dice_loss(refiner(crop), ref_targets)
    assert float(loss_ref_after.item()) < float(loss_ref_before.item())

    # 3. Combined loss weights check
    comb = combined_loss(
        cls_logits=logits.detach(),
        cls_soft_targets=soft_targets,
        ref_logits=refiner(crop).detach(),
        ref_targets=ref_targets,
        lambda_cls=0.7,
        lambda_ref=1.3,
        cls_mask=cls_mask,
    )
    expected_total = 0.7 * comb["cls"] + 1.3 * comb["ref"]
    assert torch.allclose(comb["total"], expected_total, atol=1e-6)
