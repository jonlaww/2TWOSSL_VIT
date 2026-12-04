from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from twotower.backend.compile import configure_compile_cache, maybe_compile
from twotower.backend.device import (
    VALID_BACKENDS,
    build_provenance,
    get_torch_device,
    is_available,
    select_device,
    sha256_file,
)
from twotower.backend.precision import autocast_context, fp32_l2_normalize, resolve_dtype
from twotower.retrieval.similarity import (
    cosine_to_squared_l2,
    max_prior_retrieval_score,
    squared_l2_from_unit_vectors,
)


def test_t2_cosine_euclidean_identity_fp32() -> None:
    """T-2 Pass Condition: ||f_hat - g_hat||^2 == 2 - 2<f_hat, g_hat> within 1e-6."""
    gen = torch.Generator().manual_seed(42)
    raw_f = torch.randn(4, 128, 768, generator=gen, dtype=torch.float32)
    raw_g = torch.randn(4, 128, 768, generator=gen, dtype=torch.float32)

    # Verify even when inputs arrive in bf16 (R-BE-6)
    f_hat = fp32_l2_normalize(raw_f.to(torch.bfloat16), dim=-1)
    g_hat = fp32_l2_normalize(raw_g.to(torch.bfloat16), dim=-1)
    assert f_hat.dtype == torch.float32
    assert g_hat.dtype == torch.float32

    sq_l2 = squared_l2_from_unit_vectors(f_hat, g_hat)
    algebraic_l2 = cosine_to_squared_l2((f_hat * g_hat).sum(dim=-1))
    max_err = (sq_l2 - algebraic_l2).abs().max().item()
    assert max_err <= 1e-6, f"T-2 failed: max error {max_err:.2e} > 1e-6"


def test_retrieval_safe_mask_no_nan() -> None:
    """Padded dummy slices with all-False masks never emit NaN or -inf."""
    f = torch.randn(2, 16, 64)
    g = torch.randn(2, 32, 64)
    mask = torch.zeros(2, 32, dtype=torch.bool)
    mask[0, :10] = True  # slice 0 has 10 valid prior tokens; slice 1 is a padded dummy slice

    scores = max_prior_retrieval_score(f, g, mask)
    assert scores.shape == (2, 16)
    assert not torch.isnan(scores).any()
    assert not torch.isinf(scores).any()
    assert (scores[1] == 0.0).all()


def test_retrieval_ignores_masked_tokens_and_broadcasts() -> None:
    """Masked prior tokens cannot win the max; a shared [1, R, D] prior broadcasts over slices."""
    f = torch.randn(3, 8, 32)
    g = torch.randn(1, 12, 32)
    g[0, 11] = f[0, 0]  # perfect match placed in a masked position
    mask = torch.ones(1, 12, dtype=torch.bool)
    mask[0, 11] = False
    scores = max_prior_retrieval_score(f, g, mask)
    assert scores.shape == (3, 8)
    assert scores[0, 0] < 0.999


def test_select_device_rules(monkeypatch) -> None:
    monkeypatch.delenv("TWOTOWER_BACKEND", raising=False)
    assert select_device(prefer="cpu") == "cpu"
    with pytest.raises(ValueError):
        select_device(prefer="quantum")
    with pytest.raises(ValueError):
        select_device(prefer="mlx", task="train")  # D-2: MLX is inference-only
    for b in ("tpu", "cuda", "mps"):
        if not is_available(b):
            with pytest.raises(RuntimeError):
                select_device(prefer=b)
    monkeypatch.setenv("TWOTOWER_BACKEND", "cpu")
    assert select_device() == "cpu"


def test_autocast_context_propagates_caller_errors() -> None:
    """An error raised inside the block must surface unchanged (not be swallowed or replaced)."""
    with pytest.raises(RuntimeError, match="caller error"), autocast_context("cpu", torch.bfloat16):
        raise RuntimeError("caller error")
    with autocast_context("cpu", torch.float32):
        pass
    with autocast_context("not-a-device", torch.bfloat16):  # unsupported type falls back cleanly
        pass


def test_provenance_hashes_files(tmp_path) -> None:
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("runtime: {backend: auto}\n")
    prov = build_provenance("cpu", torch.float32, config_path=cfg).to_dict()
    assert prov["config_sha256"] == sha256_file(cfg) and len(prov["config_sha256"]) == 64
    assert prov["weights_sha256"] == "none"
    assert prov["dtype"] == "float32"


def test_device_smoke_and_sdpa(tmp_path) -> None:
    """M0 Gate: device selection, provenance, compile cache, and SDPA on each PyTorch backend."""
    cache_dir = configure_compile_cache(tmp_path / "xla_cache")
    assert cache_dir.is_dir()

    backend = select_device(task="train")
    assert backend in VALID_BACKENDS
    prov = build_provenance(backend=backend, dtype=resolve_dtype(backend)).to_dict()
    assert prov["backend"] == backend
    assert prov["torch_version"] == torch.__version__

    for b in {"cpu", backend}:
        dev = get_torch_device(b)
        dt = resolve_dtype(b)
        q = fp32_l2_normalize(torch.randn(2, 4, 32, 16, device=dev, dtype=dt)) / 0.1
        k = fp32_l2_normalize(torch.randn(2, 4, 64, 16, device=dev, dtype=dt))
        v = torch.randn(2, 4, 64, 16, device=dev, dtype=dt).float()
        mask = torch.ones(2, 1, 1, 64, device=dev, dtype=torch.bool)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=1.0)
        assert out.shape == (2, 4, 32, 16)
        assert not torch.isnan(out).any()

    lin = torch.nn.Linear(4, 4)
    assert maybe_compile(lin, "cpu", enabled=True) is lin
