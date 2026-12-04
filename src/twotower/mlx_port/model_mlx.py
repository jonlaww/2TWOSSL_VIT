from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from twotower.mlx_port.export import load_exported_metadata, parse_arch_config

try:
    import mlx.core as mx
    import mlx.nn as mx_nn

    MLX_AVAILABLE: bool = True
except ImportError:
    mx = None  # type: ignore[assignment]
    mx_nn = None  # type: ignore[assignment]
    MLX_AVAILABLE = False

_MLX_IMPORT_ERROR_MSG = "Install optional extra .[mlx] on Apple Silicon to run MLX inference."
_BaseMLXModule: type[Any] = mx_nn.Module if MLX_AVAILABLE else object


def _require_mlx() -> None:
    if not MLX_AVAILABLE:
        raise ImportError(_MLX_IMPORT_ERROR_MSG)


def compile_mlx_callable(
    fn: Callable[..., Any],
    *,
    shapeless: bool = False,
) -> Callable[..., Any]:
    """Compile an MLX inference callable with `mx.compile` when available (§7.2)."""
    _require_mlx()
    compile_fn = getattr(mx, "compile", None)
    if compile_fn is None:
        return fn
    return compile_fn(fn, shapeless=shapeless)


def _join_key(prefix: str, key: str) -> str:
    return f"{prefix}.{key}" if prefix else key


def _fp32_l2_normalize(x: Any, axis: int = -1, eps: float = 1e-12) -> Any:
    """R-BE-6: Always execute L2 normalization in fp32."""
    x_f32 = x.astype(mx.float32)
    norm = mx.sqrt(mx.sum(x_f32 * x_f32, axis=axis, keepdims=True))
    return x_f32 / mx.maximum(norm, mx.array(eps, dtype=mx.float32))


def _fourier_encode_fp32(coords_f32: Any, freqs: Any) -> Any:
    """Compute [sin(2^k * pi * x), cos(2^k * pi * x)] in fp32 matching `FourierFeatures`."""
    angles = mx.expand_dims(coords_f32, axis=-1) * freqs
    return mx.concatenate([mx.sin(angles), mx.cos(angles)], axis=-1)


def _group_norm_nhwc(
    x: Any,
    weight: Any,
    bias: Any,
    num_groups: int,
    eps: float = 1e-5,
) -> Any:
    """PyTorch-exact GroupNorm on NHWC `[B, H, W, C]` with fp32 variance accumulation."""
    x_f32 = x.astype(mx.float32)
    b, h, w, c = x_f32.shape
    group_size = c // num_groups
    x_g = x_f32.reshape(b, h, w, num_groups, group_size)
    mean = mx.mean(x_g, axis=(1, 2, 4), keepdims=True)
    var = mx.mean((x_g - mean) * (x_g - mean), axis=(1, 2, 4), keepdims=True)
    x_norm = ((x_g - mean) * mx.rsqrt(var + eps)).reshape(b, h, w, c)
    out = x_norm * weight.astype(mx.float32) + bias.astype(mx.float32)
    return out.astype(x.dtype)


def mlx_max_prior_retrieval_score(
    live_features: Any,
    prior_features: Any,
    prior_valid_mask: Any | None = None,
) -> Any:
    """R-HD-2 / R-BE-6 MLX mirror: fixed fp32 retrieval score `s_i = max_j <f_hat_i, g_hat_j>`."""
    _require_mlx()
    f_hat = _fp32_l2_normalize(live_features, axis=-1)
    g_hat = _fp32_l2_normalize(prior_features, axis=-1)
    sim = mx.matmul(f_hat, g_hat.swapaxes(-2, -1))
    if prior_valid_mask is not None:
        mask_bool = prior_valid_mask.astype(mx.bool_)
        row_has_valid = mx.any(mask_bool, axis=-1, keepdims=True)
        safe_mask = mx.where(row_has_valid, mask_bool, mx.ones_like(mask_bool))
        neg_inf = mx.array(-float("inf"), dtype=mx.float32)
        sim = mx.where(safe_mask[:, None, :], sim, neg_inf)
        max_scores = mx.max(sim, axis=-1)
        return mx.where(row_has_valid, max_scores, mx.zeros_like(max_scores))
    return mx.max(sim, axis=-1)


class MLXGatedCrossAttention(_BaseMLXModule):
    """MLX inference mirror of `GatedCrossAttention` (§4 Stage 1, §7.5.4, D-2).

    Implements:
      - Pre-norm projections (`ln_q`, `ln_kv`) with geometry added pre-projection (R-T1-1).
      - Per-head fp32 L2 normalization of Q and K (R-BE-6).
      - Learned temperature `tau = clip(exp(log_tau), tau_min, tau_max)`.
      - Exact fp32 softmax attention with safe-mask guard for all-False dummy rows (R-AD-2).
      - Residual gate `tanh(alpha)` (`alpha = 0` -> exact identity).
    """

    def __init__(
        self,
        dim: int,
        heads: int,
        tau_init: float = 0.1,
        tau_min: float = 0.01,
        tau_max: float = 1.0,
    ) -> None:
        _require_mlx()
        super().__init__()
        if dim <= 0 or heads <= 0 or dim % heads != 0:
            raise ValueError(f"dim ({dim}) must be a positive multiple of heads ({heads}).")
        if tau_init <= 0.0 or tau_min <= 0.0 or tau_max < tau_min:
            raise ValueError(
                f"Invalid temperature bounds: tau_init={tau_init}, tau_min={tau_min}, tau_max={tau_max}."
            )
        self.dim = dim
        self.h = heads
        self.dh = dim // heads
        self.tau_min = float(tau_min)
        self.tau_max = float(tau_max)

        self.ln_q = mx_nn.LayerNorm(dim)
        self.ln_kv = mx_nn.LayerNorm(dim)
        self.wq = mx_nn.Linear(dim, dim, bias=False)
        self.wk = mx_nn.Linear(dim, dim, bias=False)
        self.wv = mx_nn.Linear(dim, dim, bias=False)
        self.wo = mx_nn.Linear(dim, dim, bias=True)
        self.log_tau = mx.array(math.log(tau_init), dtype=mx.float32)
        self.alpha = mx.array(0.0, dtype=mx.float32)
        self._compiled_forward: Callable[..., Any] | None = None

    def _heads(self, t: Any) -> Any:
        """Reshape `[B, T, D]` -> `[B, h, T, dh]`."""
        b, n, _ = t.shape
        return t.reshape(b, n, self.h, self.dh).transpose(0, 2, 1, 3)

    def project_kv(self, x1: Any, g1: Any) -> tuple[Any, Any]:
        """Project prior tokens `x1` and geometry `g1` (`[B, R, D]`) into multi-head `(K, V)`."""
        kv_in = self.ln_kv(x1)
        k_proj = self._heads(self.wk(kv_in + g1))
        k = _fp32_l2_normalize(k_proj, axis=-1)
        v = self._heads(self.wv(kv_in))
        return k, v

    def _forward_impl(self, x2: Any, g2: Any, k: Any, v: Any, kv_mask: Any) -> Any:
        kv_mask_bool = kv_mask.astype(mx.bool_)
        row_has_valid = mx.any(kv_mask_bool, axis=-1, keepdims=True)  # [B, 1]
        safe_mask = mx.where(row_has_valid, kv_mask_bool, mx.ones_like(kv_mask_bool))

        q_proj = self._heads(self.wq(self.ln_q(x2) + g2))
        q = _fp32_l2_normalize(q_proj, axis=-1)
        tau = mx.clip(mx.exp(self.log_tau.astype(mx.float32)), self.tau_min, self.tau_max)
        q = q / tau

        k_f32 = k.astype(mx.float32)
        v_f32 = v.astype(mx.float32)
        scores = mx.matmul(q, k_f32.transpose(0, 1, 3, 2))
        neg_inf = mx.array(-float("inf"), dtype=mx.float32)
        scores = mx.where(safe_mask[:, None, None, :], scores, neg_inf)
        attn = mx.softmax(scores, axis=-1)
        out = mx.matmul(attn, v_f32)
        out = out * row_has_valid[:, :, None, None].astype(mx.float32)

        b, m, d = x2.shape
        out = out.transpose(0, 2, 1, 3).reshape(b, m, d).astype(x2.dtype)
        delta = self.wo(out)
        return x2 + mx.tanh(self.alpha).astype(delta.dtype) * delta

    def enable_compile(self, *, shapeless: bool = False) -> MLXGatedCrossAttention:
        """Enable `mx.compile` for the forward pass (§7.2)."""
        self._compiled_forward = compile_mlx_callable(self._forward_impl, shapeless=shapeless)
        return self

    def __call__(self, x2: Any, g2: Any, k: Any, v: Any, kv_mask: Any) -> Any:
        fn = self._compiled_forward if self._compiled_forward is not None else self._forward_impl
        return fn(x2, g2, k, v, kv_mask)

    def load_from_weights(self, weights: Mapping[str, Any], prefix: str = "") -> MLXGatedCrossAttention:
        """Populate parameters from a safetensors weight dictionary."""
        self.ln_q.weight = weights[_join_key(prefix, "ln_q.weight")]
        self.ln_q.bias = weights[_join_key(prefix, "ln_q.bias")]
        self.ln_kv.weight = weights[_join_key(prefix, "ln_kv.weight")]
        self.ln_kv.bias = weights[_join_key(prefix, "ln_kv.bias")]
        self.wq.weight = weights[_join_key(prefix, "wq.weight")]
        self.wk.weight = weights[_join_key(prefix, "wk.weight")]
        self.wv.weight = weights[_join_key(prefix, "wv.weight")]
        self.wo.weight = weights[_join_key(prefix, "wo.weight")]
        self.wo.bias = weights[_join_key(prefix, "wo.bias")]
        self.log_tau = weights[_join_key(prefix, "log_tau")].astype(mx.float32)
        self.alpha = weights[_join_key(prefix, "alpha")].astype(mx.float32)
        return self


class MLXPriorGeometryMLP(_BaseMLXModule):
    """MLX inference mirror of `PriorGeometryMLP` (R-T1-1, D-2)."""

    def __init__(
        self,
        dim: int,
        n_bands: int = 8,
        hidden_dim: int | None = None,
        view_type_dim: int = 16,
        missing_dim: int = 16,
        num_view_types: int = 3,
    ) -> None:
        _require_mlx()
        super().__init__()
        if dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim}.")
        self.dim = dim
        self.in_coords = 4
        self.n_bands = n_bands
        self.fourier_out_dim = self.in_coords * 2 * n_bands
        self.freqs = mx.power(mx.array(2.0, dtype=mx.float32), mx.arange(n_bands, dtype=mx.float32)) * math.pi
        self.missing_embed = mx.zeros((self.in_coords, missing_dim), dtype=mx.float32)
        self.view_type_embed = mx_nn.Embedding(num_view_types, view_type_dim)

        mlp_in = self.fourier_out_dim + missing_dim + view_type_dim
        mlp_hidden = hidden_dim if hidden_dim is not None else dim
        self.mlp_fc1 = mx_nn.Linear(mlp_in, mlp_hidden)
        self.mlp_fc2 = mx_nn.Linear(mlp_hidden, dim)
        self._compiled_forward: Callable[..., Any] | None = None

    def _forward_impl(self, coords: Any, view_type: Any) -> Any:
        if coords.shape[-1] != self.in_coords:
            raise ValueError(f"MLXPriorGeometryMLP expects coords[..., 4], got shape {tuple(coords.shape)}.")
        target_dtype = self.mlp_fc1.weight.dtype

        coords_f32 = coords.astype(mx.float32)
        is_missing = mx.isnan(coords_f32)
        safe_coords = mx.where(is_missing, mx.zeros_like(coords_f32), coords_f32)

        encoded = _fourier_encode_fp32(safe_coords, self.freqs)  # [..., 4, 2 * n_bands]
        valid_mask = mx.expand_dims(mx.logical_not(is_missing).astype(mx.float32), axis=-1)
        ff = (encoded * valid_mask).reshape(*coords.shape[:-1], self.fourier_out_dim)

        missing_flags = is_missing.astype(target_dtype)
        missing_feat = mx.matmul(missing_flags, self.missing_embed.astype(target_dtype))
        vt_feat = self.view_type_embed(view_type.astype(mx.int32)).astype(target_dtype)

        features = mx.concatenate([ff.astype(target_dtype), missing_feat, vt_feat], axis=-1)
        return self.mlp_fc2(mx_nn.gelu(self.mlp_fc1(features)))

    def enable_compile(self, *, shapeless: bool = False) -> MLXPriorGeometryMLP:
        self._compiled_forward = compile_mlx_callable(self._forward_impl, shapeless=shapeless)
        return self

    def __call__(self, coords: Any, view_type: Any) -> Any:
        fn = self._compiled_forward if self._compiled_forward is not None else self._forward_impl
        return fn(coords, view_type)

    def load_from_weights(self, weights: Mapping[str, Any], prefix: str = "") -> MLXPriorGeometryMLP:
        self.missing_embed = weights[_join_key(prefix, "missing_embed")]
        self.view_type_embed.weight = weights[_join_key(prefix, "view_type_embed.weight")]
        self.mlp_fc1.weight = weights[_join_key(prefix, "mlp.0.weight")]
        self.mlp_fc1.bias = weights[_join_key(prefix, "mlp.0.bias")]
        self.mlp_fc2.weight = weights[_join_key(prefix, "mlp.2.weight")]
        self.mlp_fc2.bias = weights[_join_key(prefix, "mlp.2.bias")]
        return self


class MLXLiveGeometryMLP(_BaseMLXModule):
    """MLX inference mirror of `LiveGeometryMLP` (R-T1-1, D-2)."""

    def __init__(
        self,
        dim: int,
        n_bands: int = 8,
        hidden_dim: int | None = None,
        missing_dim: int = 16,
    ) -> None:
        _require_mlx()
        super().__init__()
        if dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim}.")
        self.dim = dim
        self.in_coords = 3
        self.n_bands = n_bands
        self.fourier_out_dim = self.in_coords * 2 * n_bands
        self.freqs = mx.power(mx.array(2.0, dtype=mx.float32), mx.arange(n_bands, dtype=mx.float32)) * math.pi
        self.missing_embed = mx.zeros((self.in_coords, missing_dim), dtype=mx.float32)

        mlp_in = self.fourier_out_dim + missing_dim
        mlp_hidden = hidden_dim if hidden_dim is not None else dim
        self.mlp_fc1 = mx_nn.Linear(mlp_in, mlp_hidden)
        self.mlp_fc2 = mx_nn.Linear(mlp_hidden, dim)
        self._compiled_forward: Callable[..., Any] | None = None

    def _forward_impl(self, coords: Any) -> Any:
        if coords.shape[-1] != self.in_coords:
            raise ValueError(f"MLXLiveGeometryMLP expects coords[..., 3], got shape {tuple(coords.shape)}.")
        target_dtype = self.mlp_fc1.weight.dtype

        coords_f32 = coords.astype(mx.float32)
        is_missing = mx.isnan(coords_f32)
        safe_coords = mx.where(is_missing, mx.zeros_like(coords_f32), coords_f32)

        encoded = _fourier_encode_fp32(safe_coords, self.freqs)  # [..., 3, 2 * n_bands]
        valid_mask = mx.expand_dims(mx.logical_not(is_missing).astype(mx.float32), axis=-1)
        ff = (encoded * valid_mask).reshape(*coords.shape[:-1], self.fourier_out_dim)

        missing_flags = is_missing.astype(target_dtype)
        missing_feat = mx.matmul(missing_flags, self.missing_embed.astype(target_dtype))

        features = mx.concatenate([ff.astype(target_dtype), missing_feat], axis=-1)
        return self.mlp_fc2(mx_nn.gelu(self.mlp_fc1(features)))

    def enable_compile(self, *, shapeless: bool = False) -> MLXLiveGeometryMLP:
        self._compiled_forward = compile_mlx_callable(self._forward_impl, shapeless=shapeless)
        return self

    def __call__(self, coords: Any) -> Any:
        fn = self._compiled_forward if self._compiled_forward is not None else self._forward_impl
        return fn(coords)

    def load_from_weights(self, weights: Mapping[str, Any], prefix: str = "") -> MLXLiveGeometryMLP:
        self.missing_embed = weights[_join_key(prefix, "missing_embed")]
        self.mlp_fc1.weight = weights[_join_key(prefix, "mlp.0.weight")]
        self.mlp_fc1.bias = weights[_join_key(prefix, "mlp.0.bias")]
        self.mlp_fc2.weight = weights[_join_key(prefix, "mlp.2.weight")]
        self.mlp_fc2.bias = weights[_join_key(prefix, "mlp.2.bias")]
        return self


class MLXClassificationHead(_BaseMLXModule):
    """MLX inference mirror of the R-HD-1 classification head (`LayerNorm -> Linear(D, K)`)."""

    def __init__(self, dim: int, num_classes: int, *, bias: bool = True) -> None:
        _require_mlx()
        super().__init__()
        if dim < 1 or num_classes < 1:
            raise ValueError(f"dim ({dim}) and num_classes ({num_classes}) must be >= 1.")
        self.dim = dim
        self.num_classes = num_classes
        self.norm = mx_nn.LayerNorm(dim)
        self.fc = mx_nn.Linear(dim, num_classes, bias=bias)
        self._compiled_forward: Callable[..., Any] | None = None

    def _forward_impl(self, x: Any) -> Any:
        return self.fc(self.norm(x)).astype(mx.float32)

    def enable_compile(self, *, shapeless: bool = False) -> MLXClassificationHead:
        self._compiled_forward = compile_mlx_callable(self._forward_impl, shapeless=shapeless)
        return self

    def __call__(self, x: Any) -> Any:
        fn = self._compiled_forward if self._compiled_forward is not None else self._forward_impl
        return fn(x)

    def load_from_weights(
        self,
        weights: Mapping[str, Any],
        prefix: str = "",
        *,
        norm_key: str = "norm",
        linear_key: str = "fc",
    ) -> MLXClassificationHead:
        self.norm.weight = weights[_join_key(prefix, f"{norm_key}.weight")]
        self.norm.bias = weights[_join_key(prefix, f"{norm_key}.bias")]
        self.fc.weight = weights[_join_key(prefix, f"{linear_key}.weight")]
        bias_full = _join_key(prefix, f"{linear_key}.bias")
        if bias_full in weights:
            self.fc.bias = weights[bias_full]
        return self


class MLXStride1CNNRefiner(_BaseMLXModule):
    """MLX inference mirror of `Stride1CNNRefiner` (R-S3-2, D-2).

    Accepts NCHW `[B, in_channels, H, W]` by default (matching PyTorch) and executes
    the dilated 2D convolutions and GroupNorm layers in MLX's native NHWC layout.
    """

    def __init__(
        self,
        in_channels: int = 4,
        channels: int = 32,
        num_groups: int = 8,
        dilations: Sequence[int] = (1, 1, 2, 4, 1, 1),
    ) -> None:
        _require_mlx()
        super().__init__()
        if in_channels < 1:
            raise ValueError(f"in_channels must be >= 1, got {in_channels}.")
        if channels < 1 or channels % num_groups != 0:
            raise ValueError(f"channels ({channels}) must be a positive multiple of num_groups ({num_groups}).")
        if not dilations or any(int(d) < 1 for d in dilations):
            raise ValueError(f"dilations must contain positive integers, got {dilations!r}.")

        self.in_channels = int(in_channels)
        self.channels = int(channels)
        self.num_groups = int(num_groups)
        self.dilations = tuple(int(d) for d in dilations)

        convs: list[Any] = []
        gn_weights: list[Any] = []
        gn_biases: list[Any] = []
        cur_in = self.in_channels
        for dilation in self.dilations:
            convs.append(
                mx_nn.Conv2d(
                    cur_in,
                    self.channels,
                    kernel_size=3,
                    stride=1,
                    padding=dilation,
                    dilation=dilation,
                    bias=True,
                )
            )
            gn_weights.append(mx.ones((self.channels,), dtype=mx.float32))
            gn_biases.append(mx.zeros((self.channels,), dtype=mx.float32))
            cur_in = self.channels

        self.convs = convs
        self.gn_weights = gn_weights
        self.gn_biases = gn_biases
        self.head = mx_nn.Conv2d(self.channels, 1, kernel_size=1, stride=1, padding=0, bias=True)
        self._compiled_forward_nchw: Callable[..., Any] | None = None
        self._compiled_forward_nhwc: Callable[..., Any] | None = None

    @property
    def receptive_field(self) -> int:
        return 1 + sum(2 * d for d in self.dilations)

    def _forward_nhwc(self, x_nhwc: Any) -> Any:
        h = x_nhwc
        for conv, gn_w, gn_b in zip(self.convs, self.gn_weights, self.gn_biases, strict=True):
            h = conv(h)
            h = _group_norm_nhwc(h, gn_w, gn_b, num_groups=self.num_groups)
            h = mx_nn.gelu(h)
        return self.head(h)

    def _forward_nchw(self, x_nchw: Any) -> Any:
        if x_nchw.ndim != 4 or x_nchw.shape[1] != self.in_channels:
            raise ValueError(
                f"MLXStride1CNNRefiner expects input [B, {self.in_channels}, H, W], got {tuple(x_nchw.shape)}."
            )
        out_nhwc = self._forward_nhwc(x_nchw.transpose(0, 2, 3, 1))
        return out_nhwc.transpose(0, 3, 1, 2)

    def enable_compile(self, *, shapeless: bool = False) -> MLXStride1CNNRefiner:
        self._compiled_forward_nchw = compile_mlx_callable(self._forward_nchw, shapeless=shapeless)
        self._compiled_forward_nhwc = compile_mlx_callable(self._forward_nhwc, shapeless=shapeless)
        return self

    def __call__(self, x: Any, *, channels_last: bool = False) -> Any:
        if channels_last:
            fn = self._compiled_forward_nhwc if self._compiled_forward_nhwc is not None else self._forward_nhwc
            return fn(x)
        fn = self._compiled_forward_nchw if self._compiled_forward_nchw is not None else self._forward_nchw
        return fn(x)

    def load_from_weights(self, weights: Mapping[str, Any], prefix: str = "") -> MLXStride1CNNRefiner:
        """Load PyTorch NCHW Conv2d (OIHW -> OHWI) and GroupNorm weights into MLX."""
        for idx, conv in enumerate(self.convs):
            conv_idx = 3 * idx
            gn_idx = 3 * idx + 1
            # PyTorch Conv2d weight [O, I, kH, kW] -> MLX Conv2d weight [O, kH, kW, I]
            conv.weight = weights[_join_key(prefix, f"backbone.{conv_idx}.weight")].transpose(0, 2, 3, 1)
            conv.bias = weights[_join_key(prefix, f"backbone.{conv_idx}.bias")]
            self.gn_weights[idx] = weights[_join_key(prefix, f"backbone.{gn_idx}.weight")]
            self.gn_biases[idx] = weights[_join_key(prefix, f"backbone.{gn_idx}.bias")]

        self.head.weight = weights[_join_key(prefix, "head.weight")].transpose(0, 2, 3, 1)
        self.head.bias = weights[_join_key(prefix, "head.bias")]
        return self


def _infer_modules_without_manifest(
    weights: Mapping[str, Any],
    arch_config: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Fallback heuristic to infer module specs when loading a raw safetensors file without a manifest."""
    specs: list[dict[str, Any]] = []
    keys = set(weights.keys())

    # 1. GatedCrossAttention modules identified by `log_tau` + `ln_q.weight`
    for k in sorted(keys):
        if k == "log_tau" or k.endswith(".log_tau"):
            prefix = k[: -len(".log_tau")] if k.endswith(".log_tau") else ""
            ln_q_key = _join_key(prefix, "ln_q.weight")
            if ln_q_key in keys:
                dim = int(weights[ln_q_key].shape[0])
                heads = int(arch_config.get("heads", 1))
                if dim % heads != 0:
                    heads = 1
                specs.append(
                    {
                        "type": "GatedCrossAttention",
                        "prefix": prefix,
                        "dim": dim,
                        "heads": heads,
                        "tau_min": 0.01,
                        "tau_max": 1.0,
                    }
                )

    # 2. PriorGeometryMLP / LiveGeometryMLP identified by `missing_embed`
    for k in sorted(keys):
        if k == "missing_embed" or k.endswith(".missing_embed"):
            prefix = k[: -len(".missing_embed")] if k.endswith(".missing_embed") else ""
            me = weights[k]
            in_coords, missing_dim = int(me.shape[0]), int(me.shape[1])
            fc1 = weights[_join_key(prefix, "mlp.0.weight")]
            fc2 = weights[_join_key(prefix, "mlp.2.weight")]
            hidden_dim, mlp_in = int(fc1.shape[0]), int(fc1.shape[1])
            dim = int(fc2.shape[0])
            vt_key = _join_key(prefix, "view_type_embed.weight")
            if in_coords == 4 and vt_key in keys:
                vt = weights[vt_key]
                num_vt, vt_dim = int(vt.shape[0]), int(vt.shape[1])
                n_bands = (mlp_in - missing_dim - vt_dim) // (2 * 4)
                specs.append(
                    {
                        "type": "PriorGeometryMLP",
                        "prefix": prefix,
                        "dim": dim,
                        "n_bands": n_bands,
                        "hidden_dim": hidden_dim,
                        "view_type_dim": vt_dim,
                        "missing_dim": missing_dim,
                        "num_view_types": num_vt,
                    }
                )
            elif in_coords == 3:
                n_bands = (mlp_in - missing_dim) // (2 * 3)
                specs.append(
                    {
                        "type": "LiveGeometryMLP",
                        "prefix": prefix,
                        "dim": dim,
                        "n_bands": n_bands,
                        "hidden_dim": hidden_dim,
                        "missing_dim": missing_dim,
                    }
                )

    # 3. Stride1CNNRefiner identified by `backbone.0.weight` + `head.weight` (4D conv weights)
    for k in sorted(keys):
        if k == "head.weight" or k.endswith(".head.weight"):
            prefix = k[: -len(".head.weight")] if k.endswith(".head.weight") else ""
            b0_key = _join_key(prefix, "backbone.0.weight")
            if b0_key in keys and weights[b0_key].ndim == 4 and weights[k].ndim == 4:
                b0 = weights[b0_key]
                channels, in_channels = int(b0.shape[0]), int(b0.shape[1])
                specs.append(
                    {
                        "type": "Stride1CNNRefiner",
                        "prefix": prefix,
                        "in_channels": in_channels,
                        "channels": channels,
                        "num_groups": 8 if channels % 8 == 0 else 1,
                        "dilations": [1, 1, 2, 4, 1, 1],
                    }
                )

    return specs


def load_mlx_modules_from_safetensors(
    weights_path: str | Path,
    *,
    compile_modules: bool = False,
) -> dict[str, Any]:
    """Load exported `.safetensors` weights into MLX inference mirror modules (D-2).

    Args:
        weights_path:    Path to a `.safetensors` file produced by `export_weights_safetensors`.
        compile_modules: If True, wrap module forward passes with `mx.compile` (§7.2).
    Returns:
        Dictionary mapping each module prefix (or `"root"` when exporting a standalone module)
        to its populated MLX module instance.
    """
    _require_mlx()
    path = Path(weights_path)
    if not path.is_file():
        raise FileNotFoundError(f"Safetensors checkpoint not found: {path}")

    metadata = load_exported_metadata(path)
    arch_config = parse_arch_config(metadata)
    raw_loaded = mx.load(str(path))
    weights: Mapping[str, Any] = raw_loaded if isinstance(raw_loaded, Mapping) else {}

    module_specs: list[dict[str, Any]] = list(arch_config.get("modules", []))
    if not module_specs:
        module_specs = _infer_modules_without_manifest(weights, arch_config)

    loaded_modules: dict[str, Any] = {}
    for spec in module_specs:
        mod_type = spec["type"]
        prefix = str(spec.get("prefix", ""))
        key = prefix if prefix else "root"

        if mod_type == "GatedCrossAttention":
            mod: Any = MLXGatedCrossAttention(
                dim=int(spec["dim"]),
                heads=int(spec["heads"]),
                tau_min=float(spec.get("tau_min", 0.01)),
                tau_max=float(spec.get("tau_max", 1.0)),
            ).load_from_weights(weights, prefix=prefix)
        elif mod_type == "PriorGeometryMLP":
            mod = MLXPriorGeometryMLP(
                dim=int(spec["dim"]),
                n_bands=int(spec.get("n_bands", 8)),
                hidden_dim=int(spec["hidden_dim"]) if "hidden_dim" in spec else None,
                view_type_dim=int(spec.get("view_type_dim", 16)),
                missing_dim=int(spec.get("missing_dim", 16)),
                num_view_types=int(spec.get("num_view_types", 3)),
            ).load_from_weights(weights, prefix=prefix)
        elif mod_type == "LiveGeometryMLP":
            mod = MLXLiveGeometryMLP(
                dim=int(spec["dim"]),
                n_bands=int(spec.get("n_bands", 8)),
                hidden_dim=int(spec["hidden_dim"]) if "hidden_dim" in spec else None,
                missing_dim=int(spec.get("missing_dim", 16)),
            ).load_from_weights(weights, prefix=prefix)
        elif mod_type == "ClassificationHead":
            mod = MLXClassificationHead(
                dim=int(spec["dim"]),
                num_classes=int(spec["num_classes"]),
                bias=bool(spec.get("has_bias", True)),
            ).load_from_weights(
                weights,
                prefix=prefix,
                norm_key=str(spec.get("norm_key", "norm")),
                linear_key=str(spec.get("linear_key", "fc")),
            )
        elif mod_type == "Stride1CNNRefiner":
            mod = MLXStride1CNNRefiner(
                in_channels=int(spec.get("in_channels", 4)),
                channels=int(spec.get("channels", 32)),
                num_groups=int(spec.get("num_groups", 8)),
                dilations=tuple(int(d) for d in spec.get("dilations", (1, 1, 2, 4, 1, 1))),
            ).load_from_weights(weights, prefix=prefix)
        else:
            continue

        if compile_modules and hasattr(mod, "enable_compile"):
            mod.enable_compile()
        loaded_modules[key] = mod

    return loaded_modules


__all__ = [
    "MLX_AVAILABLE",
    "MLXClassificationHead",
    "MLXGatedCrossAttention",
    "MLXLiveGeometryMLP",
    "MLXPriorGeometryMLP",
    "MLXStride1CNNRefiner",
    "compile_mlx_callable",
    "load_mlx_modules_from_safetensors",
    "mlx_max_prior_retrieval_score",
]
