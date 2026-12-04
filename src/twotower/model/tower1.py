from __future__ import annotations

import contextlib
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from twotower.data.schema import VIEW_TYPE_FLAT, ViewSet
from twotower.model.adapter import GatedCrossAttention, concat_prior_kv
from twotower.model.backbone import FrozenDINOBackbone
from twotower.model.geometry import (
    PriorGeometryMLP,
    build_live_geometry,
    build_prior_token_geometry,
)

logger = logging.getLogger("twotower.model.tower1")


def _backbone_param_dtype(bb: nn.Module) -> torch.dtype:
    first_param = next(bb.parameters(), None)
    if first_param is None:
        return torch.float32
    return first_param.dtype


def _compute_context(
    device: torch.device,
    compute_dtype: torch.dtype,
    param_dtype: torch.dtype,
) -> contextlib.AbstractContextManager[None]:
    """Device-agnostic autocast context matching R-BE-3 (no backend string branching)."""
    if compute_dtype != param_dtype and torch.amp.is_autocast_available(device.type):
        return torch.autocast(device_type=device.type, dtype=compute_dtype)
    return contextlib.nullcontext()


def _lookup_adapter(
    adapters: Mapping[int, GatedCrossAttention] | Mapping[str, nn.Module] | nn.ModuleDict,
    layer_idx: int,
) -> GatedCrossAttention:
    if isinstance(adapters, nn.ModuleDict):
        key = str(layer_idx)
        if key not in adapters:
            raise KeyError(f"Adapter for injection layer {layer_idx} not found in ModuleDict.")
        return adapters[key]  # type: ignore[return-value]
    if layer_idx in adapters:
        return adapters[layer_idx]  # type: ignore[index,return-value]
    str_key = str(layer_idx)
    if str_key in adapters:
        return adapters[str_key]  # type: ignore[index,return-value]
    raise KeyError(f"Adapter for injection layer {layer_idx} not found.")


@dataclass
class PriorFeatures:
    """Cached Tower 1 prior backbone features, geometry, masks, and pruning indices (§7.4, R-T1-2..5).

    Macro fields (shared across all slices of a part):
        macro_tokens:           Per-injection-layer patch tokens `{l: [1, R_max, D]}`.
        macro_geom:             `[1, R_max, 4]` float32 coordinates `(theta, z, u, v)`.
        macro_view_types:       `[1, R_max]` long view types `{0=flat, 1=projection, 2=shell}`.
        macro_mask:             `[1, R_max]` bool validity mask (`True` = kept foreground token).
        macro_retrieval_tokens: `[1, R_max, D]` final-norm patch tokens for R-HD-2 retrieval.
        keep_indices:           `[R_max]` long indices into flattened `[V * R0]` (0 for padded slots).
        n_foreground:           Number of foreground macro tokens before capping at `R_max`.

    Matched-section fields (Nominal-Prior Mode, per slice micro-batch):
        matched_tokens:           Optional `{l: [B, M, D]}` patch tokens.
        matched_geom:             Optional `[B, M, 4]` float32 coordinates `(0.0, z, u, v)`.
        matched_view_types:       Optional `[B, M]` long view types (`VIEW_TYPE_FLAT`).
        matched_mask:             Optional `[B, M]` bool validity mask (`False` where padded).
        matched_retrieval_tokens: Optional `[B, M, D]` final-norm patch tokens for R-HD-2 retrieval.
    """

    macro_tokens: dict[int, torch.Tensor]
    macro_geom: torch.Tensor
    macro_view_types: torch.Tensor
    macro_mask: torch.Tensor
    macro_retrieval_tokens: torch.Tensor
    keep_indices: torch.Tensor
    n_foreground: int
    matched_tokens: dict[int, torch.Tensor] | None = None
    matched_geom: torch.Tensor | None = None
    matched_view_types: torch.Tensor | None = None
    matched_mask: torch.Tensor | None = None
    matched_retrieval_tokens: torch.Tensor | None = None

    @property
    def r_max(self) -> int:
        return int(self.macro_mask.shape[1])

    @property
    def has_matched(self) -> bool:
        return (
            self.matched_tokens is not None
            and self.matched_geom is not None
            and self.matched_view_types is not None
            and self.matched_mask is not None
        )

    def with_matched(self, matched: Mapping[str, Any] | None) -> PriorFeatures:
        """Return a new PriorFeatures attaching (or clearing) per-slice matched-section features."""
        if matched is None:
            return PriorFeatures(
                macro_tokens=self.macro_tokens,
                macro_geom=self.macro_geom,
                macro_view_types=self.macro_view_types,
                macro_mask=self.macro_mask,
                macro_retrieval_tokens=self.macro_retrieval_tokens,
                keep_indices=self.keep_indices,
                n_foreground=self.n_foreground,
            )
        return PriorFeatures(
            macro_tokens=self.macro_tokens,
            macro_geom=self.macro_geom,
            macro_view_types=self.macro_view_types,
            macro_mask=self.macro_mask,
            macro_retrieval_tokens=self.macro_retrieval_tokens,
            keep_indices=self.keep_indices,
            n_foreground=self.n_foreground,
            matched_tokens=matched["matched_tokens"],
            matched_geom=matched["matched_geom"],
            matched_view_types=matched["matched_view_types"],
            matched_mask=matched["matched_mask"],
            matched_retrieval_tokens=matched.get("matched_retrieval_tokens"),
        )

    def to(
        self,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> PriorFeatures:
        """Move tensors to `device` and cast feature tensors to `dtype`, preserving geom/mask dtypes."""
        target_device = torch.device(device) if device is not None else None

        def _move_feat(t: torch.Tensor) -> torch.Tensor:
            return t.to(device=target_device, dtype=dtype)

        def _move_meta(t: torch.Tensor) -> torch.Tensor:
            return t.to(device=target_device) if target_device is not None else t

        return PriorFeatures(
            macro_tokens={k: _move_feat(v) for k, v in self.macro_tokens.items()},
            macro_geom=_move_meta(self.macro_geom),
            macro_view_types=_move_meta(self.macro_view_types),
            macro_mask=_move_meta(self.macro_mask),
            macro_retrieval_tokens=_move_feat(self.macro_retrieval_tokens),
            keep_indices=_move_meta(self.keep_indices),
            n_foreground=self.n_foreground,
            matched_tokens=(
                {k: _move_feat(v) for k, v in self.matched_tokens.items()}
                if self.matched_tokens is not None
                else None
            ),
            matched_geom=_move_meta(self.matched_geom) if self.matched_geom is not None else None,
            matched_view_types=(
                _move_meta(self.matched_view_types) if self.matched_view_types is not None else None
            ),
            matched_mask=_move_meta(self.matched_mask) if self.matched_mask is not None else None,
            matched_retrieval_tokens=(
                _move_feat(self.matched_retrieval_tokens)
                if self.matched_retrieval_tokens is not None
                else None
            ),
        )

    def retrieval_features_and_mask(
        self,
        batch_size: int,
        layer_idx: int | None = None,
        slice_valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return combined `(prior_raw_features [B, R, D], prior_valid_mask [B, R])` for R-HD-2.

        Args:
            batch_size:  Slice micro-batch size `B`.
            layer_idx:   If `None`, uses final-norm retrieval tokens (`heads.retrieval_layer == 'final'`).
                         Otherwise uses raw patch tokens captured at `layer_idx` (`'prefix'`).
            slice_valid: Optional `[B]` bool mask indicating non-dummy slices in the micro-batch.
        """
        if layer_idx is None:
            macro_feat = self.macro_retrieval_tokens
            matched_feat = self.matched_retrieval_tokens
        else:
            if layer_idx not in self.macro_tokens:
                raise KeyError(f"Layer {layer_idx} not present in PriorFeatures.macro_tokens.")
            macro_feat = self.macro_tokens[layer_idx]
            matched_feat = self.matched_tokens[layer_idx] if self.matched_tokens is not None else None

        macro_feat_b = macro_feat.expand(batch_size, -1, -1)
        macro_mask_b = self.macro_mask.to(dtype=torch.bool).expand(batch_size, -1)

        if slice_valid is not None:
            sv = slice_valid.to(device=macro_mask_b.device, dtype=torch.bool).unsqueeze(1)
            macro_mask_b = macro_mask_b & sv

        if matched_feat is not None and self.matched_mask is not None:
            if matched_feat.shape[0] != batch_size:
                raise ValueError(
                    f"matched_feat batch dim ({matched_feat.shape[0]}) != batch_size ({batch_size})."
                )
            matched_mask_b = self.matched_mask.to(dtype=torch.bool)
            if slice_valid is not None:
                sv = slice_valid.to(device=matched_mask_b.device, dtype=torch.bool).unsqueeze(1)
                matched_mask_b = matched_mask_b & sv
            feats = torch.cat((macro_feat_b, matched_feat), dim=1)
            mask = torch.cat((macro_mask_b, matched_mask_b), dim=1)
            return feats, mask

        return macro_feat_b, macro_mask_b


def prune_macro_tokens(
    layer_tokens: Mapping[int, torch.Tensor],
    retrieval_tokens: torch.Tensor,
    alpha: torch.Tensor,
    view_geom: torch.Tensor,
    patch_size: int,
    r_max: int,
) -> PriorFeatures:
    """Prune background macro tokens to static length `r_max` using one shared index set (R-T1-3, T-4, T-5).

    Average-pools `alpha [V, H1, W1]` to the patch grid `[V, H1 // p, W1 // p]`, ranks all
    `V * R0` tokens by foreground coverage, selects up to `r_max` foreground tokens using a
    single shared index set across every injection layer, retrieval tokens, and geometry
    metadata `(theta, z, u, v, view_type)`, and zero-pads to exact length `r_max` with
    `macro_mask = False` on padded slots.
    """
    if patch_size < 1:
        raise ValueError(f"patch_size must be >= 1, got {patch_size}.")
    if r_max < 1:
        raise ValueError(f"r_max must be >= 1, got {r_max}.")
    if retrieval_tokens.ndim != 3:
        raise ValueError(
            f"retrieval_tokens must have shape [V, R0, D], got {tuple(retrieval_tokens.shape)}."
        )

    device = retrieval_tokens.device
    feat_dtype = retrieval_tokens.dtype
    num_views, r0, embed_dim = retrieval_tokens.shape

    alpha_t = torch.as_tensor(alpha, device=device, dtype=torch.float32)
    if alpha_t.ndim != 3 or alpha_t.shape[0] != num_views:
        raise ValueError(
            f"alpha must have shape [V={num_views}, H1, W1], got {tuple(alpha_t.shape)}."
        )
    h1, w1 = int(alpha_t.shape[1]), int(alpha_t.shape[2])
    if h1 % patch_size != 0 or w1 % patch_size != 0:
        raise ValueError(
            f"alpha spatial dimensions ({h1}, {w1}) must be divisible by patch_size={patch_size}."
        )
    gh, gw = h1 // patch_size, w1 // patch_size
    if gh * gw != r0:
        raise ValueError(
            f"Patch grid ({gh} x {gw} = {gh * gw}) does not match token count R0={r0}."
        )

    geom_t = torch.as_tensor(view_geom, device=device, dtype=torch.float32)
    if geom_t.ndim != 2 or geom_t.shape != (num_views, 4):
        raise ValueError(f"view_geom must have shape [{num_views}, 4], got {tuple(geom_t.shape)}.")

    for layer_idx, tok in layer_tokens.items():
        if tok.shape != (num_views, r0, embed_dim):
            raise ValueError(
                f"layer_tokens[{layer_idx}] must have shape {(num_views, r0, embed_dim)}, "
                f"got {tuple(tok.shape)}."
            )

    total_tokens = num_views * r0
    coverage = F.avg_pool2d(
        alpha_t.unsqueeze(1),
        kernel_size=patch_size,
        stride=patch_size,
    ).reshape(total_tokens)

    fg_mask = coverage > 0.0
    n_foreground = int(fg_mask.sum().item())
    if n_foreground > r_max:
        logger.warning(
            "Tower 1 foreground token count (%d) exceeds R_max (%d); truncating to top-%d tokens by coverage.",
            n_foreground,
            r_max,
            r_max,
        )

    n_kept = min(n_foreground, r_max)
    all_coords, all_view_types = build_prior_token_geometry(geom_t, grid_h=gh, grid_w=gw)

    keep_indices = torch.zeros((r_max,), device=device, dtype=torch.long)
    macro_mask = torch.zeros((1, r_max), device=device, dtype=torch.bool)
    macro_geom = torch.zeros((1, r_max, 4), device=device, dtype=torch.float32)
    macro_view_types = torch.zeros((1, r_max), device=device, dtype=torch.long)
    macro_retrieval = torch.zeros((1, r_max, embed_dim), device=device, dtype=feat_dtype)
    macro_tokens: dict[int, torch.Tensor] = {
        int(layer_idx): torch.zeros((1, r_max, embed_dim), device=device, dtype=tok.dtype)
        for layer_idx, tok in layer_tokens.items()
    }

    if n_kept > 0:
        _, top_idx = torch.topk(coverage, k=n_kept, largest=True, sorted=True)
        keep_indices[:n_kept] = top_idx
        macro_mask[0, :n_kept] = True
        macro_geom[0, :n_kept] = all_coords[top_idx]
        macro_view_types[0, :n_kept] = all_view_types[top_idx]
        macro_retrieval[0, :n_kept] = retrieval_tokens.reshape(total_tokens, embed_dim)[top_idx]
        for layer_idx, tok in layer_tokens.items():
            macro_tokens[int(layer_idx)][0, :n_kept] = tok.reshape(total_tokens, embed_dim)[top_idx]

    return PriorFeatures(
        macro_tokens=macro_tokens,
        macro_geom=macro_geom,
        macro_view_types=macro_view_types,
        macro_mask=macro_mask,
        macro_retrieval_tokens=macro_retrieval,
        keep_indices=keep_indices,
        n_foreground=n_foreground,
    )


def encode_tower1_macro(
    bb: FrozenDINOBackbone,
    view_set: ViewSet,
    inject_layers: Sequence[int],
    r_max: int,
    device: torch.device | str,
    dtype: torch.dtype,
) -> PriorFeatures:
    """Run Tower 1 frozen backbone pass over macro views once per part and prune to `r_max` (R-T1-2..3, R-BB-3)."""
    if view_set.images.shape[1] != 3:
        raise ValueError(
            f"encode_tower1_macro requires 3-channel window-mapped ViewSet.images [V, 3, H1, W1], "
            f"got shape {view_set.images.shape}."
        )
    h1, w1 = view_set.height, view_set.width
    if h1 % bb.patch_size != 0 or w1 % bb.patch_size != 0:
        raise ValueError(
            f"ViewSet spatial size ({h1}, {w1}) must be divisible by backbone patch_size={bb.patch_size}."
        )
    inject_set = {int(layer_idx) for layer_idx in inject_layers}
    for layer_idx in inject_set:
        if layer_idx < 0 or layer_idx >= bb.n_blocks:
            raise IndexError(
                f"inject_layer {layer_idx} out of range for backbone with {bb.n_blocks} blocks."
            )

    dev = torch.device(device)
    param_dtype = _backbone_param_dtype(bb)
    grid_size = (h1 // bb.patch_size, w1 // bb.patch_size)

    with torch.no_grad():
        imgs = torch.as_tensor(view_set.images, device=dev, dtype=param_dtype)
        layer_tokens: dict[int, torch.Tensor] = {}
        with _compute_context(dev, dtype, param_dtype):
            x = bb.embed(imgs)
            for layer_idx in range(bb.n_blocks):
                x = bb.block(layer_idx, x, grid_size=grid_size)
                if layer_idx in inject_set:
                    _, patch = bb.split(x)
                    layer_tokens[layer_idx] = patch.to(dtype=dtype)
            _, retrieval_tokens = bb.split(bb.final_norm(x))
            retrieval_tokens = retrieval_tokens.to(dtype=dtype)

        alpha_t = torch.as_tensor(view_set.alpha, device=dev, dtype=torch.float32)
        geom_t = torch.as_tensor(view_set.geom, device=dev, dtype=torch.float32)
        return prune_macro_tokens(
            layer_tokens=layer_tokens,
            retrieval_tokens=retrieval_tokens,
            alpha=alpha_t,
            view_geom=geom_t,
            patch_size=bb.patch_size,
            r_max=r_max,
        )


def encode_tower1_matched(
    bb: FrozenDINOBackbone,
    matched_imgs: torch.Tensor,
    z_mm: torch.Tensor,
    valid_mask: torch.Tensor,
    inject_layers: Sequence[int],
    device: torch.device | str,
    dtype: torch.dtype,
) -> dict[str, Any]:
    """Encode per-slice matched-plane sections without pruning (R-T1-4, R-BB-3).

    Args:
        bb:            Shared frozen SSL ViT backbone.
        matched_imgs:  `[B, 3, H2, W2]` window-mapped matched-plane sections.
        z_mm:          `[B]` physical slice positions in mm.
        valid_mask:    `[B, H2, W2]` pixel-level (or `[B, M]` patch-level) bool validity mask.
        inject_layers: Backbone block indices at which adapters are injected.
        device:        Target `torch.device`.
        dtype:         Target compute dtype for cached feature tensors.
    Returns:
        Dictionary of matched fields compatible with `PriorFeatures.with_matched(...)`.
    """
    if matched_imgs.ndim != 4 or matched_imgs.shape[1] != 3:
        raise ValueError(
            f"matched_imgs must have shape [B, 3, H2, W2], got {tuple(matched_imgs.shape)}."
        )
    batch_size, _, h2, w2 = matched_imgs.shape
    if h2 % bb.patch_size != 0 or w2 % bb.patch_size != 0:
        raise ValueError(
            f"matched_imgs spatial size ({h2}, {w2}) must be divisible by patch_size={bb.patch_size}."
        )
    gh, gw = h2 // bb.patch_size, w2 // bb.patch_size
    num_patches = gh * gw

    inject_set = {int(layer_idx) for layer_idx in inject_layers}
    for layer_idx in inject_set:
        if layer_idx < 0 or layer_idx >= bb.n_blocks:
            raise IndexError(
                f"inject_layer {layer_idx} out of range for backbone with {bb.n_blocks} blocks."
            )

    dev = torch.device(device)
    param_dtype = _backbone_param_dtype(bb)

    with torch.no_grad():
        imgs = matched_imgs.to(device=dev, dtype=param_dtype)
        matched_tokens: dict[int, torch.Tensor] = {}
        with _compute_context(dev, dtype, param_dtype):
            x = bb.embed(imgs)
            for layer_idx in range(bb.n_blocks):
                x = bb.block(layer_idx, x, grid_size=(gh, gw))
                if layer_idx in inject_set:
                    _, patch = bb.split(x)
                    matched_tokens[layer_idx] = patch.to(dtype=dtype)
            _, matched_retrieval = bb.split(bb.final_norm(x))
            matched_retrieval = matched_retrieval.to(dtype=dtype)

        # Build patch-level validity mask [B, M] without host sync (R-BE-5)
        vm = valid_mask.to(device=dev)
        if vm.ndim == 3 and vm.shape == (batch_size, h2, w2):
            patch_valid = (
                F.max_pool2d(
                    vm.to(dtype=torch.float32).unsqueeze(1),
                    kernel_size=bb.patch_size,
                    stride=bb.patch_size,
                ).reshape(batch_size, num_patches)
                > 0.0
            )
        elif vm.ndim == 2 and vm.shape == (batch_size, num_patches):
            patch_valid = vm.to(dtype=torch.bool)
        else:
            raise ValueError(
                f"valid_mask must have shape [{batch_size}, {h2}, {w2}] or [{batch_size}, {num_patches}], "
                f"got {tuple(vm.shape)}."
            )

        # Matched-section geometry: (theta=0.0, z, u, v) with view_type = VIEW_TYPE_FLAT
        zuv = build_live_geometry(z_mm, grid_h=gh, grid_w=gw, device=dev, dtype=torch.float32)
        theta_zero = torch.zeros((batch_size, num_patches, 1), device=dev, dtype=torch.float32)
        matched_geom = torch.cat((theta_zero, zuv), dim=-1)
        matched_view_types = torch.full(
            (batch_size, num_patches),
            fill_value=VIEW_TYPE_FLAT,
            device=dev,
            dtype=torch.long,
        )

    return {
        "matched_tokens": matched_tokens,
        "matched_geom": matched_geom,
        "matched_view_types": matched_view_types,
        "matched_mask": patch_valid,
        "matched_retrieval_tokens": matched_retrieval,
    }


class PriorKVProvider:
    """Provides per-layer `(K, V, mask)` tensors for Tower 2 cross-attention adapters (R-AD-1, R-T1-5).

    Caching policy (R-T1-5):
      - `training=True`:  Recomputes `G1` and `adapter.project_kv` from cached `X1_l` on every
        `.kv(layer_idx)` call so gradients flow cleanly through `G1`, `W_K`, `W_V`, and `ln_kv`.
      - `training=False`: Projects macro `K_l, V_l` once per part under `torch.no_grad()` and
        caches them across all slice batches (`with_matched_batch` shares the macro cache),
        while projecting matched-section `K_l, V_l` per slice batch.
    """

    def __init__(
        self,
        prior: PriorFeatures,
        adapters: Mapping[int, GatedCrossAttention] | nn.ModuleDict,
        g1_mlp: PriorGeometryMLP,
        batch_size: int,
        *,
        training: bool = False,
        slice_valid: torch.Tensor | None = None,
        _shared_macro_kv_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
        _shared_g1_macro: torch.Tensor | None = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
        self.prior = prior
        self.adapters = adapters
        self.g1_mlp = g1_mlp
        self.batch_size = int(batch_size)
        self.training = bool(training)
        self.slice_valid = slice_valid
        self._macro_kv_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = (
            _shared_macro_kv_cache if _shared_macro_kv_cache is not None else {}
        )
        self._g1_macro_cache: torch.Tensor | None = _shared_g1_macro

    def precompute_macro_kv(self, layers: Sequence[int] | None = None) -> PriorKVProvider:
        """Eagerly project and cache macro `(K_l, V_l)` in inference mode (R-T1-5)."""
        if self.training:
            raise RuntimeError("precompute_macro_kv() is only valid in inference mode (training=False).")
        target_layers = list(layers) if layers is not None else list(self.prior.macro_tokens.keys())
        with torch.no_grad():
            g1_macro = self._get_inference_g1_macro()
            for layer_idx in target_layers:
                if layer_idx not in self._macro_kv_cache:
                    adapter = _lookup_adapter(self.adapters, layer_idx)
                    x1_macro = self.prior.macro_tokens[layer_idx]
                    self._macro_kv_cache[layer_idx] = adapter.project_kv(
                        x1_macro,
                        g1_macro.to(dtype=x1_macro.dtype),
                    )
        return self

    def with_matched_batch(
        self,
        matched: Mapping[str, Any] | None,
        batch_size: int,
        slice_valid: torch.Tensor | None = None,
    ) -> PriorKVProvider:
        """Create a per-slice-batch provider sharing the cached macro K/V (inference amortization)."""
        return PriorKVProvider(
            prior=self.prior.with_matched(matched),
            adapters=self.adapters,
            g1_mlp=self.g1_mlp,
            batch_size=batch_size,
            training=self.training,
            slice_valid=slice_valid,
            _shared_macro_kv_cache=None if self.training else self._macro_kv_cache,
            _shared_g1_macro=None if self.training else self._g1_macro_cache,
        )

    def _get_inference_g1_macro(self) -> torch.Tensor:
        if self._g1_macro_cache is None:
            self._g1_macro_cache = self.g1_mlp(self.prior.macro_geom, self.prior.macro_view_types)
        return self._g1_macro_cache

    def _macro_mask_for_batch(self) -> torch.Tensor:
        mask = self.prior.macro_mask.to(dtype=torch.bool)
        if self.slice_valid is not None:
            sv = self.slice_valid.to(device=mask.device, dtype=torch.bool).unsqueeze(1)
            return mask.expand(self.batch_size, -1) & sv
        return mask

    def kv(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(k [B, h, R, dh], v [B, h, R, dh], mask [B, R])` for injection layer `layer_idx`."""
        adapter = _lookup_adapter(self.adapters, layer_idx)
        x1_macro = self.prior.macro_tokens[layer_idx]
        macro_mask = self._macro_mask_for_batch()

        if self.training:
            g1_macro = self.g1_mlp(self.prior.macro_geom, self.prior.macro_view_types)
            macro_k, macro_v = adapter.project_kv(x1_macro, g1_macro.to(dtype=x1_macro.dtype))

            if self.prior.has_matched:
                assert self.prior.matched_tokens is not None
                assert self.prior.matched_geom is not None
                assert self.prior.matched_view_types is not None
                assert self.prior.matched_mask is not None
                x1_matched = self.prior.matched_tokens[layer_idx]
                g1_matched = self.g1_mlp(self.prior.matched_geom, self.prior.matched_view_types)
                matched_k, matched_v = adapter.project_kv(
                    x1_matched,
                    g1_matched.to(dtype=x1_matched.dtype),
                )
                matched_mask = self.prior.matched_mask.to(dtype=torch.bool)
                if self.slice_valid is not None:
                    sv = self.slice_valid.to(device=matched_mask.device, dtype=torch.bool).unsqueeze(1)
                    matched_mask = matched_mask & sv
                return concat_prior_kv(
                    macro_k,
                    macro_v,
                    macro_mask,
                    matched_k,
                    matched_v,
                    matched_mask,
                    batch_size=self.batch_size,
                )

            return concat_prior_kv(
                macro_k,
                macro_v,
                macro_mask,
                batch_size=self.batch_size,
            )

        # Inference mode: cache macro K/V once per part, compute matched K/V per slice batch (R-T1-5)
        with torch.no_grad():
            if layer_idx not in self._macro_kv_cache:
                g1_macro = self._get_inference_g1_macro()
                self._macro_kv_cache[layer_idx] = adapter.project_kv(
                    x1_macro,
                    g1_macro.to(dtype=x1_macro.dtype),
                )
            macro_k, macro_v = self._macro_kv_cache[layer_idx]

            if self.prior.has_matched:
                assert self.prior.matched_tokens is not None
                assert self.prior.matched_geom is not None
                assert self.prior.matched_view_types is not None
                assert self.prior.matched_mask is not None
                x1_matched = self.prior.matched_tokens[layer_idx]
                g1_matched = self.g1_mlp(self.prior.matched_geom, self.prior.matched_view_types)
                matched_k, matched_v = adapter.project_kv(
                    x1_matched,
                    g1_matched.to(dtype=x1_matched.dtype),
                )
                matched_mask = self.prior.matched_mask.to(dtype=torch.bool)
                if self.slice_valid is not None:
                    sv = self.slice_valid.to(device=matched_mask.device, dtype=torch.bool).unsqueeze(1)
                    matched_mask = matched_mask & sv
                return concat_prior_kv(
                    macro_k,
                    macro_v,
                    macro_mask,
                    matched_k,
                    matched_v,
                    matched_mask,
                    batch_size=self.batch_size,
                )

            return concat_prior_kv(
                macro_k,
                macro_v,
                macro_mask,
                batch_size=self.batch_size,
            )


__all__ = [
    "PriorFeatures",
    "PriorKVProvider",
    "encode_tower1_macro",
    "encode_tower1_matched",
    "prune_macro_tokens",
]
