from __future__ import annotations

import hashlib
import math
import os
import re
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file
from torch import nn

from twotower.backend.precision import fp32_autocast_off
from twotower.config import TwoTowerConfig
from twotower.model.adapter import GatedCrossAttention, default_inject_layers
from twotower.model.backbone import FrozenDINOBackbone, check_commercial_license
from twotower.model.geometry import LiveGeometryMLP, PriorGeometryMLP, build_live_geometry
from twotower.model.heads import ClassificationHead, compute_retrieval_scores
from twotower.model.refiner import Stride1CNNRefiner
from twotower.model.tower1 import PriorFeatures, PriorKVProvider
from twotower.model.tower2 import tower2_forward

_SAFE_KEY_RE = re.compile(r"[^A-Za-z0-9_.-]+")


class TwoTowerModel(nn.Module):
    """Unified Two-Tower SSL ViT model combining frozen backbone, adapters, heads, and refiner (R-TR-1..4).

    Holds:
      - `backbone`: Frozen shared DINOv2/DINOv3 backbone (`requires_grad=False`, locked `eval()`).
      - `g1_mlp`:   Trainable Tower 1 geometry MLP `G1(theta, z, u, v, view_type) -> D`.
      - `g2_mlp`:   Trainable Tower 2 geometry MLP `G2(z, u, v) -> D`.
      - `adapters`: `nn.ModuleDict` of `GatedCrossAttention` modules keyed by `str(l)` for
                    `l in inject_layers` (empty when `use_tower1=False` for T-12 No-Tower-1 ablation).
      - `cls_head`: Trainable per-patch `ClassificationHead`.
      - `refiner`:  Trainable `Stride1CNNRefiner` for Stage 3 native-resolution ROI refinement.
    """

    def __init__(
        self,
        backbone: FrozenDINOBackbone,
        *,
        inject_layers: Sequence[int] | None = None,
        heads: int = 12,
        tau_init: float = 0.1,
        num_classes: int = 3,
        use_tower1: bool = True,
        retrieval_layer: str = "final",
        n_fourier_bands: int = 8,
        refiner_channels: int = 32,
    ) -> None:
        super().__init__()
        if retrieval_layer not in ("final", "prefix"):
            raise ValueError(f"retrieval_layer must be 'final' or 'prefix', got {retrieval_layer!r}.")

        self.backbone = backbone
        self.use_tower1 = bool(use_tower1)
        self.retrieval_layer = retrieval_layer
        self.num_classes = int(num_classes)

        dim = backbone.embed_dim
        self.g1_mlp = PriorGeometryMLP(dim=dim, n_bands=n_fourier_bands)
        self.g2_mlp = LiveGeometryMLP(dim=dim, n_bands=n_fourier_bands)

        if self.use_tower1:
            resolved_layers = (
                sorted(int(layer_idx) for layer_idx in inject_layers)
                if inject_layers is not None
                else default_inject_layers(backbone.n_blocks)
            )
            for layer_idx in resolved_layers:
                if layer_idx < 0 or layer_idx >= backbone.n_blocks:
                    raise IndexError(
                        f"inject_layer {layer_idx} out of range for backbone with {backbone.n_blocks} blocks."
                    )
            self.inject_layers: tuple[int, ...] = tuple(resolved_layers)
            self.adapters = nn.ModuleDict(
                {
                    str(layer_idx): GatedCrossAttention(
                        dim=dim,
                        heads=heads,
                        tau_init=tau_init,
                    )
                    for layer_idx in self.inject_layers
                }
            )
        else:
            self.inject_layers = ()
            self.adapters = nn.ModuleDict()
            for param in self.g1_mlp.parameters():
                param.requires_grad = False
            for param in self.g2_mlp.parameters():
                param.requires_grad = False

        self.cls_head = ClassificationHead(dim=dim, num_classes=num_classes)
        self.refiner = Stride1CNNRefiner(in_channels=4, channels=refiner_channels)

    @classmethod
    def from_config(
        cls,
        cfg: TwoTowerConfig,
        *,
        pretrained: bool = True,
        use_tower1: bool = True,
        commercial: bool = False,
        backbone: FrozenDINOBackbone | None = None,
    ) -> TwoTowerModel:
        """Instantiate from `TwoTowerConfig`, enforcing the R-BB-4 commercial license gate.

        Pass `backbone` to share one frozen backbone between models; `pretrained` is then ignored.
        """
        check_commercial_license(
            backbone.model_name if backbone is not None else cfg.model.backbone,
            dinov3_reviewed=cfg.legal.dinov3_reviewed,
            commercial=commercial,
        )
        if backbone is None:
            backbone = FrozenDINOBackbone(cfg.model.backbone, pretrained=pretrained)
        return cls(
            backbone=backbone,
            inject_layers=cfg.model.inject_layers,
            heads=cfg.model.heads,
            tau_init=cfg.model.tau_init,
            num_classes=cfg.model.num_classes,
            use_tower1=use_tower1,
            retrieval_layer=cfg.heads.retrieval_layer,
        )

    def train(self, mode: bool = True) -> TwoTowerModel:
        """Set train/eval mode while keeping the frozen SSL backbone locked in eval() (D-5)."""
        super().train(mode)
        self.backbone.eval()
        return self

    def parameter_counts(self) -> dict[str, int]:
        """Return trainable, frozen, total, and per-module parameter counts (R-TR-1)."""

        def _count(module: nn.Module) -> int:
            return sum(int(p.numel()) for p in module.parameters())

        trainable = sum(int(p.numel()) for p in self.parameters() if p.requires_grad)
        frozen = sum(int(p.numel()) for p in self.parameters() if not p.requires_grad)
        return {
            "trainable": trainable,
            "frozen": frozen,
            "total": trainable + frozen,
            "backbone": _count(self.backbone),
            "g1_mlp": _count(self.g1_mlp),
            "g2_mlp": _count(self.g2_mlp),
            "adapters": _count(self.adapters),
            "cls_head": _count(self.cls_head),
            "refiner": _count(self.refiner),
        }

    def build_prior_provider(
        self,
        prior: PriorFeatures,
        batch_size: int,
        training: bool = False,
        slice_valid: torch.Tensor | None = None,
    ) -> PriorKVProvider:
        """Construct a `PriorKVProvider` bound to this model's adapters and `g1_mlp`."""
        return PriorKVProvider(
            prior=prior,
            adapters=self.adapters,
            g1_mlp=self.g1_mlp,
            batch_size=batch_size,
            training=training,
            slice_valid=slice_valid,
        )

    def forward_slices(
        self,
        live_imgs: torch.Tensor | None,
        z_mm: torch.Tensor,
        prior: PriorFeatures | PriorKVProvider | None,
        *,
        prefix_tokens: torch.Tensor | None = None,
        retrieval_layer: str | None = None,
        return_retrieval: bool = True,
        grid_size: tuple[int, int] | None = None,
        slice_valid: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run Tower 2 + classification & retrieval heads on a slice micro-batch.

        Args:
            live_imgs:        `[B, 3, H2, W2]` live slices (may be `None` if `prefix_tokens` is passed).
            z_mm:             `[B]` physical slice positions in mm.
            prior:            `PriorFeatures`, cached `PriorKVProvider`, or `None` (No-Tower-1 ablation).
            prefix_tokens:    Optional cached prefix `[B, T_sp + M, D]` before block `inject_layers[0]`.
            retrieval_layer:  `"final"` or `"prefix"` (defaults to `self.retrieval_layer`).
            return_retrieval: Whether to compute fixed fp32 retrieval scores (R-HD-2).
            grid_size:        Optional `(grid_h, grid_w)` needed for non-square cached `prefix_tokens`.
            slice_valid:      Optional `[B]` bool mask (`False` for padded dummy slices at batch tail).

        Returns:
            Dictionary containing:
              - `"logits"`:    `[B, M, K]` fp32 class logits.
              - `"tokens"`:    `[B, M, D]` enriched Tower 2 patch tokens.
              - `"retrieval"`: `[B, M]` fp32 retrieval scores (included when `return_retrieval=True`).
        """
        if live_imgs is not None:
            batch_size = int(live_imgs.shape[0])
            gh = int(live_imgs.shape[-2]) // self.backbone.patch_size
            gw = int(live_imgs.shape[-1]) // self.backbone.patch_size
        elif prefix_tokens is not None:
            batch_size = int(prefix_tokens.shape[0])
            if grid_size is not None:
                gh, gw = int(grid_size[0]), int(grid_size[1])
            else:
                num_patches = int(prefix_tokens.shape[1]) - self.backbone.n_special
                side = math.isqrt(num_patches)
                if side * side != num_patches:
                    raise ValueError(
                        f"Non-square patch count {num_patches} requires explicit grid_size=(gh, gw) "
                        "when live_imgs is None."
                    )
                gh, gw = side, side
        else:
            raise ValueError("Either live_imgs or prefix_tokens must be provided to forward_slices.")

        ret_layer = retrieval_layer if retrieval_layer is not None else self.retrieval_layer
        if ret_layer not in ("final", "prefix"):
            raise ValueError(f"retrieval_layer must be 'final' or 'prefix', got {ret_layer!r}.")

        if isinstance(prior, PriorKVProvider):
            provider: PriorKVProvider | None = prior
            prior_features: PriorFeatures | None = prior.prior
        elif prior is not None:
            prior_features = prior
            provider = (
                self.build_prior_provider(
                    prior,
                    batch_size=batch_size,
                    training=self.training,
                    slice_valid=slice_valid,
                )
                if len(self.adapters) > 0
                else None
            )
        else:
            prior_features = None
            provider = None

        if len(self.adapters) > 0:
            live_coords = build_live_geometry(
                z_mm,
                grid_h=gh,
                grid_w=gw,
                device=z_mm.device,
                dtype=torch.float32,
            )
            g2 = self.g2_mlp(live_coords)
        else:
            g2 = torch.empty(
                (batch_size, gh * gw, self.backbone.embed_dim),
                device=z_mm.device,
                dtype=torch.float32,
            )

        need_raw_retrieval = bool(return_retrieval and prior_features is not None)
        if need_raw_retrieval:
            tokens, raw_live = tower2_forward(
                self.backbone,
                self.adapters,
                live_imgs,
                g2,
                provider,
                return_raw_retrieval=True,
                retrieval_layer=ret_layer,
                prefix_tokens=prefix_tokens,
                grid_size=(gh, gw),
            )
        else:
            tokens = tower2_forward(
                self.backbone,
                self.adapters,
                live_imgs,
                g2,
                provider,
                return_raw_retrieval=False,
                retrieval_layer=ret_layer,
                prefix_tokens=prefix_tokens,
                grid_size=(gh, gw),
            )
            raw_live = None

        logits = self.cls_head(tokens)
        outputs: dict[str, torch.Tensor] = {
            "logits": logits,
            "tokens": tokens,
        }

        if return_retrieval:
            if prior_features is not None and raw_live is not None:
                ret_layer_idx = (
                    min(self.inject_layers)
                    if ret_layer == "prefix" and len(self.inject_layers) > 0
                    else None
                )
                prior_raw, prior_mask = prior_features.retrieval_features_and_mask(
                    batch_size=batch_size,
                    layer_idx=ret_layer_idx,
                    slice_valid=slice_valid,
                )
                outputs["retrieval"] = compute_retrieval_scores(raw_live, prior_raw, prior_mask)
            else:
                outputs["retrieval"] = torch.zeros(
                    (batch_size, tokens.shape[1]),
                    device=tokens.device,
                    dtype=torch.float32,
                )

        return outputs

    def make_optimizer(
        self,
        lr_adapter: float = 1.0e-4,
        lr_refiner: float = 3.0e-4,
        weight_decay: float = 0.05,
    ) -> torch.optim.AdamW:
        """Build AdamW optimizer with separate adapter/refiner LRs and no decay on alpha/log_tau/norms/biases (R-TR-4)."""
        norm_param_ids: set[int] = set()
        for module in self.modules():
            if isinstance(module, (nn.LayerNorm, nn.GroupNorm)):
                for p in module.parameters(recurse=False):
                    norm_param_ids.add(id(p))

        adapter_decay: list[nn.Parameter] = []
        adapter_no_decay: list[nn.Parameter] = []
        refiner_decay: list[nn.Parameter] = []
        refiner_no_decay: list[nn.Parameter] = []

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            leaf = name.rsplit(".", 1)[-1]
            no_decay = (
                leaf in ("alpha", "log_tau", "bias")
                or param.ndim <= 1
                or id(param) in norm_param_ids
            )
            is_refiner = name == "refiner" or name.startswith("refiner.")
            if is_refiner:
                if no_decay:
                    refiner_no_decay.append(param)
                else:
                    refiner_decay.append(param)
            else:
                if no_decay:
                    adapter_no_decay.append(param)
                else:
                    adapter_decay.append(param)

        param_groups: list[dict[str, object]] = []
        if adapter_decay:
            param_groups.append(
                {
                    "name": "adapter_decay",
                    "params": adapter_decay,
                    "lr": lr_adapter,
                    "weight_decay": weight_decay,
                }
            )
        if adapter_no_decay:
            param_groups.append(
                {
                    "name": "adapter_no_decay",
                    "params": adapter_no_decay,
                    "lr": lr_adapter,
                    "weight_decay": 0.0,
                }
            )
        if refiner_decay:
            param_groups.append(
                {
                    "name": "refiner_decay",
                    "params": refiner_decay,
                    "lr": lr_refiner,
                    "weight_decay": weight_decay,
                }
            )
        if refiner_no_decay:
            param_groups.append(
                {
                    "name": "refiner_no_decay",
                    "params": refiner_no_decay,
                    "lr": lr_refiner,
                    "weight_decay": 0.0,
                }
            )

        return torch.optim.AdamW(param_groups)


def make_cosine_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int = 500,
    min_lr_ratio: float = 0.0,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Create linear-warmup + cosine-decay LR schedule (R-TR-4)."""
    if total_steps < 1:
        raise ValueError(f"total_steps must be >= 1, got {total_steps}.")
    if warmup_steps < 0:
        raise ValueError(f"warmup_steps must be >= 0, got {warmup_steps}.")

    def _lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if total_steps <= warmup_steps:
            return 1.0
        progress = min(1.0, max(0.0, float(step - warmup_steps) / float(total_steps - warmup_steps)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


class PrefixCache:
    """Disk-backed fp16 `safetensors` prefix activation cache bounded by `max_cache_gb` (R-TR-2).

    Stores frozen backbone activations `[T_sp + M, D]` (or batched `[B, T_sp + M, D]`) before
    block `inject_layers[0]`. When storing a new entry would exceed `max_cache_gb`, `put()`
    declines to write and returns `False`, signaling the caller to compute on the fly.
    """

    def __init__(self, cache_dir: str | Path, max_cache_gb: float = 50.0) -> None:
        if max_cache_gb < 0.0:
            raise ValueError(f"max_cache_gb must be >= 0, got {max_cache_gb}.")
        self.cache_dir = Path(cache_dir).expanduser()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_cache_gb = float(max_cache_gb)
        self.max_bytes = int(self.max_cache_gb * (1024**3))
        self._current_bytes = self._scan_size_bytes()

    def _scan_size_bytes(self) -> int:
        total = 0
        for entry in self.cache_dir.glob("*.safetensors"):
            if entry.is_file():
                total += entry.stat().st_size
        return total

    def _key_path(self, key: str) -> Path:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
        safe = _SAFE_KEY_RE.sub("_", key).strip("_")[:48]
        filename = f"{safe}_{digest}.safetensors" if safe else f"{digest}.safetensors"
        return self.cache_dir / filename

    def current_size_bytes(self) -> int:
        """Return total on-disk bytes occupied by cached `.safetensors` files."""
        self._current_bytes = self._scan_size_bytes()
        return self._current_bytes

    def __contains__(self, key: str) -> bool:
        return self._key_path(key).is_file()

    def get(
        self,
        key: str,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor | None:
        """Load cached fp16 prefix tensor for `key`, or return `None` on a cache miss."""
        path = self._key_path(key)
        if not path.is_file():
            return None
        loaded = safetensors_load_file(str(path), device="cpu")
        tensor = loaded["prefix"]
        if device is not None or dtype is not None:
            tensor = tensor.to(device=device, dtype=dtype)
        return tensor

    def put(self, key: str, tensor: torch.Tensor) -> bool:
        """Persist `tensor` as fp16 `safetensors` if within the byte budget; return whether stored."""
        if self.max_bytes <= 0:
            return False

        path = self._key_path(key)
        old_size = path.stat().st_size if path.is_file() else 0

        fp16_cpu = tensor.detach().to(device="cpu", dtype=torch.float16).contiguous()
        est_size = fp16_cpu.numel() * 2
        if self._current_bytes - old_size + est_size > self.max_bytes:
            return False

        tmp_fd, tmp_name = tempfile.mkstemp(prefix=".prefix_", suffix=".tmp", dir=str(self.cache_dir))
        tmp_path = Path(tmp_name)
        try:
            os.close(tmp_fd)
            safetensors_save_file({"prefix": fp16_cpu}, str(tmp_path))
            new_size = tmp_path.stat().st_size
            projected_total = self._current_bytes - old_size + new_size
            if projected_total > self.max_bytes:
                tmp_path.unlink(missing_ok=True)
                return False
            tmp_path.replace(path)
            self._current_bytes = projected_total
            return True
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    def get_or_compute(
        self,
        key: str,
        compute_fn: Callable[[], torch.Tensor],
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Return cached prefix if available; otherwise compute, cache if budget permits, and return."""
        cached = self.get(key, device=device, dtype=dtype)
        if cached is not None:
            return cached
        computed = compute_fn()
        self.put(key, computed)
        if device is not None or dtype is not None:
            computed = computed.to(device=device, dtype=dtype)
        return computed

    def clear(self) -> None:
        """Delete all cached `.safetensors` files in `cache_dir`."""
        for entry in self.cache_dir.glob("*.safetensors"):
            entry.unlink(missing_ok=True)
        self._current_bytes = 0


def focal_bce_with_soft_targets(
    logits: torch.Tensor,
    soft_targets: torch.Tensor,
    gamma: float = 2.0,
    alpha: float = 0.25,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Focal binary cross-entropy supporting continuous soft patch-coverage targets in [0, 1] (R-TR-3).

    Uses quality-focal modulating weight `|y - p|^gamma` and linearly interpolated class balance
    `alpha_t = alpha * y + (1 - alpha) * (1 - y)`, which reduces exactly to standard focal BCE
    for binary `{0, 1}` targets and reaches minimum modulation at `p == y` for soft targets.
    Always computed in fp32 (R-BE-6).
    """
    if logits.shape != soft_targets.shape:
        raise ValueError(
            f"logits shape {tuple(logits.shape)} must match soft_targets shape {tuple(soft_targets.shape)}."
        )

    with fp32_autocast_off(logits.device):
        logits_f = logits.float()
        targets_f = soft_targets.float().clamp(0.0, 1.0)
        bce = F.binary_cross_entropy_with_logits(logits_f, targets_f, reduction="none")
        probs = torch.sigmoid(logits_f)
        focal_weight = torch.abs(targets_f - probs).pow(float(gamma))
        alpha_t = float(alpha) * targets_f + (1.0 - float(alpha)) * (1.0 - targets_f)
        loss = alpha_t * focal_weight * bce

        if mask is not None:
            mask_f = mask.to(device=loss.device, dtype=torch.float32)
            while mask_f.ndim < loss.ndim:
                mask_f = mask_f.unsqueeze(-1)
            mask_f = mask_f.expand_as(loss)
            return (loss * mask_f).sum() / mask_f.sum().clamp_min(1.0)
        return loss.mean()


def refiner_bce_dice_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    eps: float = 1e-6,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """BCE + Soft Dice loss on native-resolution ROI masks in fp32 (R-TR-3, R-BE-6)."""
    if logits.shape != targets.shape:
        raise ValueError(
            f"logits shape {tuple(logits.shape)} must match targets shape {tuple(targets.shape)}."
        )

    with fp32_autocast_off(logits.device):
        logits_f = logits.float()
        targets_f = targets.float().clamp(0.0, 1.0)
        bce_map = F.binary_cross_entropy_with_logits(logits_f, targets_f, reduction="none")
        probs = torch.sigmoid(logits_f)

        if mask is not None:
            mask_f = mask.to(device=logits_f.device, dtype=torch.float32)
            while mask_f.ndim < logits_f.ndim:
                mask_f = mask_f.unsqueeze(1)
            mask_f = mask_f.expand_as(logits_f)
            bce = (bce_map * mask_f).sum() / mask_f.sum().clamp_min(1.0)
            probs_m = probs * mask_f
            targets_m = targets_f * mask_f
        else:
            bce = bce_map.mean()
            probs_m = probs
            targets_m = targets_f

        reduce_dims = tuple(range(1, probs_m.ndim)) if probs_m.ndim >= 2 else (0,)
        intersection = (probs_m * targets_m).sum(dim=reduce_dims)
        denom = probs_m.sum(dim=reduce_dims) + targets_m.sum(dim=reduce_dims)
        dice = (2.0 * intersection + float(eps)) / (denom + float(eps))
        dice_loss = (1.0 - dice).mean()
        return bce + dice_loss


def combined_loss(
    cls_logits: torch.Tensor,
    cls_soft_targets: torch.Tensor,
    ref_logits: torch.Tensor | None = None,
    ref_targets: torch.Tensor | None = None,
    lambda_cls: float = 1.0,
    lambda_ref: float = 1.0,
    *,
    cls_mask: torch.Tensor | None = None,
    ref_mask: torch.Tensor | None = None,
    focal_gamma: float = 2.0,
    focal_alpha: float = 0.25,
) -> dict[str, torch.Tensor]:
    """Compute weighted combined training objective `L = lambda_cls * L_cls + lambda_ref * L_ref` (R-TR-3)."""
    if (ref_logits is None) != (ref_targets is None):
        raise ValueError("ref_logits and ref_targets must either both be provided or both be None.")

    loss_cls = focal_bce_with_soft_targets(
        cls_logits,
        cls_soft_targets,
        gamma=focal_gamma,
        alpha=focal_alpha,
        mask=cls_mask,
    )
    if ref_logits is not None and ref_targets is not None:
        loss_ref = refiner_bce_dice_loss(ref_logits, ref_targets, mask=ref_mask)
    else:
        loss_ref = cls_logits.new_zeros((), dtype=torch.float32)

    total = float(lambda_cls) * loss_cls + float(lambda_ref) * loss_ref
    return {
        "total": total,
        "cls": loss_cls,
        "ref": loss_ref,
    }


__all__ = [
    "PrefixCache",
    "TwoTowerModel",
    "combined_loss",
    "focal_bce_with_soft_targets",
    "make_cosine_warmup_scheduler",
    "refiner_bce_dice_loss",
]
