from __future__ import annotations

import math

import timm
import torch
from timm.models.eva import Eva
from torch import nn

LICENSE_DINOV2 = "Apache-2.0"
LICENSE_DINOV3 = "DINOv3-License"
LICENSE_UNKNOWN = "unknown"


def backbone_license(model_name: str) -> str:
    """Return the license identifier for a timm SSL ViT backbone (R-BB-4)."""
    lowered = model_name.lower()
    if "dinov3" in lowered:
        return LICENSE_DINOV3
    if "dinov2" in lowered:
        return LICENSE_DINOV2
    return LICENSE_UNKNOWN


def check_commercial_license(
    model_name: str,
    dinov3_reviewed: bool,
    commercial: bool = False,
) -> None:
    """Enforce the R-BB-4 commercial license gate for DINOv3 backbones."""
    if commercial and backbone_license(model_name) == LICENSE_DINOV3 and not dinov3_reviewed:
        raise PermissionError(
            f"Backbone '{model_name}' uses the custom {LICENSE_DINOV3}. "
            "Commercial execution requires legal review and `legal.dinov3_reviewed: true` in config (R-BB-4)."
        )


def _extract_square_patch_size(model: nn.Module) -> int:
    patch_embed = getattr(model, "patch_embed", None)
    if patch_embed is None or not hasattr(patch_embed, "patch_size"):
        raise ValueError(f"Unsupported backbone {type(model).__name__}: missing patch_embed.patch_size.")
    raw_ps = patch_embed.patch_size
    if isinstance(raw_ps, tuple):
        if len(raw_ps) != 2 or int(raw_ps[0]) != int(raw_ps[1]):
            raise ValueError(f"Only square patch sizes are supported, got {raw_ps!r}.")
        return int(raw_ps[0])
    return int(raw_ps)


class FrozenDINOBackbone(nn.Module):
    """Uniform frozen wrapper around timm DINOv2 (VisionTransformer) and DINOv3 (Eva) backbones.

    Implements R-BB-1..4 and D-5: all parameters are permanently frozen (`requires_grad=False`)
    and the wrapped backbone is locked in `eval()` mode even if `.train(True)` is called.
    All timm-private attributes (`_pos_embed`, `rope`, `norm_pre`, `patch_drop`, `blocks`, `norm`)
    are encapsulated strictly within this module.
    """

    def __init__(self, model_name: str, pretrained: bool = True) -> None:
        super().__init__()
        self._model_name = model_name
        self._license_id = backbone_license(model_name)
        self.model: nn.Module = timm.create_model(
            model_name,
            pretrained=pretrained,
            dynamic_img_size=True,
        )
        self._is_eva: bool = isinstance(self.model, Eva)
        self._patch_size: int = _extract_square_patch_size(self.model)
        self._n_blocks: int = len(self.model.blocks)
        self._n_special: int = int(getattr(self.model, "num_prefix_tokens", 1))
        self._embed_dim: int = int(self.model.embed_dim)

        # RoPE cache keyed by (grid_h, grid_w, device) so block() works both after embed()
        # and when resuming from a disk/memory prefix cache (R-TR-2).
        self._rope_cache: dict[tuple[int, int, torch.device], torch.Tensor] = {}
        self._last_rope: torch.Tensor | None = None
        self._last_grid_size: tuple[int, int] | None = None

        for param in self.model.parameters():
            param.requires_grad = False
        self.eval()

    def train(self, mode: bool = True) -> FrozenDINOBackbone:
        """Keep the frozen SSL backbone permanently in eval() mode (D-5)."""
        super().train(False)
        self.model.eval()
        return self

    @property
    def embed_dim(self) -> int:
        return self._embed_dim

    @property
    def patch_size(self) -> int:
        return self._patch_size

    @property
    def n_blocks(self) -> int:
        return self._n_blocks

    @property
    def n_special(self) -> int:
        return self._n_special

    @property
    def license_id(self) -> str:
        return self._license_id

    @property
    def model_name(self) -> str:
        return self._model_name

    def _get_rope(
        self,
        x: torch.Tensor,
        grid_size: tuple[int, int] | None = None,
    ) -> torch.Tensor | None:
        """Retrieve or compute rotary position embeddings for Eva/DINOv3 blocks."""
        if not self._is_eva:
            return None
        rope_mod = getattr(self.model, "rope", None)
        if rope_mod is None:
            return None

        num_patches = int(x.shape[1]) - self._n_special
        if num_patches <= 0:
            raise ValueError(
                f"Expected more than n_special={self._n_special} tokens, got sequence length {x.shape[1]}."
            )

        if grid_size is not None:
            gh, gw = int(grid_size[0]), int(grid_size[1])
            if gh * gw != num_patches:
                raise ValueError(
                    f"grid_size=({gh}, {gw}) does not match patch token count {num_patches}."
                )
        elif (
            self._last_grid_size is not None
            and self._last_grid_size[0] * self._last_grid_size[1] == num_patches
            and self._last_rope is not None
            and self._last_rope.device == x.device
        ):
            return self._last_rope
        else:
            side = math.isqrt(num_patches)
            if side * side != num_patches:
                raise ValueError(
                    f"Non-square patch token count {num_patches} requires an explicit grid_size=(gh, gw) "
                    "when calling block() without a preceding embed()."
                )
            gh, gw = side, side

        key = (gh, gw, x.device)
        cached = self._rope_cache.get(key)
        if cached is not None:
            return cached

        rope = rope_mod.get_embed(shape=(gh, gw))
        if rope.device != x.device:
            rope = rope.to(device=x.device)
        if not torch.compiler.is_compiling():
            self._rope_cache[key] = rope
        return rope

    def embed(self, img: torch.Tensor) -> torch.Tensor:
        """Run patch embedding, positional encoding, and pre-norm (R-BB-2).

        Args:
            img: Input image batch `[B, 3, H, W]` with H and W divisible by `patch_size`.
        Returns:
            Token sequence `[B, n_special + M, embed_dim]`.
        """
        x = self.model.patch_embed(img)
        if x.ndim == 4:
            gh, gw = int(x.shape[1]), int(x.shape[2])
        else:
            gh = int(img.shape[-2]) // self._patch_size
            gw = int(img.shape[-1]) // self._patch_size

        if self._is_eva:
            x, rot_pos_embed = self.model._pos_embed(x)
            x = self.model.norm_pre(x)
            if rot_pos_embed is not None and not torch.compiler.is_compiling():
                self._rope_cache[(gh, gw, rot_pos_embed.device)] = rot_pos_embed
            self._last_rope = rot_pos_embed
            self._last_grid_size = (gh, gw)
        else:
            x = self.model._pos_embed(x)
            patch_drop = getattr(self.model, "patch_drop", None)
            if patch_drop is not None:
                x = patch_drop(x)
            norm_pre = getattr(self.model, "norm_pre", None)
            if norm_pre is not None:
                x = norm_pre(x)
            self._last_rope = None
            self._last_grid_size = (gh, gw)

        return x

    def block(
        self,
        layer_idx: int,
        x: torch.Tensor,
        grid_size: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        """Execute transformer block `layer_idx`, forwarding RoPE internally when needed (R-BB-2)."""
        if layer_idx < 0 or layer_idx >= self._n_blocks:
            raise IndexError(f"layer_idx {layer_idx} out of range for backbone with {self._n_blocks} blocks.")
        blk = self.model.blocks[layer_idx]
        if self._is_eva:
            rope = self._get_rope(x, grid_size=grid_size)
            if rope is not None and getattr(self.model, "rope_mixed", False):
                rope = rope[layer_idx]
            return blk(x, rope=rope)
        return blk(x)

    def final_norm(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the backbone's post-transformer normalization layer (R-BB-2)."""
        return self.model.norm(x)

    def split(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Split `[B, n_special + M, D]` into `(special [B, n_special, D], patch [B, M, D])`."""
        return x[:, : self._n_special], x[:, self._n_special :]

    def join(self, special: torch.Tensor, patch: torch.Tensor) -> torch.Tensor:
        """Re-join special tokens and patch tokens along sequence dim 1."""
        return torch.cat((special, patch), dim=1)

    def forward_plain(self, img: torch.Tensor) -> torch.Tensor:
        """Run the frozen backbone end-to-end under `torch.no_grad()` and return patch tokens `[B, M, D]`."""
        with torch.no_grad():
            x = self.embed(img)
            for layer_idx in range(self._n_blocks):
                x = self.block(layer_idx, x)
            x = self.final_norm(x)
            _, patch = self.split(x)
            return patch

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        return self.forward_plain(img)


__all__ = [
    "LICENSE_DINOV2",
    "LICENSE_DINOV3",
    "LICENSE_UNKNOWN",
    "FrozenDINOBackbone",
    "backbone_license",
    "check_commercial_license",
]
