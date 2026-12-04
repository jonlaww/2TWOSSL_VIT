from __future__ import annotations

from twotower.model.adapter import GatedCrossAttention, concat_prior_kv, default_inject_layers
from twotower.model.backbone import (
    LICENSE_DINOV2,
    LICENSE_DINOV3,
    LICENSE_UNKNOWN,
    FrozenDINOBackbone,
    backbone_license,
    check_commercial_license,
)
from twotower.model.geometry import (
    FourierFeatures,
    LiveGeometryMLP,
    PriorGeometryMLP,
    build_live_geometry,
    build_prior_token_geometry,
)
from twotower.model.heads import ClassificationHead, compute_retrieval_scores
from twotower.model.refiner import (
    Stride1CNNRefiner,
    build_refiner_crop,
    sobel_gradient_magnitude,
)
from twotower.model.tower1 import (
    PriorFeatures,
    PriorKVProvider,
    encode_tower1_macro,
    encode_tower1_matched,
    prune_macro_tokens,
)
from twotower.model.tower2 import extract_prefix, tower2_forward
from twotower.model.twotower import (
    PrefixCache,
    TwoTowerModel,
    combined_loss,
    focal_bce_with_soft_targets,
    make_cosine_warmup_scheduler,
    refiner_bce_dice_loss,
)

__all__ = [
    "LICENSE_DINOV2",
    "LICENSE_DINOV3",
    "LICENSE_UNKNOWN",
    "ClassificationHead",
    "FourierFeatures",
    "FrozenDINOBackbone",
    "GatedCrossAttention",
    "LiveGeometryMLP",
    "PrefixCache",
    "PriorFeatures",
    "PriorGeometryMLP",
    "PriorKVProvider",
    "Stride1CNNRefiner",
    "TwoTowerModel",
    "backbone_license",
    "build_live_geometry",
    "build_prior_token_geometry",
    "build_refiner_crop",
    "check_commercial_license",
    "combined_loss",
    "compute_retrieval_scores",
    "concat_prior_kv",
    "default_inject_layers",
    "encode_tower1_macro",
    "encode_tower1_matched",
    "extract_prefix",
    "focal_bce_with_soft_targets",
    "make_cosine_warmup_scheduler",
    "prune_macro_tokens",
    "refiner_bce_dice_loss",
    "sobel_gradient_magnitude",
    "tower2_forward",
]
