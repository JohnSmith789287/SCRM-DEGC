"""Unified multi-class industrial anomaly detection via CRRE, SCRM, and DEGC."""

from .backbone import FrozenBackboneExtractor, build_frozen_backbone
from .crre import (
    BaseDiscriminator,
    FeatureAdapter,
    compute_class_references,
    distance_guided_synthesis,
    dual_branch_bce_loss,
    patch_scores_to_anomaly_maps,
    pointwise_match,
    route_class,
)
from .degc import DEGC
from .model import SCRMDEGCModel, VARIANTS, load_checkpoint, save_checkpoint
from .scrm import EIGHT_NEIGHBOR_OFFSETS, SCRMMatcher

__all__ = [
    "BaseDiscriminator",
    "DEGC",
    "EIGHT_NEIGHBOR_OFFSETS",
    "FeatureAdapter",
    "FrozenBackboneExtractor",
    "SCRMDEGCModel",
    "SCRMMatcher",
    "VARIANTS",
    "build_frozen_backbone",
    "compute_class_references",
    "distance_guided_synthesis",
    "dual_branch_bce_loss",
    "load_checkpoint",
    "patch_scores_to_anomaly_maps",
    "pointwise_match",
    "route_class",
    "save_checkpoint",
]
