"""StructRef-AD: Multi-pose reference matching and gated scoring for industrial visual inspection."""
from .backbone import FrozenBackboneExtractor, build_frozen_backbone
from .degc import DEGC, GATE_MODES, normalize_gate_mode
from .model import (
    VARIANTS,
    StructRefADModel,
    load_checkpoint,
    save_checkpoint,
)
from .scrm import EIGHT_NEIGHBOR_OFFSETS, EdgePCASCRMMatcher, validate_scrm_parameters
from .seb import (
    BaseDiscriminator,
    ResidualFeatureAdapter,
    StructuralExemplarBank,
    compute_global_descriptor,
    dual_branch_bce_loss,
    patch_scores_to_anomaly_maps,
    select_class_medoids,
    select_class_pose_clusters,
    synthesize_anomalies,
)

__all__ = [
    "BaseDiscriminator",
    "DEGC",
    "EIGHT_NEIGHBOR_OFFSETS",
    "EdgePCASCRMMatcher",
    "FrozenBackboneExtractor",
    "GATE_MODES",
    "ResidualFeatureAdapter",
    "StructRefADModel",
    "StructuralExemplarBank",
    "VARIANTS",
    "build_frozen_backbone",
    "compute_global_descriptor",
    "dual_branch_bce_loss",
    "load_checkpoint",
    "normalize_gate_mode",
    "patch_scores_to_anomaly_maps",
    "save_checkpoint",
    "select_class_medoids",
    "select_class_pose_clusters",
    "synthesize_anomalies",
    "validate_scrm_parameters",
]
