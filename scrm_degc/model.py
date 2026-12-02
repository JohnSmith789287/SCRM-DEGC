"""Unified multi-class anomaly detection model (CRRE + SCRM + DEGC)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
from torch import Tensor, nn

from .crre import BaseDiscriminator, FeatureAdapter, pointwise_match, route_class
from .degc import DEGC
from .scrm import SCRMMatcher

VARIANTS = ("crre", "crre_degc", "crre_scrm", "full")


class SCRMDEGCModel(nn.Module):
    """Unified multi-class anomaly detector supporting all ablation variants."""

    def __init__(
        self,
        feature_dim: int = 1536,
        hidden_dim: int = 64,
        num_experts: int = 2,
        use_degc: bool = True,
        degc_init_seed: int = 20261020,
    ) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_experts = int(num_experts)
        self.use_degc = bool(use_degc)

        self.adapter = FeatureAdapter(self.feature_dim)
        self.discriminator = BaseDiscriminator(self.feature_dim, n_layers=3)
        if self.use_degc:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(degc_init_seed)
                self.degc: Optional[DEGC] = DEGC(self.feature_dim, self.hidden_dim, self.num_experts)
        else:
            self.degc = None

        self.references: Optional[Tensor] = None
        self.matcher: Optional[SCRMMatcher] = None

    @classmethod
    def from_variant(
        cls,
        variant: str = "full",
        feature_dim: int = 1536,
        hidden_dim: int = 64,
    ) -> "SCRMDEGCModel":
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant {variant!r}; expected one of {VARIANTS}")
        return cls(
            feature_dim=feature_dim,
            hidden_dim=hidden_dim,
            use_degc=variant in ("crre_degc", "full"),
        )

    def set_references(self, references: Tensor, matcher: Optional[SCRMMatcher] = None) -> None:
        self.references = references.detach()
        self.matcher = matcher

    def adapt(self, raw_features: Tensor) -> Tensor:
        return self.adapter(raw_features.reshape(-1, raw_features.shape[-1])).reshape(raw_features.shape)

    def match_reference(
        self,
        z: Tensor,
        class_ids: Optional[Tensor] = None,
        collect_stats: bool = False,
    ) -> Tuple[Tensor, Tensor, Optional[Dict[str, Any]]]:
        if self.references is None:
            raise RuntimeError("Class references have not been initialized")
        if self.matcher is not None:
            matched, ids, stats = self.matcher.match(z, class_ids=class_ids, collect_stats=collect_stats)
            return matched, ids, stats
        ids = route_class(z, self.references) if class_ids is None else class_ids
        matched = pointwise_match(z, self.references, ids)
        return matched, ids, None

    def logits(self, z: Tensor, reference: Tensor) -> Tensor:
        concat = torch.cat([z, z - reference], dim=-1)
        base_logits = self.discriminator.forward_logits(concat.reshape(-1, concat.shape[-1])).reshape(z.shape[:2])
        if self.degc is not None:
            base_logits = base_logits + self.degc(z, reference)["delta"]
        return base_logits

    def forward(self, z: Tensor, reference: Tensor) -> Tensor:
        return torch.sigmoid(self.logits(z, reference))

    @torch.no_grad()
    def predict_raw(self, raw_features: Tensor) -> Tuple[Tensor, Tensor]:
        """Run end-to-end inference from frozen backbone patch features [B, L, D]."""
        z = self.adapt(raw_features)
        reference, class_ids, _ = self.match_reference(z, class_ids=None, collect_stats=False)
        return self.forward(z, reference), class_ids

    def make_optimizers(
        self,
        adapter_lr: float = 1e-4,
        adapter_wd: float = 0.01,
        head_lr: float = 2e-4,
        head_wd: float = 1e-5,
    ) -> Tuple[torch.optim.Optimizer, torch.optim.Optimizer]:
        head_params = list(self.discriminator.parameters())
        if self.degc is not None:
            head_params += list(self.degc.parameters())
        opt_adapter = torch.optim.AdamW(self.adapter.parameters(), lr=adapter_lr, weight_decay=adapter_wd)
        opt_head = torch.optim.AdamW(head_params, lr=head_lr, weight_decay=head_wd)
        return opt_adapter, opt_head


def save_checkpoint(
    path: str | Path,
    model: SCRMDEGCModel,
    class_order: Sequence[str],
    variant: str,
    epoch: int,
    config: Dict[str, Any],
) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "variant": variant,
        "feature_dim": model.feature_dim,
        "hidden_dim": model.hidden_dim,
        "num_experts": model.num_experts,
        "use_degc": model.use_degc,
        "class_order": list(class_order),
        "epoch": int(epoch),
        "config": dict(config),
        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "references": None if model.references is None else model.references.detach().cpu(),
        "scrm_state": None if model.matcher is None else model.matcher.state_dict(),
    }
    tmp = out.with_suffix(out.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(out)


def load_checkpoint(
    path: str | Path,
    device: torch.device | str = "cpu",
    use_edge_cache: bool = True,
) -> Tuple[SCRMDEGCModel, Dict[str, Any]]:
    device = torch.device(device)
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    model = SCRMDEGCModel(
        feature_dim=int(payload["feature_dim"]),
        hidden_dim=int(payload["hidden_dim"]),
        num_experts=int(payload.get("num_experts", 2)),
        use_degc=bool(payload["use_degc"]),
    ).to(device)
    model.load_state_dict(payload["model_state"], strict=True)
    references = payload["references"].to(device) if payload.get("references") is not None else None
    matcher = None
    if payload.get("scrm_state") is not None and references is not None:
        matcher = SCRMMatcher.from_state_dict(
            payload["scrm_state"], references=references, use_edge_cache=use_edge_cache
        )
    if references is not None:
        model.set_references(references, matcher)
    model.eval()
    return model, payload
