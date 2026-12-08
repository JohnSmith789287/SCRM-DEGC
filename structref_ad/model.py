"""Unified StructRef-AD multi-class anomaly detection model (SimpleNet -> SEB -> SCRM -> DEGC)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
from torch import Tensor, nn

from .degc import DEGC, GATE_MODES, normalize_gate_mode
from .scrm import EdgePCASCRMMatcher
from .seb import (
    BaseDiscriminator,
    ResidualFeatureAdapter,
    StructuralExemplarBank,
    pointwise_exemplar_match,
)

VARIANTS = ("simplenet", "seb", "seb_degc", "seb_scrm", "full")


class StructRefADModel(nn.Module):
    """Unified multi-class anomaly detector supporting SimpleNet baseline and all SEB/SCRM/DEGC ablations."""

    def __init__(
        self,
        variant: str = "full",
        feature_dim: int = 1536,
        hidden_dim: int = 64,
        gate_hidden_dim: int = 32,
        num_experts: int = 2,
        gate_mode: str = "reference",
        gate_bound: float = 2.0,
        residual_adapter: bool = True,
        multi_grid: bool = True,
    ) -> None:
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant {variant!r}; expected one of {VARIANTS}")
        gate_mode = normalize_gate_mode(gate_mode)

        self.variant = str(variant)
        self.feature_dim = int(feature_dim)
        self.hidden_dim = int(hidden_dim)
        self.gate_hidden_dim = int(gate_hidden_dim)
        self.num_experts = int(num_experts)
        self.gate_mode = str(gate_mode)
        self.gate_bound = float(gate_bound)
        self.use_exemplars = self.variant != "simplenet"
        self.use_scrm = self.variant in ("seb_scrm", "full")
        self.use_degc = self.variant in ("seb_degc", "full")
        self.residual_adapter = bool(residual_adapter) if self.use_exemplars else False
        self.multi_grid = bool(multi_grid)

        self.adapter = ResidualFeatureAdapter(self.feature_dim, residual=self.residual_adapter)
        disc_in_dim = self.feature_dim * 2 if self.use_exemplars else self.feature_dim
        self.discriminator = BaseDiscriminator(in_dim=disc_in_dim, n_layers=3)

        if self.use_degc:
            self.degc: Optional[DEGC] = DEGC(
                feature_dim=self.feature_dim,
                hidden_dim=self.hidden_dim,
                gate_hidden_dim=self.gate_hidden_dim,
                num_experts=self.num_experts,
                gate_mode=self.gate_mode,
                gate_bound=self.gate_bound,
            )
        else:
            self.degc = None

        self.bank: Optional[StructuralExemplarBank] = None
        self.matcher: Optional[EdgePCASCRMMatcher] = None
        self._adapted_exemplars_cache: Optional[Tensor] = None

    @classmethod
    def from_variant(
        cls,
        variant: str = "full",
        feature_dim: int = 1536,
        hidden_dim: int = 64,
        gate_hidden_dim: int = 32,
        num_experts: int = 2,
        gate_mode: str = "reference",
        gate_bound: float = 2.0,
        residual_adapter: bool = True,
        multi_grid: bool = True,
    ) -> "StructRefADModel":
        return cls(
            variant=variant,
            feature_dim=feature_dim,
            hidden_dim=hidden_dim,
            gate_hidden_dim=gate_hidden_dim,
            num_experts=num_experts,
            gate_mode=gate_mode,
            gate_bound=gate_bound,
            residual_adapter=residual_adapter,
            multi_grid=multi_grid,
        )

    def set_bank(
        self,
        bank: Optional[StructuralExemplarBank],
        matcher: Optional[EdgePCASCRMMatcher] = None,
    ) -> None:
        self.bank = bank
        self.matcher = matcher
        self._adapted_exemplars_cache = None

    @torch.no_grad()
    def build_adapted_exemplar_cache(self) -> None:
        """Pre-compute A_theta(P) once before eval/deployment so inference needs only one adapter pass."""
        if self.bank is None:
            self._adapted_exemplars_cache = None
            return
        self._adapted_exemplars_cache = self.adapt(self.bank.exemplars).detach()

    def clear_adapted_exemplar_cache(self) -> None:
        self._adapted_exemplars_cache = None

    def adapt(self, raw_features: Tensor) -> Tensor:
        return self.adapter(raw_features.reshape(-1, raw_features.shape[-1])).reshape(raw_features.shape)

    @torch.no_grad()
    def match_exemplar(
        self,
        raw_features: Tensor,
        class_ids: Optional[Tensor] = None,
        sample_ids: Optional[Tensor] = None,
        collect_stats: bool = False,
        return_details: bool = False,
    ) -> Dict[str, Any]:
        """Route to class pose prototypes and match (slot_id, patch_pos) per patch in frozen backbone space."""
        if not self.use_exemplars:
            return {
                "slot_ids": None,
                "pred_class_ids": None,
                "positions": None,
                "edge_energy": None,
                "stats": None,
                "details": None,
            }
        if self.bank is None:
            raise RuntimeError("StructuralExemplarBank has not been initialized")

        cand_slots, pred_class_ids = self.bank.route(
            raw_features, class_ids=class_ids, sample_ids=sample_ids, multi_grid=self.multi_grid
        )
        stats = None
        details = None

        if self.use_scrm:
            if self.matcher is None:
                raise RuntimeError("EdgePCASCRMMatcher has not been initialized for SCRM variant")
            if return_details:
                chosen_slots, positions, edge_energy, stats, details = self.matcher.match(
                    raw_features, cand_slots, return_details=True, collect_stats=collect_stats
                )
            else:
                chosen_slots, positions, edge_energy, stats = self.matcher.match(
                    raw_features, cand_slots, return_details=False, collect_stats=collect_stats
                )
        else:
            chosen_slots, positions = pointwise_exemplar_match(raw_features, self.bank.exemplars, cand_slots)
            edge_energy = (
                self.matcher.gather_patch_edge_energy(chosen_slots, positions)
                if self.matcher is not None
                else None
            )

        return {
            "slot_ids": chosen_slots,
            "pred_class_ids": pred_class_ids,
            "positions": positions,
            "edge_energy": edge_energy,
            "stats": stats,
            "details": details,
        }

    def gather_adapted_reference(self, slot_ids: Tensor, positions: Tensor) -> Tensor:
        """Return detached adapted reference c_i = stopgrad(A_theta(P_{slot, pos})) [B, L, D]."""
        if self.bank is None:
            raise RuntimeError("StructuralExemplarBank has not been initialized")
        idx_slots = slot_ids[:, None] if slot_ids.ndim == 1 else slot_ids
        if (not self.training) and (self._adapted_exemplars_cache is not None):
            return self._adapted_exemplars_cache[idx_slots, positions].detach()
        raw_ref = self.bank.exemplars[idx_slots, positions]
        with torch.no_grad():
            return self.adapt(raw_ref).detach()

    def logits_with_details(
        self,
        z: Tensor,
        reference: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Optional[Dict[str, Tensor]]]:
        if not self.use_exemplars:
            base_logits = self.discriminator.forward_logits(z.reshape(-1, z.shape[-1])).reshape(z.shape[:2])
            return base_logits, None
        if reference is None:
            raise ValueError("Adapted reference tensor is required for exemplar-based variants")

        concat = torch.cat([z, z - reference], dim=-1)
        base_logits = self.discriminator.forward_logits(concat.reshape(-1, concat.shape[-1])).reshape(z.shape[:2])
        degc_out = None
        if self.degc is not None:
            degc_out = self.degc(z, reference)
            base_logits = base_logits + degc_out["delta"]
        return base_logits, degc_out

    def logits(self, z: Tensor, reference: Optional[Tensor] = None) -> Tensor:
        out, _ = self.logits_with_details(z, reference)
        return out

    def forward(self, z: Tensor, reference: Optional[Tensor] = None) -> Tensor:
        return torch.sigmoid(self.logits(z, reference))

    @torch.no_grad()
    def predict_raw(self, raw_features: Tensor) -> Tuple[Tensor, Optional[Tensor]]:
        """End-to-end single-pass inference from frozen backbone features [B, L, D]."""
        z = self.adapt(raw_features)
        if not self.use_exemplars:
            return self.forward(z, None), None
        match_out = self.match_exemplar(raw_features, class_ids=None, sample_ids=None, collect_stats=False)
        reference = self.gather_adapted_reference(match_out["slot_ids"], match_out["positions"])
        return self.forward(z, reference), match_out["pred_class_ids"]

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
    model: StructRefADModel,
    class_order: Sequence[str],
    epoch: int,
    config: Dict[str, Any],
) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "variant": model.variant,
        "feature_dim": model.feature_dim,
        "hidden_dim": model.hidden_dim,
        "gate_hidden_dim": model.gate_hidden_dim,
        "num_experts": model.num_experts,
        "gate_mode": model.gate_mode,
        "gate_bound": model.gate_bound,
        "residual_adapter": model.residual_adapter,
        "multi_grid": model.multi_grid,
        "class_order": list(class_order),
        "epoch": int(epoch),
        "config": dict(config),
        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "bank_state": None if model.bank is None else model.bank.state_dict(),
        "scrm_state": None if model.matcher is None else model.matcher.state_dict(),
    }
    tmp = out.with_suffix(out.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(out)


def load_checkpoint(
    path: str | Path,
    device: torch.device | str = "cpu",
    use_edge_cache: bool = True,
) -> Tuple[StructRefADModel, Dict[str, Any]]:
    device = torch.device(device)
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    model = StructRefADModel(
        variant=str(payload["variant"]),
        feature_dim=int(payload["feature_dim"]),
        hidden_dim=int(payload["hidden_dim"]),
        gate_hidden_dim=int(payload.get("gate_hidden_dim", 32)),
        num_experts=int(payload.get("num_experts", 2)),
        gate_mode=str(payload.get("gate_mode", "reference")),
        gate_bound=float(payload.get("gate_bound", 2.0)),
        residual_adapter=bool(payload.get("residual_adapter", True)),
        multi_grid=bool(payload.get("multi_grid", True)),
    ).to(device)
    model.load_state_dict(payload["model_state"], strict=True)

    bank = None
    matcher = None
    if payload.get("bank_state") is not None:
        bank = StructuralExemplarBank.from_state_dict(payload["bank_state"], device=device)
        if payload.get("scrm_state") is not None:
            matcher = EdgePCASCRMMatcher.from_state_dict(
                payload["scrm_state"],
                exemplars=bank.exemplars,
                use_edge_cache=use_edge_cache and model.use_scrm,
            )
    model.set_bank(bank, matcher)
    model.eval()
    model.build_adapted_exemplar_cache()
    return model, payload
