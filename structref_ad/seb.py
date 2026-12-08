"""Structural Exemplar Bank (SEB), residual adapter, feature synthesis, and anomaly readout.

Implements deterministic cosine k-medoids exemplar selection in 3,072-D [GAP, GMP]
descriptor space, batch-independent test routing with training leave-one-out self-exclusion,
an identity-anchored residual feature adapter, a three-layer base discriminator, isotropic
Gaussian anomaly synthesis, and Gaussian-smoothed pixel/image anomaly map readout.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter
import torch
from torch import Tensor, nn
from torch.nn import functional as F

SYNTHESIS_MODES = ("isotropic", "edge_adaptive")


def _init_xavier_normal(module: nn.Module) -> None:
    if isinstance(module, (nn.Linear, nn.Conv2d)):
        nn.init.xavier_normal_(module.weight)


class ResidualFeatureAdapter(nn.Module):
    """Identity-anchored linear feature adapter: A_theta(f) = f + W_a f.

    Regularizing W_a with weight decay pulls the adapter toward Identity rather
    than zero, preventing scale collapse when both query and prototype patches
    are mapped through the live adapter.
    """

    def __init__(self, feature_dim: int = 1536, residual: bool = True) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.residual = bool(residual)
        self.fc = nn.Linear(self.feature_dim, self.feature_dim, bias=not self.residual)
        if self.residual:
            nn.init.zeros_(self.fc.weight)
        else:
            nn.init.xavier_normal_(self.fc.weight)

    def forward(self, x: Tensor) -> Tensor:
        if self.residual:
            return x + self.fc(x)
        return self.fc(x)


class BaseDiscriminator(nn.Module):
    """Shared discriminator MLP mapping [z, r] (2d) or z (d for SimpleNet) to anomaly logits."""

    def __init__(self, in_dim: int = 3072, n_layers: int = 3) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        hidden = self.in_dim
        self.body = nn.Sequential()
        for idx in range(n_layers - 1):
            cur_in = self.in_dim if idx == 0 else hidden
            hidden = max(hidden // 2, 128)
            self.body.add_module(
                f"block{idx + 1}",
                nn.Sequential(
                    nn.Linear(cur_in, hidden),
                    nn.BatchNorm1d(hidden),
                    nn.LeakyReLU(0.2),
                ),
            )
        self.tail = nn.Sequential(nn.Linear(hidden, 1, bias=False), nn.Sigmoid())
        self.apply(_init_xavier_normal)

    def forward_logits(self, x: Tensor) -> Tensor:
        return self.tail[0](self.body(x))

    def forward(self, x: Tensor) -> Tensor:
        return self.tail(self.body(x))


def compute_global_descriptor(raw_features: Tensor) -> Tensor:
    """Layout-robust 2D global descriptor [norm(GAP(F)), norm(GMP(F))] -> L2-normalized [B, 2D]."""
    if raw_features.ndim != 3 or raw_features.shape[0] == 0 or raw_features.shape[1] == 0:
        raise ValueError("Expected non-empty [B, L, D] raw backbone patch features")
    if not torch.isfinite(raw_features).all():
        raise FloatingPointError("Non-finite backbone features in global descriptor")
    g_avg = F.normalize(raw_features.mean(dim=1), dim=-1)
    g_max = F.normalize(raw_features.amax(dim=1), dim=-1)
    return F.normalize(torch.cat([g_avg, g_max], dim=-1), dim=-1)


@torch.no_grad()
def select_class_pose_clusters(
    descriptors: Tensor,
    num_exemplars: int = 4,
    cluster_topk: int = 1,
    max_iters: int = 5,
) -> Tuple[List[int], List[List[int]]]:
    """Deterministically partition a class into R cosine k-Medoids pose clusters.

    For each pose cluster r, returns:
      - medoid index (representative pose center)
      - up to `cluster_topk` closest normal training sample indices within that
        pose cluster (used to form a pose-aligned denoised structural prototype;
        cluster_topk=1 recovers raw single-image exemplars).
    """
    n_samples = len(descriptors)
    if n_samples == 0:
        raise ValueError("Cannot select exemplars from an empty class")
    k = min(int(num_exemplars), n_samples)
    if k < 1:
        raise ValueError(f"num_exemplars must be >= 1, got {num_exemplars}")
    m = int(cluster_topk)
    if m < 1:
        raise ValueError(f"cluster_topk must be >= 1, got {cluster_topk}")

    desc64 = F.normalize(descriptors.detach().to(dtype=torch.float64, device="cpu"), dim=-1)
    sim_matrix = desc64 @ desc64.T  # [N, N]

    first = int(sim_matrix.mean(dim=1).argmax().item())
    chosen = [first]
    if k > 1:
        max_sim_to_chosen = sim_matrix[:, first].clone()
        for _ in range(1, k):
            max_sim_to_chosen[chosen] = float("inf")
            nxt = int(max_sim_to_chosen.argmin().item())
            chosen.append(nxt)
            max_sim_to_chosen = torch.maximum(max_sim_to_chosen, sim_matrix[:, nxt])

        for _ in range(max_iters):
            assign = sim_matrix[:, chosen].argmax(dim=1)  # [N]
            new_chosen: List[Optional[int]] = [None] * k
            used: set[int] = set()
            for cluster_id in range(k):
                members = torch.nonzero(assign == cluster_id, as_tuple=False).reshape(-1)
                if len(members) == 0:
                    continue
                sub_sim = sim_matrix.index_select(0, members).index_select(1, members)
                order = torch.argsort(sub_sim.mean(dim=1), descending=True, stable=True)
                for idx in order.tolist():
                    candidate = int(members[idx].item())
                    if candidate not in used:
                        new_chosen[cluster_id] = candidate
                        used.add(candidate)
                        break

            for cluster_id in range(k):
                if new_chosen[cluster_id] is not None:
                    continue
                if chosen[cluster_id] not in used:
                    new_chosen[cluster_id] = chosen[cluster_id]
                    used.add(chosen[cluster_id])
                else:
                    selected_now = [c for c in new_chosen if c is not None]
                    max_sim = sim_matrix[:, selected_now].amax(dim=1)
                    for u in used:
                        max_sim[u] = float("inf")
                    fallback = int(max_sim.argmin().item())
                    new_chosen[cluster_id] = fallback
                    used.add(fallback)

            finalized = [int(c) for c in new_chosen if c is not None]
            if finalized == chosen:
                break
            chosen = finalized

    # Gather up to `cluster_topk` nearest aligned members inside each final pose cluster
    assign = sim_matrix[:, chosen].argmax(dim=1)
    cluster_members: List[List[int]] = []
    for cluster_id, medoid in enumerate(chosen):
        if m == 1:
            cluster_members.append([medoid])
            continue
        members = torch.nonzero(assign == cluster_id, as_tuple=False).reshape(-1)
        if len(members) == 0:
            cluster_members.append([medoid])
            continue
        sims_to_medoid = sim_matrix[members, medoid]
        order = torch.argsort(sims_to_medoid, descending=True, stable=True)
        top_members = [int(members[idx].item()) for idx in order[:m].tolist()]
        if medoid not in top_members:
            top_members = [medoid] + top_members[: max(0, m - 1)]
        cluster_members.append(top_members)

    return chosen, cluster_members


def select_class_medoids(
    descriptors: Tensor,
    num_exemplars: int = 4,
    max_iters: int = 5,
) -> List[int]:
    """Backward-compatible wrapper returning medoid indices only."""
    medoids, _ = select_class_pose_clusters(
        descriptors, num_exemplars=num_exemplars, cluster_topk=1, max_iters=max_iters
    )
    return medoids


class StructuralExemplarBank:
    """Bank of pose-cluster denoised normal structural prototypes in frozen backbone space.

    Stores:
      - exemplars: [S, L, D] frozen backbone patch grids (single real exemplars if cluster_topk=1,
        or pose-cluster top-m denoised prototypes if cluster_topk>1)
      - descriptors: [S, 2D] L2-normalized [GAP, GMP] descriptors for compact class & pose routing
      - slot_class_ids: [S] class index of each prototype slot
      - slot_sample_ids: [S] medoid training sample ID (-1 when denoised across multiple samples)
      - cluster_topk: number of pose-aligned members averaged per slot
    """

    def __init__(
        self,
        exemplars: Tensor,
        descriptors: Tensor,
        slot_class_ids: Tensor,
        slot_sample_ids: Tensor,
        num_classes: int,
        exemplars_per_class: int,
        cluster_topk: int = 1,
    ) -> None:
        if exemplars.ndim != 3:
            raise ValueError("Expected exemplars [S, L, D]")
        if descriptors.ndim != 2 or len(descriptors) != len(exemplars):
            raise ValueError("Expected descriptors [S, 2D] matching exemplar slot count")
        if not torch.isfinite(exemplars).all() or not torch.isfinite(descriptors).all():
            raise ValueError("Exemplars and descriptors must be finite")

        self.exemplars = exemplars.detach()
        self.descriptors = F.normalize(descriptors.detach(), dim=-1)
        self.slot_class_ids = slot_class_ids.detach().long()
        self.slot_sample_ids = slot_sample_ids.detach().long()
        self.num_classes = int(num_classes)
        self.exemplars_per_class = int(exemplars_per_class)
        self.cluster_topk = int(cluster_topk)

        device = self.slot_class_ids.device
        class_range = torch.arange(self.num_classes, device=device)[:, None]
        self._class_slot_mask = class_range == self.slot_class_ids[None, :]  # [C, S]

        # Build dense [C, R_max] slot table for fast vectorized cross-pose multi-grid lookup
        slots_per_class: List[List[int]] = []
        max_r = 1
        for c in range(self.num_classes):
            c_slots = torch.nonzero(self.slot_class_ids == c, as_tuple=False).reshape(-1).tolist()
            if not c_slots:
                raise ValueError(f"Class {c} has zero exemplar slots in StructuralExemplarBank")
            slots_per_class.append(c_slots)
            max_r = max(max_r, len(c_slots))

        padded_slots = [s + [s[0]] * (max_r - len(s)) for s in slots_per_class]
        self._class_slot_table = torch.tensor(padded_slots, dtype=torch.long, device=device)  # [C, R_max]

    @property
    def num_slots(self) -> int:
        return int(self.exemplars.shape[0])

    @property
    def slots_per_class(self) -> int:
        return int(self._class_slot_table.shape[1])

    @property
    def device(self) -> torch.device:
        return self.exemplars.device

    def to(self, device: torch.device | str) -> "StructuralExemplarBank":
        device = torch.device(device)
        return StructuralExemplarBank(
            exemplars=self.exemplars.to(device),
            descriptors=self.descriptors.to(device),
            slot_class_ids=self.slot_class_ids.to(device),
            slot_sample_ids=self.slot_sample_ids.to(device),
            num_classes=self.num_classes,
            exemplars_per_class=self.exemplars_per_class,
            cluster_topk=self.cluster_topk,
        )

    def memory_bytes(self) -> int:
        return sum(
            t.numel() * t.element_size()
            for t in (self.exemplars, self.descriptors, self.slot_class_ids, self.slot_sample_ids)
        )

    @torch.no_grad()
    def route(
        self,
        raw_features: Tensor,
        class_ids: Optional[Tensor] = None,
        sample_ids: Optional[Tensor] = None,
        multi_grid: bool = True,
    ) -> Tuple[Tensor, Tensor]:
        """Route each image independently to either all R class pose grids [B, R] or 1 best pose slot [B].

        At inference (class_ids is None):
          Predicts class via highest-similarity pose prototype across all classes.
        During training (class_ids provided):
          Uses known class_ids. When cluster_topk == 1 (raw single-image exemplars), excludes exact
          self slot whenever a class has >= 2 slots; when cluster_topk > 1, denoised prototypes
          average multiple samples so all R poses remain available without self-copy leakage.

        Returns:
            candidate_slots: [B, R] if multi_grid else [B]
            pred_class_ids: [B] predicted (or ground-truth during training) class IDs
        """
        query_desc = compute_global_descriptor(raw_features)  # [B, 2D]
        sim = query_desc @ self.descriptors.T  # [B, S]

        if class_ids is not None:
            pred_class_ids = class_ids.long()
            valid = self._class_slot_mask[pred_class_ids].clone()  # [B, S]
            if sample_ids is not None and self.cluster_topk == 1:
                is_self = self.slot_sample_ids[None, :] == sample_ids[:, None]
                non_self_valid = valid & (~is_self)
                has_non_self = non_self_valid.any(dim=1, keepdim=True)
                valid = torch.where(has_non_self, non_self_valid, valid)
            sim = sim.masked_fill(~valid, -float("inf"))
            best_slot = sim.argmax(dim=1)
        else:
            best_slot = sim.argmax(dim=1)
            pred_class_ids = self.slot_class_ids[best_slot]

        if not multi_grid:
            return best_slot, pred_class_ids

        # Return all R pose prototype slots for the routed class [B, R]
        cand_slots = self._class_slot_table[pred_class_ids].clone()  # [B, R]
        if class_ids is not None and sample_ids is not None and self.cluster_topk == 1 and cand_slots.shape[1] > 1:
            # Replace exact self slot with best non-self slot so single-image LOO remains exact
            is_self_slot = self.slot_sample_ids[cand_slots] == sample_ids[:, None]
            cand_slots = torch.where(is_self_slot, best_slot[:, None], cand_slots)
        return cand_slots, pred_class_ids

    def state_dict(self) -> Dict[str, object]:
        return {
            "exemplars": self.exemplars.detach().cpu(),
            "descriptors": self.descriptors.detach().cpu(),
            "slot_class_ids": self.slot_class_ids.detach().cpu(),
            "slot_sample_ids": self.slot_sample_ids.detach().cpu(),
            "num_classes": self.num_classes,
            "exemplars_per_class": self.exemplars_per_class,
            "cluster_topk": self.cluster_topk,
        }

    @classmethod
    def from_state_dict(
        cls,
        state: Dict[str, object],
        device: torch.device | str = "cpu",
    ) -> "StructuralExemplarBank":
        device = torch.device(device)
        return cls(
            exemplars=state["exemplars"].to(device),  # type: ignore[union-attr]
            descriptors=state["descriptors"].to(device),  # type: ignore[union-attr]
            slot_class_ids=state["slot_class_ids"].to(device),  # type: ignore[union-attr]
            slot_sample_ids=state["slot_sample_ids"].to(device),  # type: ignore[union-attr]
            num_classes=int(state["num_classes"]),  # type: ignore[arg-type]
            exemplars_per_class=int(state["exemplars_per_class"]),  # type: ignore[arg-type]
            cluster_topk=int(state.get("cluster_topk", 1)),  # type: ignore[arg-type]
        )


def pointwise_exemplar_match(
    raw_features: Tensor,
    exemplars: Tensor,
    candidate_slots: Tensor,
) -> Tuple[Tensor, Tensor]:
    """Point-wise cosine nearest-neighbor patch lookup across 1 slot [B] or R pose grids [B, R].

    Returns:
        chosen_slots: [B, L] global bank slot index for each query patch
        chosen_positions: [B, L] spatial patch index in [0, L) within that slot
    """
    batch, tokens, dim = raw_features.shape
    if candidate_slots.ndim == 1:
        slots_2d = candidate_slots[:, None]
    elif candidate_slots.ndim == 2:
        slots_2d = candidate_slots
    else:
        raise ValueError("candidate_slots must have shape [B] or [B, R]")

    num_r = slots_2d.shape[1]
    bank = exemplars.detach()[slots_2d].reshape(batch, num_r * tokens, dim)  # [B, R*L, D]
    sim = torch.bmm(F.normalize(raw_features, dim=2), F.normalize(bank, dim=2).transpose(1, 2))  # [B, L, R*L]
    flat_idx = sim.argmax(dim=2)  # [B, L]
    local_r = flat_idx // tokens
    chosen_pos = flat_idx % tokens
    chosen_slots = slots_2d.gather(1, local_r)  # [B, L]
    return chosen_slots, chosen_pos


def synthesize_anomalies(
    z: Tensor,
    raw_noise: Tensor,
    mode: str = "isotropic",
    edge_energy: Optional[Tensor] = None,
    gamma: float = 0.25,
    scale_min: float = 0.7,
    scale_max: float = 1.5,
    epsilon: float = 1e-8,
) -> Tensor:
    """Feature-space anomaly synthesis.

    Modes:
      - 'isotropic': SimpleNet-native additive Gaussian perturbation z + eps.
      - 'edge_adaptive': Scales Gaussian noise gently using SCRM's pre-cached
        8-neighbor structural reference edge energy so smooth surfaces receive
        high-sensitivity perturbations while sharp structural contours receive
        wider perturbations to suppress contour false-positive halos.
    """
    if mode not in SYNTHESIS_MODES:
        raise ValueError(f"Unsupported synthesis mode {mode!r}; expected one of {SYNTHESIS_MODES}")
    if z.shape != raw_noise.shape:
        raise ValueError("z and raw_noise must share [B, L, D] shape")

    if mode == "isotropic":
        synthetic = z + raw_noise.detach()
    else:
        if edge_energy is None:
            raise ValueError("edge_energy [B, L] is required for 'edge_adaptive' synthesis")
        if edge_energy.shape != z.shape[:2]:
            raise ValueError("edge_energy shape must match z.shape[:2]")
        e = edge_energy.detach().clamp_min(0.0)
        mean_e = e.mean().clamp_min(epsilon)
        scale = ((e + epsilon) / (mean_e + epsilon)).pow(gamma).clamp(min=scale_min, max=scale_max)
        synthetic = z + (scale.unsqueeze(-1) * raw_noise).detach()

    if not torch.isfinite(synthetic).all():
        raise FloatingPointError("Non-finite synthetic features")
    return synthetic


def dual_branch_bce_loss(probabilities: Tensor, num_normal: int) -> Tensor:
    """Sum of normal (target 0) and synthetic (target 1) mean BCE losses."""
    if not 0 < num_normal < len(probabilities):
        raise ValueError("Expected concatenated normal and synthetic probability batch")
    normal_p = probabilities[:num_normal]
    synth_p = probabilities[num_normal:]
    return F.binary_cross_entropy(normal_p, torch.zeros_like(normal_p)) + F.binary_cross_entropy(
        synth_p, torch.ones_like(synth_p)
    )


def patch_scores_to_anomaly_maps(
    patch_scores: Tensor,
    size: Tuple[int, int] = (288, 288),
    sigma: float = 4.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Upsample [B, H, W] patch scores to pixel maps and take spatial max."""
    if patch_scores.ndim != 3:
        raise ValueError("Expected [B, H, W] patch anomaly probabilities")
    resized = (
        F.interpolate(patch_scores.unsqueeze(1), size=size, mode="bilinear", align_corners=False)
        .squeeze(1)
        .detach()
        .cpu()
        .numpy()
    )
    if sigma > 0:
        maps = np.asarray([gaussian_filter(m, sigma=sigma) for m in resized], dtype=np.float32)
    else:
        maps = resized.astype(np.float32, copy=False)
    if not np.isfinite(maps).all():
        raise FloatingPointError("Non-finite anomaly map")
    image_scores = maps.reshape(len(maps), -1).max(axis=1)
    return maps, image_scores
