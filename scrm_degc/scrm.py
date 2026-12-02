"""Structure-Constrained Reference Matching (SCRM) with lossless edge pre-caching."""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
from torch import Tensor
from torch.nn import functional as F

from .crre import route_class

EIGHT_NEIGHBOR_OFFSETS: Tuple[Tuple[int, int], ...] = tuple(
    (dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)
)


def _tensor_identity(tensor: Tensor) -> Tuple[Any, ...]:
    """Track tensor storage, shape, dtype, and in-place mutation version."""
    try:
        version = tensor._version
    except RuntimeError as exc:
        raise ValueError(
            "Construct SCRMMatcher outside torch.inference_mode() so reference mutation counters exist"
        ) from exc
    return (
        tensor.data_ptr(),
        tuple(tensor.shape),
        tuple(tensor.stride()),
        str(tensor.device),
        tensor.dtype,
        version,
    )


def validate_scrm_parameters(topk: int, cost_ratio: float, cosine_slack: float, num_tokens: int) -> None:
    if type(topk) is not int or not 1 <= topk <= num_tokens:
        raise ValueError(f"Candidate pool size K must be an int in [1, {num_tokens}], got {topk!r}")
    if not math.isfinite(cost_ratio) or not 0.0 < cost_ratio <= 1.0:
        raise ValueError(f"Structural cost ratio rho must be in (0, 1], got {cost_ratio!r}")
    if not math.isfinite(cosine_slack) or cosine_slack < 0.0:
        raise ValueError(f"Appearance slack tau_s must be finite and >= 0, got {cosine_slack!r}")


class SCRMMatcher:
    """Structure-constrained patch matcher using 8-neighbor projected relative edges.

    Operates on fixed class normal references M^{1:C} and a fixed PCA basis U
    (64D by default). Pre-caches projected reference edges and squared energies
    for lossless, batched candidate-cost evaluation (Sections 3.3 and 4.7).
    """

    def __init__(
        self,
        references: Tensor,
        pca_basis: Tensor,
        grid: Tuple[int, int] = (36, 36),
        topk: int = 4,
        cost_ratio: float = 0.9,
        cosine_slack: float = 0.02,
        epsilon: float = 1e-12,
        use_edge_cache: bool = True,
    ) -> None:
        if references.ndim != 3 or references.shape[1] != grid[0] * grid[1]:
            raise ValueError("Expected class references with shape [C, H*W, D]")
        if pca_basis.ndim != 2 or pca_basis.shape[0] != references.shape[-1]:
            raise ValueError("PCA basis row count must match reference feature dimension")
        if not torch.isfinite(references).all() or not torch.isfinite(pca_basis).all():
            raise ValueError("References and PCA basis must be finite")
        validate_scrm_parameters(topk, cost_ratio, cosine_slack, references.shape[1])

        self.references = references.detach()
        self.pca_basis = pca_basis.detach().to(self.references)
        self.grid = (int(grid[0]), int(grid[1]))
        self.topk = int(topk)
        self.cost_ratio = float(cost_ratio)
        self.cosine_slack = float(cosine_slack)
        self.epsilon = float(epsilon)
        self.use_edge_cache = bool(use_edge_cache)

        self.projected_references = (self.references @ self.pca_basis).detach()
        positions = torch.arange(self.references.shape[1], device=self.references.device)
        self.y = positions // self.grid[1]
        self.x = positions % self.grid[1]

        self._edge_cache_identity: Optional[Tuple[Any, ...]] = None
        if self.use_edge_cache:
            self._build_edge_cache()

    @classmethod
    @torch.no_grad()
    def fit(
        cls,
        references: Tensor,
        pca_rank: int = 64,
        pca_niter: int = 2,
        pca_seed: int = 20261030,
        grid: Tuple[int, int] = (36, 36),
        topk: int = 4,
        cost_ratio: float = 0.9,
        cosine_slack: float = 0.02,
        use_edge_cache: bool = True,
    ) -> "SCRMMatcher":
        """Fit a fixed low-rank PCA basis U on the fixed class reference grids."""
        flat = references.detach().reshape(-1, references.shape[-1])
        if min(flat.shape) < pca_rank:
            raise ValueError(f"PCA rank {pca_rank} exceeds reference matrix shape {tuple(flat.shape)}")
        devices = list(range(torch.cuda.device_count())) if references.is_cuda else []
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(pca_seed)
            if references.is_cuda:
                torch.cuda.manual_seed_all(pca_seed)
            _, _, basis = torch.pca_lowrank(flat, q=pca_rank, center=True, niter=pca_niter)
        return cls(
            references=references,
            pca_basis=basis,
            grid=grid,
            topk=topk,
            cost_ratio=cost_ratio,
            cosine_slack=cosine_slack,
            use_edge_cache=use_edge_cache,
        )

    @torch.no_grad()
    def _build_edge_cache(self) -> None:
        height, width = self.grid
        indices, masks = [], []
        for dy, dx in EIGHT_NEIGHBOR_OFFSETS:
            yy, xx = self.y + dy, self.x + dx
            indices.append(yy.clamp(0, height - 1) * width + xx.clamp(0, width - 1))
            masks.append((yy >= 0) & (yy < height) & (xx >= 0) & (xx < width))
        self._neighbor_indices = torch.stack(indices)
        self._neighbor_valid = torch.stack(masks)
        self._reference_edges = (
            self.projected_references[:, self._neighbor_indices, :]
            - self.projected_references[:, None, :, :]
        ).detach()
        self._reference_edge_energy = self._reference_edges.square().sum(dim=-1).detach()
        self._edge_cache_identity = (
            _tensor_identity(self.references),
            _tensor_identity(self.pca_basis),
            _tensor_identity(self.projected_references),
            tuple(self.grid),
            EIGHT_NEIGHBOR_OFFSETS,
        )

    def _check_edge_cache(self) -> None:
        current = (
            _tensor_identity(self.references),
            _tensor_identity(self.pca_basis),
            _tensor_identity(self.projected_references),
            tuple(self.grid),
            EIGHT_NEIGHBOR_OFFSETS,
        )
        if current != self._edge_cache_identity:
            raise RuntimeError(
                "Frozen reference/PCA/grid identity changed; construct a new SCRMMatcher instead of reusing stale cache"
            )

    def set_parameters(self, topk: int, cost_ratio: float, cosine_slack: float = 0.02) -> "SCRMMatcher":
        """Update inference thresholds without refitting weights or references."""
        validate_scrm_parameters(topk, cost_ratio, cosine_slack, self.references.shape[1])
        self.topk = int(topk)
        self.cost_ratio = float(cost_ratio)
        self.cosine_slack = float(cosine_slack)
        return self

    def cache_bytes(self) -> int:
        if not self.use_edge_cache:
            return 0
        return sum(
            t.numel() * t.element_size()
            for t in (
                self._neighbor_indices,
                self._neighbor_valid,
                self._reference_edges,
                self._reference_edge_energy,
            )
        )

    def state_dict(self) -> Dict[str, Any]:
        return {
            "pca_basis": self.pca_basis.detach().cpu(),
            "grid": list(self.grid),
            "topk": self.topk,
            "cost_ratio": self.cost_ratio,
            "cosine_slack": self.cosine_slack,
            "epsilon": self.epsilon,
        }

    @classmethod
    def from_state_dict(
        cls,
        state: Dict[str, Any],
        references: Tensor,
        use_edge_cache: bool = True,
    ) -> "SCRMMatcher":
        return cls(
            references=references,
            pca_basis=state["pca_basis"].to(references.device),
            grid=tuple(state["grid"]),
            topk=int(state["topk"]),
            cost_ratio=float(state["cost_ratio"]),
            cosine_slack=float(state["cosine_slack"]),
            epsilon=float(state.get("epsilon", 1e-12)),
            use_edge_cache=use_edge_cache,
        )

    @torch.no_grad()
    def _uncached_context_cost(
        self, projected_query: Tensor, projected_bank: Tensor, positions: Tensor
    ) -> Tuple[Tensor, Tensor]:
        batch, tokens, _ = projected_query.shape
        height, width = self.grid
        numerator = projected_query.new_zeros(batch, tokens)
        denominator = torch.zeros_like(numerator)
        counts = torch.zeros_like(numerator)
        rows = torch.arange(batch, device=positions.device)[:, None]
        reference = projected_bank[rows, positions]
        ry, rx = positions // width, positions % width
        for dy, dx in EIGHT_NEIGHBOR_OFFSETS:
            qvalid = (self.y + dy >= 0) & (self.y + dy < height) & (self.x + dx >= 0) & (self.x + dx < width)
            valid = qvalid[None, :] & (ry + dy >= 0) & (ry + dy < height) & (rx + dx >= 0) & (rx + dx < width)
            qidx = (self.y + dy).clamp(0, height - 1) * width + (self.x + dx).clamp(0, width - 1)
            ridx = (ry + dy).clamp(0, height - 1) * width + (rx + dx).clamp(0, width - 1)
            qe = projected_query[:, qidx] - projected_query
            re = projected_bank[rows, ridx] - reference
            numerator.add_((qe - re).square().sum(dim=-1) * valid)
            denominator.add_((qe.square().sum(dim=-1) + re.square().sum(dim=-1)) * valid)
            counts.add_(valid)
        informative = (counts > 0) & (denominator > self.epsilon)
        cost = numerator / (denominator + self.epsilon)
        return cost.masked_fill(~informative, float("inf")), informative

    @torch.no_grad()
    def _batched_context_cost(
        self, projected_query: Tensor, class_ids: Tensor, candidates: Tensor
    ) -> Tuple[Tensor, Tensor]:
        self._check_edge_cache()
        batch, tokens, channels = projected_query.shape
        if candidates.ndim != 3 or tuple(candidates.shape[:2]) != (batch, tokens):
            raise ValueError("Expected candidate indices [B, L, K]")
        if tokens != self.references.shape[1] or channels != self.pca_basis.shape[1]:
            raise ValueError("Projected query does not match frozen grid/basis")

        numerator = projected_query.new_zeros(candidates.shape)
        denominator = torch.zeros_like(numerator)
        counts = torch.zeros_like(numerator)
        ref_classes = class_ids[:, None, None]

        # Keep exact 8-neighbor summation order for bit-consistent FP32 accumulation.
        for offset in range(len(EIGHT_NEIGHBOR_OFFSETS)):
            query_edge = projected_query[:, self._neighbor_indices[offset]] - projected_query
            ref_edge = self._reference_edges[ref_classes, offset, candidates]
            ref_energy = self._reference_edge_energy[ref_classes, offset, candidates]
            valid = self._neighbor_valid[offset][None, :, None] & self._neighbor_valid[offset][candidates]
            diff = query_edge[:, :, None, :] - ref_edge
            numerator.add_(diff.square().sum(dim=-1) * valid)
            denominator.add_((query_edge.square().sum(dim=-1)[:, :, None] + ref_energy) * valid)
            counts.add_(valid)

        informative = (counts > 0) & (denominator > self.epsilon)
        cost = numerator / (denominator + self.epsilon)
        return cost.masked_fill(~informative, float("inf")), informative

    @torch.no_grad()
    def match(
        self,
        z: Tensor,
        class_ids: Optional[Tensor] = None,
        return_details: bool = False,
        collect_stats: bool = False,
    ) -> Tuple[Any, ...]:
        """Select structure-constrained single references c_i = M_{j*(i)} (Eqs. 3-5)."""
        if type(collect_stats) is not bool:
            raise TypeError("collect_stats must be a Python bool")
        diagnostics = collect_stats or return_details
        if z.ndim != 3 or z.shape[1:] != self.references.shape[1:]:
            raise ValueError("Query feature shape differs from class references")
        if not torch.isfinite(z).all():
            raise FloatingPointError("Non-finite adapted query features")
        if self.use_edge_cache:
            self._check_edge_cache()

        ids = route_class(z, self.references) if class_ids is None else class_ids
        if ids.ndim != 1 or len(ids) != len(z):
            raise ValueError("One class ID is required per image")

        bank = self.references[ids]
        similarity = torch.bmm(F.normalize(z, dim=2), F.normalize(bank, dim=2).transpose(1, 2))
        original = similarity.argmax(dim=2)
        top1_cosine = similarity.gather(2, original.unsqueeze(-1)).squeeze(-1)

        candidates = original.unsqueeze(-1)
        candidate_cosines = top1_cosine.unsqueeze(-1)
        if self.topk > 1:
            similarity.scatter_(2, original.unsqueeze(-1), -float("inf"))
            tail = similarity.topk(self.topk - 1, dim=2)
            candidates = torch.cat((candidates, tail.indices), dim=2)
            candidate_cosines = torch.cat((candidate_cosines, tail.values), dim=2)
        del similarity

        chosen = original.clone()
        chosen_cosine = top1_cosine.clone() if diagnostics else None
        costs, informative = [], []

        if self.topk > 1 or return_details:
            q_proj = z.detach() @ self.pca_basis
            if self.use_edge_cache:
                cand_costs, cand_info = self._batched_context_cost(q_proj, ids, candidates)
                costs = list(cand_costs.unbind(dim=-1))
                informative = list(cand_info.unbind(dim=-1))
            else:
                proj_bank = self.projected_references[ids]
                for slot in range(self.topk):
                    cost_k, info_k = self._uncached_context_cost(q_proj, proj_bank, candidates[:, :, slot])
                    costs.append(cost_k)
                    informative.append(info_k)

            base_cost = costs[0]
            best_cost = base_cost.clone()
            for slot in range(1, self.topk):
                pos = candidates[:, :, slot]
                cos_val = candidate_cosines[:, :, slot]
                eligible = (
                    (top1_cosine - cos_val <= self.cosine_slack)
                    & informative[0]
                    & informative[slot]
                    & (costs[slot] < base_cost)
                    & (costs[slot] <= self.cost_ratio * base_cost)
                    & (costs[slot] < best_cost)
                )
                chosen = torch.where(eligible, pos, chosen)
                if diagnostics and chosen_cosine is not None:
                    chosen_cosine = torch.where(eligible, cos_val, chosen_cosine)
                best_cost = torch.where(eligible, costs[slot], best_cost)

            if diagnostics:
                changed = chosen != original
                improvement = torch.where(changed, base_cost - best_cost, torch.zeros_like(base_cost))
                zero_fallback = ~informative[0]
        elif diagnostics:
            changed = torch.zeros_like(original, dtype=torch.bool)
            improvement = torch.zeros_like(top1_cosine)
            zero_fallback = torch.zeros_like(changed)

        stats = None
        if diagnostics and chosen_cosine is not None:
            stats = {
                "tokens": original.numel(),
                "changed": int(changed.sum()),
                "cosine_sacrifice_sum": float((top1_cosine - chosen_cosine)[changed].sum()),
                "context_improvement_sum": float(improvement.sum()),
                "zero_context_fallback": int(zero_fallback.sum()),
            }

        row_idx = torch.arange(len(z), device=z.device)[:, None]
        matched = bank[row_idx, chosen].detach()
        if return_details:
            details = {
                "original": original,
                "chosen": chosen,
                "candidates": candidates,
                "costs": torch.stack(costs, dim=-1),
            }
            return matched, ids, stats, details
        return matched, ids, stats
