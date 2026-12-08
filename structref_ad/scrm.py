"""Cross-pose Edge-PCA Structure-Constrained Reference Matching (SCRM).

Fits a 64-D uncentered PCA basis U on normal eight-neighbor relative edges (center=False),
reranks joint top-K cross-pose patch candidates via a scale-normalized directional edge
discrepancy cost, and pre-caches five static reference-edge tensors for batched [B, L, K]
evaluation with bit-identical outputs to uncached execution.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
from torch import Tensor
from torch.nn import functional as F

EIGHT_NEIGHBOR_OFFSETS: Tuple[Tuple[int, int], ...] = tuple(
    (dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)
)


def _tensor_identity(tensor: Tensor) -> Tuple[Any, ...]:
    """Track tensor storage, shape, dtype, and in-place mutation version."""
    try:
        version = tensor._version
    except RuntimeError as exc:
        raise ValueError(
            "Construct EdgePCASCRMMatcher outside torch.inference_mode() so mutation counters exist"
        ) from exc
    return (
        tensor.data_ptr(),
        tuple(tensor.shape),
        tuple(tensor.stride()),
        str(tensor.device),
        tensor.dtype,
        version,
    )


def validate_scrm_parameters(topk: int, cost_ratio: float, cosine_slack: float, max_candidates: int) -> None:
    if type(topk) is not int or not 1 <= topk <= max_candidates:
        raise ValueError(f"Candidate pool size K must be an int in [1, {max_candidates}], got {topk!r}")
    if not math.isfinite(cost_ratio) or not 0.0 < cost_ratio <= 1.0:
        raise ValueError(f"Structural cost ratio rho must be in (0, 1], got {cost_ratio!r}")
    if not math.isfinite(cosine_slack) or cosine_slack < 0.0:
        raise ValueError(f"Appearance slack tau_s must be finite and >= 0, got {cosine_slack!r}")


class EdgePCASCRMMatcher:
    """Structure-constrained matcher operating on pose-cluster prototype grids [S, L, D]."""

    def __init__(
        self,
        exemplars: Tensor,
        pca_basis: Tensor,
        grid: Tuple[int, int] = (36, 36),
        topk: int = 4,
        cost_ratio: float = 0.85,
        cosine_slack: float = 0.01,
        epsilon: float = 1e-12,
        use_edge_cache: bool = True,
    ) -> None:
        if exemplars.ndim != 3 or exemplars.shape[1] != grid[0] * grid[1]:
            raise ValueError("Expected exemplar grids with shape [S, H*W, D]")
        if pca_basis.ndim != 2 or pca_basis.shape[0] != exemplars.shape[-1]:
            raise ValueError("PCA basis row count must match feature dimension")
        if not torch.isfinite(exemplars).all() or not torch.isfinite(pca_basis).all():
            raise ValueError("Exemplars and PCA basis must be finite")
        validate_scrm_parameters(topk, cost_ratio, cosine_slack, exemplars.shape[1])

        self.exemplars = exemplars.detach()
        self.pca_basis = pca_basis.detach().to(self.exemplars)
        self.grid = (int(grid[0]), int(grid[1]))
        self.topk = int(topk)
        self.cost_ratio = float(cost_ratio)
        self.cosine_slack = float(cosine_slack)
        self.epsilon = float(epsilon)
        self.use_edge_cache = bool(use_edge_cache)

        self.projected_exemplars = (self.exemplars @ self.pca_basis).detach()
        positions = torch.arange(self.exemplars.shape[1], device=self.exemplars.device)
        self.y = positions // self.grid[1]
        self.x = positions % self.grid[1]

        self._edge_cache_identity: Optional[Tuple[Any, ...]] = None
        self._build_neighbor_tables()
        if self.use_edge_cache:
            self._build_edge_cache()

    @torch.no_grad()
    def _build_neighbor_tables(self) -> None:
        height, width = self.grid
        indices, masks = [], []
        for dy, dx in EIGHT_NEIGHBOR_OFFSETS:
            yy, xx = self.y + dy, self.x + dx
            indices.append(yy.clamp(0, height - 1) * width + xx.clamp(0, width - 1))
            masks.append((yy >= 0) & (yy < height) & (xx >= 0) & (xx < width))
        self._neighbor_indices = torch.stack(indices)  # [8, L]
        self._neighbor_valid = torch.stack(masks)  # [8, L]
        edges = (
            self.projected_exemplars[:, self._neighbor_indices, :]
            - self.projected_exemplars[:, None, :, :]
        )
        valid_f = self._neighbor_valid[None, :, :].to(edges.dtype)
        energy = (edges.square().sum(dim=-1) * valid_f).sum(dim=1)
        counts = valid_f.sum(dim=1).clamp_min(1.0)
        self._patch_mean_edge_energy = (energy / counts).detach()  # [S, L]

    @classmethod
    @torch.no_grad()
    def fit(
        cls,
        exemplars: Tensor,
        pca_rank: int = 64,
        pca_niter: int = 4,
        pca_seed: int = 0,
        max_edge_samples: int = 65536,
        grid: Tuple[int, int] = (36, 36),
        topk: int = 4,
        cost_ratio: float = 0.85,
        cosine_slack: float = 0.01,
        use_edge_cache: bool = True,
    ) -> "EdgePCASCRMMatcher":
        """Fit a fixed 64D PCA basis U directly on 8-neighbor relative edges (center=False)."""
        height, width = int(grid[0]), int(grid[1])
        tokens = height * width
        if exemplars.ndim != 3 or exemplars.shape[1] != tokens:
            raise ValueError("Exemplars shape must match [S, H*W, D]")

        ex = exemplars.detach()
        pos = torch.arange(tokens, device=ex.device)
        py, px = pos // width, pos % width

        forward_offsets = ((0, 1), (1, 0), (1, 1), (1, -1))
        edge_chunks = []
        for dy, dx in forward_offsets:
            yy, xx = py + dy, px + dx
            valid = (yy >= 0) & (yy < height) & (xx >= 0) & (xx < width)
            if not valid.any():
                continue
            src_idx = pos[valid]
            dst_idx = yy[valid] * width + xx[valid]
            diff = ex[:, dst_idx, :] - ex[:, src_idx, :]
            edge_chunks.append(diff.reshape(-1, ex.shape[-1]))

        all_edges = torch.cat(edge_chunks, dim=0) if edge_chunks else ex.reshape(-1, ex.shape[-1])
        if min(all_edges.shape) < pca_rank:
            raise ValueError(f"PCA rank {pca_rank} exceeds edge sample matrix shape {tuple(all_edges.shape)}")

        devices = list(range(torch.cuda.device_count())) if ex.is_cuda else []
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(int(pca_seed))
            if ex.is_cuda:
                torch.cuda.manual_seed_all(int(pca_seed))
            if len(all_edges) > max_edge_samples:
                perm = torch.randperm(len(all_edges), device=all_edges.device)[:max_edge_samples]
                sampled = all_edges.index_select(0, perm)
            else:
                sampled = all_edges
            _, _, basis = torch.pca_lowrank(sampled, q=pca_rank, center=False, niter=pca_niter)

        return cls(
            exemplars=exemplars,
            pca_basis=basis,
            grid=(height, width),
            topk=topk,
            cost_ratio=cost_ratio,
            cosine_slack=cosine_slack,
            use_edge_cache=use_edge_cache,
        )

    @torch.no_grad()
    def _build_edge_cache(self) -> None:
        self._reference_edges = (
            self.projected_exemplars[:, self._neighbor_indices, :]
            - self.projected_exemplars[:, None, :, :]
        ).detach()  # [S, 8, L, 64]
        self._reference_edge_energy = self._reference_edges.square().sum(dim=-1).detach()  # [S, 8, L]
        self._edge_cache_identity = (
            _tensor_identity(self.exemplars),
            _tensor_identity(self.pca_basis),
            _tensor_identity(self.projected_exemplars),
            tuple(self.grid),
            EIGHT_NEIGHBOR_OFFSETS,
        )

    def _check_edge_cache(self) -> None:
        current = (
            _tensor_identity(self.exemplars),
            _tensor_identity(self.pca_basis),
            _tensor_identity(self.projected_exemplars),
            tuple(self.grid),
            EIGHT_NEIGHBOR_OFFSETS,
        )
        if current != self._edge_cache_identity:
            raise RuntimeError(
                "Frozen exemplar/PCA/grid identity changed; construct a new matcher instead of reusing stale cache"
            )

    def set_parameters(self, topk: int, cost_ratio: float, cosine_slack: float = 0.01) -> "EdgePCASCRMMatcher":
        validate_scrm_parameters(topk, cost_ratio, cosine_slack, self.exemplars.shape[1])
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
                self._patch_mean_edge_energy,
            )
        )

    def gather_patch_edge_energy(self, slot_ids: Tensor, positions: Tensor) -> Tensor:
        """Return pre-cached mean 8-neighbor structural energy [B, L] of matched prototype patches."""
        if slot_ids.ndim == 1:
            return self._patch_mean_edge_energy[slot_ids[:, None], positions]
        return self._patch_mean_edge_energy[slot_ids, positions]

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
        exemplars: Tensor,
        use_edge_cache: bool = True,
    ) -> "EdgePCASCRMMatcher":
        return cls(
            exemplars=exemplars,
            pca_basis=state["pca_basis"].to(exemplars.device),
            grid=tuple(state["grid"]),
            topk=int(state["topk"]),
            cost_ratio=float(state["cost_ratio"]),
            cosine_slack=float(state["cosine_slack"]),
            epsilon=float(state.get("epsilon", 1e-12)),
            use_edge_cache=use_edge_cache,
        )

    @torch.no_grad()
    def _uncached_context_cost(
        self, projected_query: Tensor, cand_slots: Tensor, positions: Tensor
    ) -> Tuple[Tensor, Tensor]:
        """Uncached exact 8-neighbor projected edge cost for one candidate slice [B, L]."""
        batch, tokens, _ = projected_query.shape
        height, width = self.grid
        numerator = projected_query.new_zeros(batch, tokens)
        denominator = torch.zeros_like(numerator)
        counts = torch.zeros_like(numerator)
        reference = self.projected_exemplars[cand_slots, positions]
        ry, rx = positions // width, positions % width
        for dy, dx in EIGHT_NEIGHBOR_OFFSETS:
            qvalid = (self.y + dy >= 0) & (self.y + dy < height) & (self.x + dx >= 0) & (self.x + dx < width)
            valid = qvalid[None, :] & (ry + dy >= 0) & (ry + dy < height) & (rx + dx >= 0) & (rx + dx < width)
            qidx = (self.y + dy).clamp(0, height - 1) * width + (self.x + dx).clamp(0, width - 1)
            ridx = (ry + dy).clamp(0, height - 1) * width + (rx + dx).clamp(0, width - 1)
            qe = projected_query[:, qidx] - projected_query
            re = self.projected_exemplars[cand_slots, ridx] - reference
            numerator.add_((qe - re).square().sum(dim=-1) * valid)
            denominator.add_((qe.square().sum(dim=-1) + re.square().sum(dim=-1)) * valid)
            counts.add_(valid)
        informative = (counts > 0) & (denominator > self.epsilon)
        cost = numerator / (denominator + self.epsilon)
        return cost.masked_fill(~informative, float("inf")), informative

    @torch.no_grad()
    def _batched_context_cost(
        self, projected_query: Tensor, cand_slots: Tensor, cand_positions: Tensor
    ) -> Tuple[Tensor, Tensor]:
        """Lossless batched 8-neighbor projected edge cost across [B, L, K] cross-pose candidates."""
        self._check_edge_cache()
        batch, tokens, channels = projected_query.shape
        if cand_positions.ndim != 3 or tuple(cand_positions.shape[:2]) != (batch, tokens):
            raise ValueError("Expected candidate position indices [B, L, K]")
        if cand_slots.shape != cand_positions.shape:
            raise ValueError("cand_slots and cand_positions must share [B, L, K] shape")
        if tokens != self.exemplars.shape[1] or channels != self.pca_basis.shape[1]:
            raise ValueError("Projected query does not match frozen grid/basis")

        numerator = projected_query.new_zeros(cand_positions.shape)
        denominator = torch.zeros_like(numerator)
        counts = torch.zeros_like(numerator)

        for offset in range(len(EIGHT_NEIGHBOR_OFFSETS)):
            query_edge = projected_query[:, self._neighbor_indices[offset]] - projected_query
            ref_edge = self._reference_edges[cand_slots, offset, cand_positions]
            ref_energy = self._reference_edge_energy[cand_slots, offset, cand_positions]
            valid = self._neighbor_valid[offset][None, :, None] & self._neighbor_valid[offset][cand_positions]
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
        raw_query: Tensor,
        candidate_slots: Tensor,
        return_details: bool = False,
        collect_stats: bool = False,
    ) -> Tuple[Any, ...]:
        """Select structure-constrained (slot_id, patch_pos) per query patch across 1 or R pose grids.

        Args:
            raw_query: [B, L, D] frozen backbone query features.
            candidate_slots: [B] single routed slot OR [B, R] all R pose slots of the routed class.

        Returns:
            chosen_slots: [B, L] selected global bank slot indices
            chosen_positions: [B, L] selected spatial patch positions in [0, L)
            edge_energy: [B, L] pre-cached 8-neighbor structural energy of chosen prototype patches
            stats: optional diagnostics dict
            (details): optional dict when return_details=True
        """
        if type(collect_stats) is not bool:
            raise TypeError("collect_stats must be a Python bool")
        diagnostics = collect_stats or return_details
        if raw_query.ndim != 3 or raw_query.shape[1:] != self.exemplars.shape[1:]:
            raise ValueError("Query feature shape differs from exemplar bank")
        if candidate_slots.ndim == 1:
            slots_2d = candidate_slots[:, None]
        elif candidate_slots.ndim == 2:
            slots_2d = candidate_slots
        else:
            raise ValueError("candidate_slots must have shape [B] or [B, R]")
        if len(slots_2d) != len(raw_query):
            raise ValueError("candidate_slots batch size must match raw_query")
        if not torch.isfinite(raw_query).all():
            raise FloatingPointError("Non-finite backbone query features")
        if self.use_edge_cache:
            self._check_edge_cache()

        batch, tokens, dim = raw_query.shape
        num_r = slots_2d.shape[1]
        bank = self.exemplars[slots_2d].reshape(batch, num_r * tokens, dim)  # [B, R*L, D]
        similarity = torch.bmm(F.normalize(raw_query, dim=2), F.normalize(bank, dim=2).transpose(1, 2))
        original_flat = similarity.argmax(dim=2)  # [B, L]
        top1_cosine = similarity.gather(2, original_flat.unsqueeze(-1)).squeeze(-1)

        eff_topk = min(self.topk, num_r * tokens)
        flat_cands = original_flat.unsqueeze(-1)
        candidate_cosines = top1_cosine.unsqueeze(-1)
        if eff_topk > 1:
            similarity.scatter_(2, original_flat.unsqueeze(-1), -float("inf"))
            tail = similarity.topk(eff_topk - 1, dim=2)
            flat_cands = torch.cat((flat_cands, tail.indices), dim=2)
            candidate_cosines = torch.cat((candidate_cosines, tail.values), dim=2)
        del similarity

        cand_local_r = flat_cands // tokens  # [B, L, K]
        cand_positions = flat_cands % tokens  # [B, L, K]
        cand_slots = slots_2d[:, None, :].expand(batch, tokens, num_r).gather(2, cand_local_r)  # [B, L, K]

        original_slots = cand_slots[:, :, 0]
        original_pos = cand_positions[:, :, 0]
        chosen_slots = original_slots.clone()
        chosen_pos = original_pos.clone()
        chosen_cosine = top1_cosine.clone() if diagnostics else None
        costs, informative = [], []

        if eff_topk > 1 or return_details:
            q_proj = raw_query.detach() @ self.pca_basis
            if self.use_edge_cache:
                cand_costs, cand_info = self._batched_context_cost(q_proj, cand_slots, cand_positions)
                costs = list(cand_costs.unbind(dim=-1))
                informative = list(cand_info.unbind(dim=-1))
            else:
                for slot in range(eff_topk):
                    cost_k, info_k = self._uncached_context_cost(
                        q_proj, cand_slots[:, :, slot], cand_positions[:, :, slot]
                    )
                    costs.append(cost_k)
                    informative.append(info_k)

            base_cost = costs[0]
            best_cost = base_cost.clone()
            for slot in range(1, eff_topk):
                c_slot = cand_slots[:, :, slot]
                c_pos = cand_positions[:, :, slot]
                cos_val = candidate_cosines[:, :, slot]
                eligible = (
                    (top1_cosine - cos_val <= self.cosine_slack)
                    & informative[0]
                    & informative[slot]
                    & (costs[slot] < base_cost)
                    & (costs[slot] <= self.cost_ratio * base_cost)
                    & (costs[slot] < best_cost)
                )
                chosen_slots = torch.where(eligible, c_slot, chosen_slots)
                chosen_pos = torch.where(eligible, c_pos, chosen_pos)
                if diagnostics and chosen_cosine is not None:
                    chosen_cosine = torch.where(eligible, cos_val, chosen_cosine)
                best_cost = torch.where(eligible, costs[slot], best_cost)

            if diagnostics:
                changed = (chosen_slots != original_slots) | (chosen_pos != original_pos)
                improvement = torch.where(changed, base_cost - best_cost, torch.zeros_like(base_cost))
                zero_fallback = ~informative[0]
        elif diagnostics:
            changed = torch.zeros_like(original_pos, dtype=torch.bool)
            improvement = torch.zeros_like(top1_cosine)
            zero_fallback = torch.zeros_like(changed)

        stats = None
        if diagnostics and chosen_cosine is not None:
            stats = {
                "tokens": original_pos.numel(),
                "changed": int(changed.sum()),
                "cosine_sacrifice_sum": float((top1_cosine - chosen_cosine)[changed].sum()),
                "context_improvement_sum": float(improvement.sum()),
                "zero_context_fallback": int(zero_fallback.sum()),
            }

        edge_energy = self.gather_patch_edge_energy(chosen_slots, chosen_pos)
        if return_details:
            details = {
                "original_slots": original_slots,
                "original_positions": original_pos,
                "chosen_slots": chosen_slots,
                "chosen_positions": chosen_pos,
                "cand_slots": cand_slots,
                "cand_positions": cand_positions,
                "costs": torch.stack(costs, dim=-1),
            }
            return chosen_slots, chosen_pos, edge_energy, stats, details
        return chosen_slots, chosen_pos, edge_energy, stats
