"""Dual-Evidence Gated Correction (DEGC) module (Section 3.4, Eqs. 6-9)."""
from __future__ import annotations

from typing import Dict

import torch
from torch import Tensor, nn


class DEGC(nn.Module):
    """Reference-conditioned dual-evidence gated logit correction.

    Default configuration (feature_dim=1536, hidden_dim=64, num_experts=2) adds
    exactly 115,584 learnable parameters:
      - shared projection W: 1536 * 64 = 98,304
      - shared experts E1/2: 2 * 2 * (64 * 64) = 16,384
      - gates G_z / G_r:     2 * (192 * 2) = 768
      - linear readout w:    128 * 1 = 128
    """

    def __init__(
        self,
        feature_dim: int = 1536,
        hidden_dim: int = 64,
        num_experts: int = 2,
    ) -> None:
        super().__init__()
        if min(feature_dim, hidden_dim) < 1 or num_experts < 2:
            raise ValueError("Positive dimensions and at least two shared experts are required")
        self.feature_dim = int(feature_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_experts = int(num_experts)

        self.projection = nn.Linear(self.feature_dim, self.hidden_dim, bias=False)
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(self.hidden_dim, self.hidden_dim, bias=False),
                    nn.GELU(),
                    nn.Linear(self.hidden_dim, self.hidden_dim, bias=False),
                )
                for _ in range(self.num_experts)
            ]
        )
        self.gates = nn.ModuleList(
            [nn.Linear(3 * self.hidden_dim, self.num_experts, bias=False) for _ in range(2)]
        )
        self.readout = nn.Linear(2 * self.hidden_dim, 1, bias=False)
        nn.init.zeros_(self.readout.weight)

    def _validate(self, z: Tensor, reference: Tensor) -> None:
        if z.ndim != 3 or z.shape != reference.shape or z.shape[-1] != self.feature_dim:
            raise ValueError("Expected equal [B, L, feature_dim] tensors for appearance and reference")
        if z.shape[0] == 0 or z.shape[1] == 0:
            raise ValueError("Empty batch or spatial dimension")
        if z.dtype != torch.float32 or reference.dtype != torch.float32:
            raise TypeError("DEGC requires float32 inputs")
        if z.device != reference.device or z.device != self.projection.weight.device:
            raise ValueError("Inputs and DEGC parameters must reside on the same device")
        if not torch.isfinite(z).all() or not torch.isfinite(reference).all():
            raise FloatingPointError("Non-finite input to DEGC")

    def forward(self, z: Tensor, reference: Tensor) -> Dict[str, Tensor]:
        self._validate(z, reference)
        ref = reference.detach()
        residual = z - ref

        u = self.projection(z)
        v = self.projection(residual)
        m = self.projection(ref)
        state = torch.cat([u, v, m], dim=-1)

        alpha_z = torch.softmax(self.gates[0](state), dim=-1)
        alpha_r = torch.softmax(self.gates[1](state), dim=-1)

        expert_u = torch.stack([expert(u) for expert in self.experts], dim=-2)
        expert_v = torch.stack([expert(v) for expert in self.experts], dim=-2)

        h_z = (expert_u * alpha_z.unsqueeze(-1)).sum(dim=-2)
        h_r = (expert_v * alpha_r.unsqueeze(-1)).sum(dim=-2)

        delta = self.readout(torch.cat([h_z, h_r], dim=-1)).squeeze(-1)
        if not torch.isfinite(delta).all():
            raise FloatingPointError("Non-finite DEGC logit correction")
        return {"delta": delta, "gate_appearance": alpha_z, "gate_residual": alpha_r}
