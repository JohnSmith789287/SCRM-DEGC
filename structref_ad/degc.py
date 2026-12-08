"""Dual-Evidence Gated Correction (DEGC).

Projects adapted appearance z and stop-gradient reference c via a tied bias-free linear
map W (u = W z, m = W stopgrad(c), v = u - m), constructs a token-wise LayerNorm
interaction state, and applies two bounded-tanh GELU gates over two shared nonlinear
experts to produce a zero-initialized additive logit correction.
"""
from __future__ import annotations

from typing import Dict

import torch
from torch import Tensor, nn

GATE_MODES = ("reference", "res_only", "static")
_GATE_MODE_ALIASES = {"unconditioned": "res_only"}


def normalize_gate_mode(gate_mode: str) -> str:
    mode = _GATE_MODE_ALIASES.get(str(gate_mode), str(gate_mode))
    if mode not in GATE_MODES:
        raise ValueError(f"Unknown gate_mode {gate_mode!r}; expected one of {GATE_MODES}")
    return mode


class DEGC(nn.Module):
    """Token-wise reference-conditioned dual-evidence gated logit correction head."""

    def __init__(
        self,
        feature_dim: int = 1536,
        hidden_dim: int = 64,
        gate_hidden_dim: int = 32,
        num_experts: int = 2,
        gate_mode: str = "reference",
        gate_bound: float = 2.0,
    ) -> None:
        super().__init__()
        if min(feature_dim, hidden_dim, gate_hidden_dim) < 1 or num_experts < 2:
            raise ValueError("Positive dimensions and at least two shared experts are required")
        if gate_bound <= 0.0:
            raise ValueError(f"gate_bound must be > 0, got {gate_bound}")

        self.feature_dim = int(feature_dim)
        self.hidden_dim = int(hidden_dim)
        self.gate_hidden_dim = int(gate_hidden_dim)
        self.num_experts = int(num_experts)
        self.gate_mode = normalize_gate_mode(gate_mode)
        self.gate_bound = float(gate_bound)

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

        if self.gate_mode != "static":
            self.state_norm = nn.LayerNorm(3 * self.hidden_dim)
            self.gates = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(3 * self.hidden_dim, self.gate_hidden_dim),
                        nn.GELU(),
                        nn.Linear(self.gate_hidden_dim, self.num_experts, bias=False),
                    )
                    for _ in range(2)
                ]
            )
        else:
            self.state_norm = None
            self.gates = None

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

    def _bounded_softmax(self, raw_logits: Tensor) -> Tensor:
        return torch.softmax(self.gate_bound * torch.tanh(raw_logits / self.gate_bound), dim=-1)

    def forward(self, z: Tensor, reference: Tensor) -> Dict[str, Tensor]:
        self._validate(z, reference)
        ref = reference.detach()

        u = self.projection(z)
        m = self.projection(ref)
        v = u - m

        expert_u = torch.stack([expert(u) for expert in self.experts], dim=-2)
        expert_v = torch.stack([expert(v) for expert in self.experts], dim=-2)
        aux_loss = z.new_zeros(())

        if self.gate_mode == "static":
            alpha_z = torch.zeros(z.shape[0], z.shape[1], self.num_experts, device=z.device, dtype=z.dtype)
            alpha_r = torch.zeros_like(alpha_z)
            half = self.num_experts // 2
            alpha_r[..., :half] = 1.0 / half
            alpha_z[..., half:] = 1.0 / (self.num_experts - half)
        else:
            assert self.state_norm is not None and self.gates is not None
            if self.gate_mode == "reference":
                state = self.state_norm(torch.cat([v.abs(), u * m, m], dim=-1))
            else:
                state = self.state_norm(torch.cat([v.abs(), u, v], dim=-1))
            alpha_z = self._bounded_softmax(self.gates[0](state))
            alpha_r = self._bounded_softmax(self.gates[1](state))

        h_z = (expert_u * alpha_z.unsqueeze(-1)).sum(dim=-2)
        h_r = (expert_v * alpha_r.unsqueeze(-1)).sum(dim=-2)

        delta = self.readout(torch.cat([h_z, h_r], dim=-1)).squeeze(-1)
        if not torch.isfinite(delta).all():
            raise FloatingPointError("Non-finite DEGC logit correction")
        return {
            "delta": delta,
            "gate_appearance": alpha_z,
            "gate_residual": alpha_r,
            "aux_loss": aux_loss,
        }
