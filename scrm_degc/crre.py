"""Class-Reference Residual Encoding (CRRE), synthesis, loss, and readout."""
from __future__ import annotations

from typing import Iterable, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter
import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _init_xavier_normal(module: nn.Module) -> None:
    if isinstance(module, (nn.Linear, nn.Conv2d)):
        nn.init.xavier_normal_(module.weight)


class FeatureAdapter(nn.Module):
    """Learnable linear feature adapter A_theta: R^d -> R^d."""

    def __init__(self, feature_dim: int = 1536) -> None:
        super().__init__()
        self.layers = nn.Sequential()
        self.layers.add_module("0fc", nn.Linear(feature_dim, feature_dim))
        self.apply(_init_xavier_normal)

    def forward(self, x: Tensor) -> Tensor:
        return self.layers(x)


class BaseDiscriminator(nn.Module):
    """Shared base discriminator D_theta: 2d -> d -> d/2 -> 1."""

    def __init__(self, feature_dim: int = 1536, n_layers: int = 3) -> None:
        super().__init__()
        in_planes = feature_dim * 2
        hidden = in_planes
        self.body = nn.Sequential()
        for idx in range(n_layers - 1):
            in_dim = in_planes if idx == 0 else hidden
            hidden = hidden // 2
            self.body.add_module(
                f"block{idx + 1}",
                nn.Sequential(
                    nn.Linear(in_dim, hidden),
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


@torch.no_grad()
def compute_class_references(feature_batches: Iterable[Tensor]) -> Tensor:
    """Compute unbiased sample-weighted float64 mean reference grid M^k (Eq. 1)."""
    total = None
    count = 0
    dtype = None
    for batch in feature_batches:
        if batch.ndim != 3 or len(batch) == 0 or not torch.isfinite(batch).all():
            raise ValueError("Expected finite non-empty [B, L, D] feature batches")
        if total is None:
            total = torch.zeros_like(batch[0], dtype=torch.float64)
            dtype = batch.dtype
        if batch.shape[1:] != total.shape:
            raise ValueError("Inconsistent spatial/channel dimensions across batches")
        total += batch.detach().to(torch.float64).sum(dim=0)
        count += len(batch)
    if count == 0 or total is None:
        raise ValueError("Cannot build class reference from zero normal images")
    return (total / count).to(dtype)


def route_class(z: Tensor, references: Tensor) -> Tensor:
    """Batch-independent per-image cosine class routing (Eq. 2)."""
    if z.ndim != 3 or references.ndim != 3 or z.shape[1:] != references.shape[1:]:
        raise ValueError("Expected z [B, L, D] and references [C, L, D]")
    if not torch.isfinite(z).all() or not torch.isfinite(references).all():
        raise FloatingPointError("Non-finite input to class routing")
    sim = F.normalize(z.flatten(1), dim=1) @ F.normalize(references.flatten(1), dim=1).T
    return sim.argmax(dim=1)


def pointwise_match(z: Tensor, references: Tensor, class_ids: Tensor) -> Tensor:
    """Point-wise cosine nearest-neighbor reference lookup j_0(i)."""
    bank = references.detach()[class_ids]
    sim = torch.bmm(F.normalize(z, dim=2), F.normalize(bank, dim=2).transpose(1, 2))
    positions = sim.argmax(dim=2)
    row_idx = torch.arange(len(z), device=z.device)[:, None]
    return bank[row_idx, positions]


def distance_guided_synthesis(
    z: Tensor,
    reference: Tensor,
    raw_noise: Tensor,
    beta: float = 0.3,
) -> Tensor:
    """Distance-guided feature-space anomaly synthesis with stop-gradient (Eq. 10)."""
    if z.shape != reference.shape or z.shape != raw_noise.shape:
        raise ValueError("Inputs to distance_guided_synthesis must share [B, L, D] shape")
    res_norm = torch.linalg.vector_norm(z - reference, dim=-1)
    noise_norm = torch.linalg.vector_norm(raw_noise, dim=-1)
    if torch.any(res_norm == 0) or not torch.isfinite(res_norm).all():
        raise FloatingPointError("Undefined synthesis norm ratio for zero/non-finite residual")
    ratio = noise_norm / res_norm
    batch_mean = ratio.mean()
    if not torch.isfinite(batch_mean) or batch_mean <= 0:
        raise FloatingPointError("Non-finite or non-positive batch synthesis ratio mean")
    scale = 1.0 + beta * (ratio / batch_mean - 1.0)
    synthetic = z + (scale.unsqueeze(-1) * raw_noise).detach()
    if not torch.isfinite(synthetic).all():
        raise FloatingPointError("Non-finite synthetic features")
    return synthetic


def dual_branch_bce_loss(probabilities: Tensor, num_normal: int) -> Tensor:
    """Sum of normal (target 0) and synthetic (target 1) mean BCE losses (Eq. 11)."""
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
    """Upsample [B, H, W] patch scores to pixel maps and take spatial max (Section 3.5)."""
    if patch_scores.ndim != 3:
        raise ValueError("Expected [B, H, W] patch anomaly probabilities")
    resized = (
        F.interpolate(patch_scores.unsqueeze(1), size=size, mode="bilinear", align_corners=False)
        .squeeze(1)
        .detach()
        .cpu()
        .numpy()
    )
    maps = np.asarray([gaussian_filter(m, sigma=sigma) for m in resized], dtype=np.float32)
    if not np.isfinite(maps).all():
        raise FloatingPointError("Non-finite anomaly map")
    image_scores = maps.reshape(len(maps), -1).max(axis=1)
    return maps, image_scores
