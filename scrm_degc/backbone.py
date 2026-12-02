"""Frozen Wide ResNet-50-2 multi-scale patch feature extractor.

Extracts intermediate feature maps from layers 2 and 3 of an ImageNet V1
Wide ResNet-50-2 backbone with all weights and BatchNorm statistics strictly
frozen prior to the first forward pass, unfolds 3x3 local neighborhoods, and
aligns multi-scale features onto a 36x36x1536 patch grid for 288x288 inputs.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class _MeanMapper(nn.Module):
    def __init__(self, output_dim: int) -> None:
        super().__init__()
        self.output_dim = output_dim

    def forward(self, features: Tensor) -> Tensor:
        return F.adaptive_avg_pool1d(features.reshape(len(features), 1, -1), self.output_dim).squeeze(1)


class _MultiScalePreprocessing(nn.Module):
    def __init__(self, num_scales: int, output_dim: int) -> None:
        super().__init__()
        self.mappers = nn.ModuleList([_MeanMapper(output_dim) for _ in range(num_scales)])

    def forward(self, features: Sequence[Tensor]) -> Tensor:
        return torch.stack([mapper(feat) for mapper, feat in zip(self.mappers, features)], dim=1)


class _PatchAggregator(nn.Module):
    def __init__(self, target_dim: int) -> None:
        super().__init__()
        self.target_dim = target_dim

    def forward(self, features: Tensor) -> Tensor:
        pooled = F.adaptive_avg_pool1d(features.reshape(len(features), 1, -1), self.target_dim)
        return pooled.reshape(len(features), -1)


class _PatchUnfolder:
    def __init__(self, patch_size: int = 3, stride: int = 1) -> None:
        self.patch_size = patch_size
        self.stride = stride

    def patchify(self, features: Tensor) -> Tuple[Tensor, Tuple[int, int]]:
        padding = (self.patch_size - 1) // 2
        unfolded = F.unfold(features, kernel_size=self.patch_size, stride=self.stride, padding=padding)
        grid_h = (features.shape[-2] + 2 * padding - (self.patch_size - 1) - 1) // self.stride + 1
        grid_w = (features.shape[-1] + 2 * padding - (self.patch_size - 1) - 1) // self.stride + 1
        unfolded = unfolded.reshape(
            features.shape[0], features.shape[1], self.patch_size, self.patch_size, -1
        )
        unfolded = unfolded.permute(0, 4, 1, 2, 3)
        return unfolded, (int(grid_h), int(grid_w))


class _StopAfterLastLayer(Exception):
    """Internal signal to stop backbone execution once the final hooked layer finishes."""


class _BackboneLayerHooks(nn.Module):
    def __init__(self, backbone: nn.Module, layers: Sequence[str]) -> None:
        super().__init__()
        self.backbone = backbone
        self.layers = tuple(layers)
        self._outputs: dict[str, Tensor] = {}
        self._handles: List[torch.utils.hooks.RemovableHandle] = []

        for layer_name in self.layers:
            module = getattr(backbone, layer_name)
            target = module[-1] if isinstance(module, nn.Sequential) else module
            is_last = layer_name == self.layers[-1]
            self._handles.append(target.register_forward_hook(self._make_hook(layer_name, is_last)))

    def _make_hook(self, layer_name: str, is_last: bool):
        def _hook(_module: nn.Module, _inputs: Tuple[Tensor, ...], output: Tensor) -> None:
            self._outputs[layer_name] = output
            if is_last:
                raise _StopAfterLastLayer

        return _hook

    @torch.no_grad()
    def forward(self, images: Tensor) -> dict[str, Tensor]:
        self._outputs.clear()
        try:
            self.backbone(images)
        except _StopAfterLastLayer:
            pass
        return dict(self._outputs)


class FrozenBackboneExtractor(nn.Module):
    """Frozen multi-scale patch extractor producing [B, H*W, D] embeddings."""

    def __init__(
        self,
        backbone: nn.Module,
        device: torch.device | str = "cpu",
        layers: Iterable[str] = ("layer2", "layer3"),
        feature_dim: int = 1536,
        patch_size: int = 3,
        stride: int = 1,
        image_size: int = 288,
    ) -> None:
        super().__init__()
        self.device = torch.device(device)
        self.layers = tuple(layers)
        self.feature_dim = int(feature_dim)
        self.image_size = int(image_size)

        backbone = backbone.to(self.device).eval()
        for param in backbone.parameters():
            param.requires_grad_(False)

        self.backbone = backbone
        self.hooks = _BackboneLayerHooks(self.backbone, self.layers).to(self.device).eval()
        self.patch_unfolder = _PatchUnfolder(patch_size=patch_size, stride=stride)
        self.preprocessing = _MultiScalePreprocessing(len(self.layers), self.feature_dim).to(self.device).eval()
        self.aggregator = _PatchAggregator(self.feature_dim).to(self.device).eval()
        self.grid: Optional[Tuple[int, int]] = None
        self.eval()
        self.requires_grad_(False)

    def train(self, mode: bool = True) -> "FrozenBackboneExtractor":
        return super().train(False)

    @torch.no_grad()
    def forward(self, images: Tensor) -> Tensor:
        self.eval()
        features_by_layer = self.hooks(images.to(self.device))
        patch_features: List[Tensor] = []
        patch_shapes: List[Tuple[int, int]] = []

        for layer_name in self.layers:
            patches, shape = self.patch_unfolder.patchify(features_by_layer[layer_name])
            patch_features.append(patches)
            patch_shapes.append(shape)

        ref_h, ref_w = patch_shapes[0]
        for idx in range(1, len(patch_features)):
            feat = patch_features[idx]
            cur_h, cur_w = patch_shapes[idx]
            feat = feat.reshape(feat.shape[0], cur_h, cur_w, *feat.shape[2:])
            feat = feat.permute(0, 3, 4, 5, 1, 2)
            base_shape = feat.shape
            feat = feat.reshape(-1, cur_h, cur_w)
            feat = F.interpolate(feat.unsqueeze(1), size=(ref_h, ref_w), mode="bilinear", align_corners=False)
            feat = feat.squeeze(1).reshape(*base_shape[:-2], ref_h, ref_w)
            feat = feat.permute(0, 4, 5, 1, 2, 3)
            feat = feat.reshape(len(feat), -1, *feat.shape[-3:])
            patch_features[idx] = feat

        flattened = [feat.reshape(-1, *feat.shape[-3:]) for feat in patch_features]
        pooled = self.aggregator(self.preprocessing(flattened))
        grid = (ref_h, ref_w)
        if self.grid is not None and self.grid != grid:
            raise ValueError(f"Expected consistent spatial grid {self.grid}, got {grid}")
        self.grid = grid
        return pooled.reshape(len(images), ref_h * ref_w, self.feature_dim)


def build_frozen_backbone(
    device: torch.device | str = "cpu",
    weights_path: Optional[str | Path] = None,
    feature_dim: int = 1536,
    image_size: int = 288,
) -> FrozenBackboneExtractor:
    """Build a frozen ImageNet V1 Wide ResNet-50-2 feature extractor."""
    from torchvision import models

    if weights_path is not None:
        path = Path(weights_path)
        if not path.is_file():
            raise FileNotFoundError(f"Backbone weights file not found: {path}")
        backbone = models.wide_resnet50_2(weights=None)
        state = torch.load(path, map_location="cpu", weights_only=True)
        backbone.load_state_dict(state, strict=True)
    else:
        backbone = models.wide_resnet50_2(weights=models.Wide_ResNet50_2_Weights.IMAGENET1K_V1)

    return FrozenBackboneExtractor(
        backbone=backbone,
        device=device,
        layers=("layer2", "layer3"),
        feature_dim=feature_dim,
        patch_size=3,
        stride=1,
        image_size=image_size,
    )
