"""EfficientNet-B4 backbone adapted from polimi-ispl/synthetic-image-detection (MIT License).

Copyright (c) 2024 Image and Sound Processing Lab - Politecnico di Milano.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import transforms


class FeatureExtractor(nn.Module):
    """Base network exposing feature extraction and ImageNet input normalization."""

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract pooled feature embeddings prior to classification."""
        raise NotImplementedError

    def get_trainable_parameters(self):
        """Return trainable parameters."""
        return self.parameters()

    @staticmethod
    def get_normalizer() -> transforms.Normalize:
        """Return ImageNet channel normalization expected by EfficientNet."""
        return transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


class EfficientNetGen(FeatureExtractor):
    """EfficientNet classifier matching ISPL checkpoint layer naming."""

    def __init__(self, model: str, n_classes: int = 2, pretrained: bool = False) -> None:
        super().__init__()
        try:
            from efficientnet_pytorch import EfficientNet
        except ImportError as exc:
            raise ImportError(
                "efficientnet-pytorch is required for EfficientNetB4. "
                "Install it with: pip install 'tracer[vision]' (or pip install efficientnet-pytorch)."
            ) from exc

        if pretrained:
            self.efficientnet = EfficientNet.from_pretrained(model)
        else:
            self.efficientnet = EfficientNet.from_name(model)

        self.classifier = nn.Linear(self.efficientnet._conv_head.out_channels, n_classes)
        del self.efficientnet._fc

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract flattened global-average-pooled features."""
        x = self.efficientnet.extract_features(x)
        x = self.efficientnet._avg_pooling(x)
        return x.flatten(start_dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run forward pass returning logits of shape (batch, n_classes)."""
        x = self.features(x)
        x = self.efficientnet._dropout(x)
        return self.classifier(x)


class EfficientNetB4(EfficientNetGen):
    """EfficientNet-B4 binary classifier used in Stage 1 and Stage 2."""

    def __init__(self, n_classes: int = 2, pretrained: bool = False) -> None:
        super().__init__(model="efficientnet-b4", n_classes=n_classes, pretrained=pretrained)
