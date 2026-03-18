"""
Multimodal Hazard Detection Network (MultimodalHazardNet)

Architecture:
  - Vision Branch: MobileNetV3-Small → 128-d feature vector
  - Tabular Branch: MLP (4 → 16 → 32) for BME688 sensor data
  - Fusion Head: Concat(128+32=160) → FC layers → Sigmoid
  - Output: Binary classification (0=Normal, 1=Hazard)
"""

import torch
import torch.nn as nn
from torchvision import models
from collections import OrderedDict
from typing import List

import numpy as np


class VisionBranch(nn.Module):
    """CNN branch using MobileNetV3-Small for image feature extraction."""

    def __init__(self, feature_dim: int = 128):
        super().__init__()
        # Load pretrained MobileNetV3-Small
        mobilenet = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)

        # Strip the classification head, keep only features
        self.features = mobilenet.features
        self.avgpool = mobilenet.avgpool

        # MobileNetV3-Small outputs 576 features after avgpool
        self.projection = nn.Sequential(
            nn.Linear(576, feature_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Image tensor of shape (B, 3, 224, 224)
        Returns:
            Feature vector of shape (B, feature_dim)
        """
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.projection(x)
        return x


class TabularBranch(nn.Module):
    """MLP branch for BME688 sensor data processing."""

    def __init__(self, input_dim: int = 4, hidden_dim: int = 16, output_dim: int = 32):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, output_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Sensor vector of shape (B, 4) — [temp, humidity, pressure, gas_resistance]
        Returns:
            Feature vector of shape (B, output_dim)
        """
        return self.mlp(x)


class MultimodalHazardNet(nn.Module):
    """
    Fuses visual features (camera) and tabular features (BME688 sensors)
    for binary hazard classification.
    """

    def __init__(
        self,
        vision_features: int = 128,
        tabular_input_dim: int = 4,
        tabular_hidden_dim: int = 16,
        tabular_features: int = 32,
        dropout: float = 0.3,
    ):
        super().__init__()

        self.vision = VisionBranch(feature_dim=vision_features)
        self.tabular = TabularBranch(
            input_dim=tabular_input_dim,
            hidden_dim=tabular_hidden_dim,
            output_dim=tabular_features,
        )

        fused_dim = vision_features + tabular_features  # 128 + 32 = 160

        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(
        self, image: torch.Tensor, sensor_data: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            image: (B, 3, 224, 224) RGB image tensor
            sensor_data: (B, 4) normalized sensor vector
        Returns:
            (B, 1) hazard probability
        """
        v = self.vision(image)       # (B, 128)
        s = self.tabular(sensor_data) # (B, 32)
        fused = torch.cat([v, s], dim=1)  # (B, 160)
        return self.classifier(fused)     # (B, 1)


# ─── Model Utilities ─────────────────────────────────────────────────────────

def get_model(device: torch.device = None) -> MultimodalHazardNet:
    """Create a new MultimodalHazardNet and move to device."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MultimodalHazardNet()
    return model.to(device)


def extract_weights(model: nn.Module) -> List[np.ndarray]:
    """Extract model parameters as a list of NumPy arrays (for Flower FL)."""
    return [val.cpu().numpy() for _, val in model.state_dict().items()]


def load_weights(model: nn.Module, weights: List[np.ndarray]) -> None:
    """Load a list of NumPy arrays into model parameters (from Flower FL)."""
    state_dict = model.state_dict()
    params_dict = zip(state_dict.keys(), weights)
    new_state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
    model.load_state_dict(new_state_dict, strict=True)


def save_checkpoint(model: nn.Module, path: str) -> None:
    """Save model weights to disk."""
    torch.save(model.state_dict(), path)
    print(f"[Model] Checkpoint saved to {path}")


def load_checkpoint(model: nn.Module, path: str, device: torch.device = None) -> None:
    """Load model weights from disk."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state_dict = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    print(f"[Model] Checkpoint loaded from {path}")
