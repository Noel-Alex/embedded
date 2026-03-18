"""
Data Preprocessing & Normalization

Handles:
- Z-score normalization for sensor data (with running stats)
- Image preprocessing (handled by camera module)
- Synchronized pair creation for training
"""

import numpy as np
from typing import Dict, Tuple, Optional
from dataclasses import dataclass, field


@dataclass
class RunningStats:
    """Welford's online algorithm for computing running mean and variance."""
    count: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def update(self, value: float) -> None:
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        delta2 = value - self.mean
        self.m2 += delta * delta2

    @property
    def variance(self) -> float:
        if self.count < 2:
            return 1.0
        return self.m2 / (self.count - 1)

    @property
    def std(self) -> float:
        return max(np.sqrt(self.variance), 1e-8)  # Avoid division by zero


class SensorNormalizer:
    """
    Z-score normalizer for BME688 sensor data.
    Can use pre-configured stats or learn running stats from data.
    """

    CHANNELS = ["temperature", "humidity", "pressure", "gas_resistance"]

    def __init__(self, config: Optional[Dict] = None):
        """
        Args:
            config: Dict with channel names → {"mean": float, "std": float}.
                    If None, uses running statistics.
        """
        self._use_configured = config is not None

        if config:
            self._means = np.array([
                config[ch]["mean"] for ch in self.CHANNELS
            ], dtype=np.float32)
            self._stds = np.array([
                config[ch]["std"] for ch in self.CHANNELS
            ], dtype=np.float32)
        else:
            self._means = np.zeros(4, dtype=np.float32)
            self._stds = np.ones(4, dtype=np.float32)

        # Running stats for online updates
        self._running: Dict[str, RunningStats] = {
            ch: RunningStats() for ch in self.CHANNELS
        }

    def normalize(self, raw: np.ndarray, update_stats: bool = True) -> np.ndarray:
        """
        Normalize a sensor vector [temp, humidity, pressure, gas_resistance].

        Args:
            raw: Shape (4,) raw sensor values
            update_stats: If True and not using configured stats, update running stats

        Returns:
            Normalized vector of shape (4,)
        """
        assert raw.shape == (4,), f"Expected shape (4,), got {raw.shape}"

        if not self._use_configured and update_stats:
            for i, ch in enumerate(self.CHANNELS):
                self._running[ch].update(raw[i])
            self._means = np.array([
                self._running[ch].mean for ch in self.CHANNELS
            ], dtype=np.float32)
            self._stds = np.array([
                self._running[ch].std for ch in self.CHANNELS
            ], dtype=np.float32)

        return (raw - self._means) / self._stds

    def get_stats(self) -> Dict[str, Dict[str, float]]:
        """Return current normalization statistics."""
        return {
            ch: {"mean": float(self._means[i]), "std": float(self._stds[i])}
            for i, ch in enumerate(self.CHANNELS)
        }
