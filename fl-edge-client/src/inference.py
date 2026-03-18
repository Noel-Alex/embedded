"""
Inference Engine

Runs the MultimodalHazardNet at ~2 FPS, applies temporal smoothing,
and triggers/deactivates alerts with hysteresis logic.
"""

import time
from collections import deque
from typing import Optional

import torch
import numpy as np

from .model import MultimodalHazardNet
from .camera import CameraCapture
from .sensor_sub import SensorSubscriber
from .alert_pub import AlertPublisher
from .preprocessing import SensorNormalizer


class InferenceEngine:
    """
    Runs continuous inference combining camera frames and sensor data.
    Implements:
      - Temporal smoothing (rolling average of last N predictions)
      - Hysteresis (separate activation and deactivation thresholds)
      - Consecutive confirmation (must exceed threshold N times in a row)
    """

    def __init__(
        self,
        model: MultimodalHazardNet,
        camera: CameraCapture,
        sensor_sub: SensorSubscriber,
        alert_pub: AlertPublisher,
        normalizer: SensorNormalizer,
        device: torch.device,
        config: dict,
    ):
        self.model = model
        self.camera = camera
        self.sensor_sub = sensor_sub
        self.alert_pub = alert_pub
        self.normalizer = normalizer
        self.device = device

        # Inference parameters from config
        inf_cfg = config.get("inference", {})
        self.rate_hz = inf_cfg.get("rate_hz", 2)
        self.hazard_threshold = inf_cfg.get("hazard_threshold", 0.85)
        self.deactivation_threshold = inf_cfg.get("deactivation_threshold", 0.50)
        self.smoothing_window = inf_cfg.get("smoothing_window", 5)
        self.consecutive_required = inf_cfg.get("consecutive_required", 3)

        # State
        self._predictions = deque(maxlen=self.smoothing_window)
        self._consecutive_hazard = 0
        self._alert_active = False
        self._running = False

        # Stats
        self._inference_count = 0
        self._alert_activations = 0

    def run(self) -> None:
        """
        Main inference loop. Runs until stop() is called.
        Should be called from the main thread.
        """
        self._running = True
        interval = 1.0 / self.rate_hz

        print(f"[Inference] Starting at {self.rate_hz} FPS "
              f"(threshold={self.hazard_threshold}, "
              f"deactivation={self.deactivation_threshold}, "
              f"smoothing={self.smoothing_window}, "
              f"consecutive={self.consecutive_required})")

        self.model.eval()

        while self._running:
            loop_start = time.time()

            try:
                prob = self._run_single_inference()

                if prob is not None:
                    self._update_state(prob)
                    self._inference_count += 1

                    # Periodic log
                    if self._inference_count % (self.rate_hz * 10) == 0:
                        avg = self._smoothed_probability()
                        status = "🔴 HAZARD" if self._alert_active else "🟢 Normal"
                        print(f"[Inference] {status} | "
                              f"smoothed_prob={avg:.3f} | "
                              f"count={self._inference_count}")

            except Exception as e:
                print(f"[Inference] Error: {e}")

            # Maintain target FPS
            elapsed = time.time() - loop_start
            sleep_time = interval - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    def stop(self) -> None:
        """Stop the inference loop."""
        self._running = False
        print("[Inference] Stopping...")

    def _run_single_inference(self) -> Optional[float]:
        """Run one inference pass, returning the hazard probability."""
        # Get latest camera frame
        image_tensor = self.camera.get_tensor(augment=False)
        if image_tensor is None:
            return None

        # Get latest sensor data
        sensor_raw = self.sensor_sub.get_latest_array()
        if sensor_raw is None:
            return None

        # Normalize sensor data
        sensor_normalized = self.normalizer.normalize(sensor_raw, update_stats=True)
        sensor_tensor = torch.tensor(sensor_normalized, dtype=torch.float32).unsqueeze(0)

        # Move to device
        image_tensor = image_tensor.to(self.device)
        sensor_tensor = sensor_tensor.to(self.device)

        # Inference (no gradient computation)
        with torch.no_grad():
            output = self.model(image_tensor, sensor_tensor)
            probability = output.item()

        return probability

    def _update_state(self, probability: float) -> None:
        """Update alert state based on new prediction."""
        self._predictions.append(probability)
        smoothed = self._smoothed_probability()

        if not self._alert_active:
            # Check for activation
            if smoothed > self.hazard_threshold:
                self._consecutive_hazard += 1
                if self._consecutive_hazard >= self.consecutive_required:
                    self._activate_alert()
            else:
                self._consecutive_hazard = 0
        else:
            # Check for deactivation (hysteresis)
            if smoothed < self.deactivation_threshold:
                self._deactivate_alert()

    def _smoothed_probability(self) -> float:
        """Compute rolling average of recent predictions."""
        if not self._predictions:
            return 0.0
        return sum(self._predictions) / len(self._predictions)

    def _activate_alert(self) -> None:
        """Activate the hazard alert."""
        self._alert_active = True
        self._alert_activations += 1
        self.alert_pub.activate_alert()
        print(f"[Inference] ⚠ HAZARD DETECTED — Alert #{self._alert_activations}")

    def _deactivate_alert(self) -> None:
        """Deactivate the hazard alert."""
        self._alert_active = False
        self._consecutive_hazard = 0
        self.alert_pub.deactivate_alert()
        print("[Inference] ✓ Hazard cleared — Alert deactivated")

    @property
    def is_alert_active(self) -> bool:
        return self._alert_active

    @property
    def inference_count(self) -> int:
        return self._inference_count

    @property
    def current_probability(self) -> float:
        return self._smoothed_probability()
