"""
Sliding Window Data Buffer

Thread-safe ring buffer that stores synchronized (image, sensor, label) tuples
for local training during federated learning rounds.
"""

import os
import time
import threading
from typing import Optional, List, Tuple

import torch
import numpy as np


class DataBuffer:
    """
    In-memory ring buffer for storing training samples.
    Samples are tuples of (image_tensor, sensor_vector, label).

    Thread-safe for concurrent append (from inference loop)
    and batch retrieval (from FL training).
    """

    def __init__(self, max_size: int = 10000, save_dir: Optional[str] = None):
        self.max_size = max_size
        self.save_dir = save_dir

        self._lock = threading.Lock()
        self._images: List[torch.Tensor] = []
        self._sensors: List[np.ndarray] = []
        self._labels: List[int] = []
        self._timestamps: List[float] = []
        self._write_index = 0

        if save_dir:
            os.makedirs(save_dir, exist_ok=True)

    def append(
        self,
        image: torch.Tensor,
        sensor: np.ndarray,
        label: int,
    ) -> None:
        """
        Add a training sample to the buffer.

        Args:
            image: Image tensor (3, 224, 224)
            sensor: Normalized sensor array (4,)
            label: 0 = Normal, 1 = Hazard
        """
        with self._lock:
            ts = time.time()
            if len(self._images) < self.max_size:
                self._images.append(image.cpu())
                self._sensors.append(sensor.copy())
                self._labels.append(label)
                self._timestamps.append(ts)
            else:
                # Ring buffer: overwrite oldest
                idx = self._write_index % self.max_size
                self._images[idx] = image.cpu()
                self._sensors[idx] = sensor.copy()
                self._labels[idx] = label
                self._timestamps[idx] = ts

            self._write_index += 1

    def get_batch(
        self, batch_size: int, shuffle: bool = True
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """
        Sample a random batch from the buffer.

        Returns:
            Tuple of (images, sensors, labels) tensors, or None if buffer is empty.
            - images: (B, 3, 224, 224)
            - sensors: (B, 4)
            - labels: (B, 1)
        """
        with self._lock:
            size = len(self._images)
            if size == 0:
                return None

            batch_size = min(batch_size, size)

            if shuffle:
                indices = np.random.choice(size, batch_size, replace=False)
            else:
                indices = list(range(batch_size))

            images = torch.stack([self._images[i] for i in indices])
            sensors = torch.tensor(
                np.array([self._sensors[i] for i in indices]),
                dtype=torch.float32,
            )
            labels = torch.tensor(
                [[self._labels[i]] for i in indices],
                dtype=torch.float32,
            )

            return images, sensors, labels

    def get_all(self) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Get all data in the buffer as tensors."""
        with self._lock:
            if not self._images:
                return None

            images = torch.stack(self._images)
            sensors = torch.tensor(
                np.array(self._sensors), dtype=torch.float32
            )
            labels = torch.tensor(
                [[l] for l in self._labels], dtype=torch.float32
            )
            return images, sensors, labels

    def trim_to_window(self, window_seconds: float) -> int:
        """
        Remove samples older than `window_seconds` ago.
        Returns the number of removed samples.
        """
        cutoff = time.time() - window_seconds

        with self._lock:
            original_size = len(self._images)

            # Find indices to keep
            keep_indices = [
                i for i, ts in enumerate(self._timestamps) if ts >= cutoff
            ]

            if len(keep_indices) == original_size:
                return 0

            self._images = [self._images[i] for i in keep_indices]
            self._sensors = [self._sensors[i] for i in keep_indices]
            self._labels = [self._labels[i] for i in keep_indices]
            self._timestamps = [self._timestamps[i] for i in keep_indices]

            removed = original_size - len(keep_indices)
            return removed

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._images)

    @property
    def label_distribution(self) -> dict:
        """Return count of each label."""
        with self._lock:
            normal = self._labels.count(0)
            hazard = self._labels.count(1)
            return {"normal": normal, "hazard": hazard}

    def save_to_disk(self) -> None:
        """Persist current buffer to disk."""
        if not self.save_dir:
            return

        with self._lock:
            if not self._images:
                return

            path = os.path.join(self.save_dir, f"buffer_{int(time.time())}.pt")
            data = {
                "images": torch.stack(self._images),
                "sensors": np.array(self._sensors),
                "labels": self._labels,
                "timestamps": self._timestamps,
            }
            torch.save(data, path)
            print(f"[DataBuffer] Saved {len(self._images)} samples to {path}")

    def load_from_disk(self, path: str) -> int:
        """Load samples from a saved buffer file. Returns count loaded."""
        data = torch.load(path, weights_only=False)
        count = 0

        images = data["images"]
        sensors = data["sensors"]
        labels = data["labels"]

        for i in range(len(labels)):
            self.append(images[i], sensors[i], labels[i])
            count += 1

        print(f"[DataBuffer] Loaded {count} samples from {path}")
        return count
