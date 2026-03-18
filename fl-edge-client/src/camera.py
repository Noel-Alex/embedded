"""
Camera Capture Module

Thread-safe camera frame grabber using OpenCV.
Captures frames from Pi Camera V2 (via V4L2) and provides
the latest frame in normalized tensor format for the model.
"""

import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
from torchvision import transforms


class CameraCapture:
    """
    Continuously captures frames from the camera in a background thread.
    Provides latest-frame semantics (always returns the most recent frame).
    """

    # ImageNet normalization stats (used by MobileNetV3)
    IMAGENET_MEAN = [0.485, 0.456, 0.406]
    IMAGENET_STD = [0.229, 0.224, 0.225]

    def __init__(
        self,
        device_id: int = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 10,
        target_size: int = 224,
    ):
        self.device_id = device_id
        self.width = width
        self.height = height
        self.fps = fps
        self.target_size = target_size

        # Thread-safe frame storage
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._frame_count: int = 0
        self._running = False
        self._thread: Optional[threading.Thread] = None

        # Preprocessing transform (for inference)
        self._transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((target_size, target_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.IMAGENET_MEAN, std=self.IMAGENET_STD),
        ])

        # Training augmentation transform
        self._train_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((target_size, target_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.IMAGENET_MEAN, std=self.IMAGENET_STD),
        ])

    def start(self) -> None:
        """Start the background capture thread."""
        if self._running:
            return

        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        print(f"[Camera] Started capture on device {self.device_id} "
              f"({self.width}x{self.height} @ {self.fps}fps)")

    def stop(self) -> None:
        """Stop the background capture thread."""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        print("[Camera] Capture stopped")

    def _capture_loop(self) -> None:
        """Background thread: continuously captures frames."""
        cap = cv2.VideoCapture(self.device_id)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)

        if not cap.isOpened():
            print(f"[Camera] ERROR: Cannot open device {self.device_id}")
            self._running = False
            return

        while self._running:
            ret, frame = cap.read()
            if ret:
                # Convert BGR (OpenCV) to RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                with self._lock:
                    self._frame = frame_rgb
                    self._frame_count += 1
            else:
                print("[Camera] WARNING: Failed to grab frame, retrying...")
                time.sleep(0.1)

        cap.release()

    def get_raw_frame(self) -> Optional[np.ndarray]:
        """Get the latest raw RGB frame (H, W, 3) as a numpy array."""
        with self._lock:
            if self._frame is None:
                return None
            return self._frame.copy()

    def get_tensor(self, augment: bool = False) -> Optional[torch.Tensor]:
        """
        Get the latest frame as a preprocessed tensor (1, 3, 224, 224).

        Args:
            augment: If True, apply training augmentations.
        Returns:
            Preprocessed image tensor or None if no frame available.
        """
        frame = self.get_raw_frame()
        if frame is None:
            return None

        transform = self._train_transform if augment else self._transform
        tensor = transform(frame)  # (3, 224, 224)
        return tensor.unsqueeze(0)  # (1, 3, 224, 224)

    @property
    def frame_count(self) -> int:
        """Number of frames captured so far."""
        with self._lock:
            return self._frame_count

    @property
    def is_running(self) -> bool:
        return self._running

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.stop()
