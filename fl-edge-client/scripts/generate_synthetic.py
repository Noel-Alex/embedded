"""
Synthetic Data Generator

Generates fake training data for testing the full pipeline
without real hardware. Creates pairs of:
  - Images: random noise / colored overlays
  - Sensor data: nominal or elevated ranges
  - Labels: 0 (normal) or 1 (hazard)
"""

import os
import argparse
from pathlib import Path

import torch
import numpy as np
from torchvision import transforms
from PIL import Image, ImageFilter


def generate_normal_image() -> np.ndarray:
    """Generate a 'normal' scene: bluish/greenish random noise."""
    img = np.random.randint(20, 120, (224, 224, 3), dtype=np.uint8)
    # Add slight blue/green tint (indoor scene simulation)
    img[:, :, 0] = np.clip(img[:, :, 0] * 0.6, 0, 255)  # Less red
    img[:, :, 1] = np.clip(img[:, :, 1] * 0.9, 0, 255)  # Some green
    img[:, :, 2] = np.clip(img[:, :, 2] * 1.1, 0, 255)  # More blue
    return img


def generate_hazard_image() -> np.ndarray:
    """Generate a 'hazard' scene: orange/red overlay simulating fire glow."""
    img = np.random.randint(40, 180, (224, 224, 3), dtype=np.uint8)
    # Add fire-like orange/red overlay
    img[:, :, 0] = np.clip(img[:, :, 0] * 1.5 + 60, 0, 255)   # Strong red
    img[:, :, 1] = np.clip(img[:, :, 1] * 0.7 + 20, 0, 255)    # Some orange
    img[:, :, 2] = np.clip(img[:, :, 2] * 0.2, 0, 255)          # Very little blue

    # Add random bright spots (flame flickers)
    n_spots = np.random.randint(3, 10)
    for _ in range(n_spots):
        cx, cy = np.random.randint(20, 204, 2)
        r = np.random.randint(5, 25)
        y, x = np.ogrid[-r:r+1, -r:r+1]
        mask = x**2 + y**2 <= r**2
        y_coords = np.clip(cy + np.arange(-r, r+1), 0, 223)
        x_coords = np.clip(cx + np.arange(-r, r+1), 0, 223)
        for yi in y_coords:
            for xi in x_coords:
                if (yi - cy)**2 + (xi - cx)**2 <= r**2:
                    img[yi, xi, 0] = min(255, img[yi, xi, 0] + 80)
                    img[yi, xi, 1] = min(255, img[yi, xi, 1] + 40)

    return img.astype(np.uint8)


def generate_normal_sensor() -> np.ndarray:
    """Generate normal BME688 sensor readings."""
    return np.array([
        np.random.normal(25.0, 3.0),      # Temperature: ~25°C ± 3
        np.random.normal(50.0, 10.0),      # Humidity: ~50% ± 10
        np.random.normal(101325.0, 500.0), # Pressure: ~1013hPa ± 5
        np.random.normal(80000.0, 15000.0) # Gas resistance: high = clean air
    ], dtype=np.float32)


def generate_hazard_sensor() -> np.ndarray:
    """Generate hazardous BME688 sensor readings."""
    return np.array([
        np.random.normal(55.0, 10.0),      # Temperature: elevated ~55°C
        np.random.normal(30.0, 8.0),        # Humidity: lower
        np.random.normal(101325.0, 500.0),  # Pressure: roughly same
        np.random.normal(10000.0, 5000.0)   # Gas resistance: LOW = poor air quality
    ], dtype=np.float32)


# Image transform to match model preprocessing
_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


def generate_dataset(
    num_normal: int = 500,
    num_hazard: int = 500,
    output_dir: str = "data/synthetic",
) -> None:
    """
    Generate a synthetic training dataset.

    Args:
        num_normal: Number of normal samples
        num_hazard: Number of hazard samples
        output_dir: Directory to save the dataset
    """
    os.makedirs(output_dir, exist_ok=True)

    images = []
    sensors = []
    labels = []

    print(f"Generating {num_normal} normal samples...")
    for i in range(num_normal):
        img = generate_normal_image()
        tensor = _transform(img)
        sensor = generate_normal_sensor()
        images.append(tensor)
        sensors.append(sensor)
        labels.append(0)

    print(f"Generating {num_hazard} hazard samples...")
    for i in range(num_hazard):
        img = generate_hazard_image()
        tensor = _transform(img)
        sensor = generate_hazard_sensor()
        images.append(tensor)
        sensors.append(sensor)
        labels.append(1)

    # Shuffle
    indices = np.random.permutation(len(labels))
    images = [images[i] for i in indices]
    sensors = [sensors[i] for i in indices]
    labels = [labels[i] for i in indices]

    # Save
    data = {
        "images": torch.stack(images),
        "sensors": np.array(sensors),
        "labels": labels,
    }

    output_path = os.path.join(output_dir, "synthetic_dataset.pt")
    torch.save(data, output_path)

    print(f"Dataset saved to {output_path}")
    print(f"  Total samples: {len(labels)}")
    print(f"  Normal: {num_normal}, Hazard: {num_hazard}")
    print(f"  Image tensor shape: {data['images'].shape}")
    print(f"  Sensor array shape: {data['sensors'].shape}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic training data")
    parser.add_argument("--normal", type=int, default=500, help="Number of normal samples")
    parser.add_argument("--hazard", type=int, default=500, help="Number of hazard samples")
    parser.add_argument("--output", type=str, default="data/synthetic", help="Output directory")
    args = parser.parse_args()

    generate_dataset(args.normal, args.hazard, args.output)
