"""
Data Collection Mode

Runs the camera and sensor subscriber, displaying frames and
sensor data in real-time. Press 'n' to label as Normal,
'h' to label as Hazard. Saves synchronized pairs to disk.
"""

import os
import time
import argparse
from pathlib import Path

import cv2
import torch
import numpy as np
from torchvision import transforms

# Add parent to path for imports
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.sensor_sub import SensorSubscriber
from src.preprocessing import SensorNormalizer


# ImageNet preprocessing
_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def main():
    parser = argparse.ArgumentParser(description="Collect labeled training data")
    parser.add_argument("--output", type=str, default="data/collected", help="Output directory")
    parser.add_argument("--sensor-endpoint", type=str, default="tcp://127.0.0.1:5555")
    parser.add_argument("--camera", type=int, default=0, help="Camera device ID")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    # Start sensor subscriber
    sensor_sub = SensorSubscriber(endpoint=args.sensor_endpoint)
    sensor_sub.start()

    normalizer = SensorNormalizer()

    # Open camera
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("ERROR: Cannot open camera")
        return

    images = []
    sensors = []
    labels = []
    sample_count = 0

    print("╔═══════════════════════════════════════╗")
    print("║  Data Collection Mode                 ║")
    print("║  Press 'n' = Normal, 'h' = Hazard     ║")
    print("║  Press 's' = Save, 'q' = Quit         ║")
    print("╚═══════════════════════════════════════╝")

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        # Get latest sensor data
        sensor_data = sensor_sub.get_latest()

        # Display frame with overlay
        display = frame.copy()
        if sensor_data:
            info = (f"T:{sensor_data.temperature:.1f}C "
                    f"H:{sensor_data.humidity:.1f}% "
                    f"G:{sensor_data.gas_resistance:.0f}R")
            cv2.putText(display, info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 0), 2)

        cv2.putText(display, f"Samples: {sample_count}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(display, "[n]Normal [h]Hazard [s]Save [q]Quit", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.imshow("Data Collection", display)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('n') or key == ord('h'):
            # Label and store sample
            label = 0 if key == ord('n') else 1
            label_name = "Normal" if label == 0 else "Hazard"

            # Process image
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img_tensor = _transform(frame_rgb)

            # Process sensor
            sensor_arr = sensor_sub.get_latest_array()
            if sensor_arr is not None:
                sensor_norm = normalizer.normalize(sensor_arr)

                images.append(img_tensor)
                sensors.append(sensor_norm)
                labels.append(label)
                sample_count += 1

                print(f"  [{label_name}] Sample #{sample_count} recorded")
            else:
                print("  WARNING: No sensor data available, skipping")

        elif key == ord('s'):
            # Save current collection
            if images:
                data = {
                    "images": torch.stack(images),
                    "sensors": np.array(sensors),
                    "labels": labels,
                }
                path = os.path.join(args.output, f"collection_{int(time.time())}.pt")
                torch.save(data, path)
                print(f"  Saved {len(labels)} samples to {path}")
            else:
                print("  No samples to save")

        elif key == ord('q'):
            break

    # Final save
    if images:
        data = {
            "images": torch.stack(images),
            "sensors": np.array(sensors),
            "labels": labels,
        }
        path = os.path.join(args.output, f"collection_{int(time.time())}.pt")
        torch.save(data, path)
        print(f"Final save: {len(labels)} samples to {path}")

    cap.release()
    cv2.destroyAllWindows()
    sensor_sub.stop()
    print("Data collection complete.")


if __name__ == "__main__":
    main()
