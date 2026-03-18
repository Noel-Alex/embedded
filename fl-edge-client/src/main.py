"""
Main Orchestrator — FL Edge Client Entry Point

Coordinates:
1. Sensor data subscriber (ZMQ from Rust daemon)
2. Camera capture (background thread)
3. Inference engine (main thread)
4. Federated learning client (periodic background thread)
5. Data buffer (shared training data store)
"""

import os
import sys
import signal
import time
import threading
from pathlib import Path

import yaml
import torch

from .model import MultimodalHazardNet, get_model, save_checkpoint, load_checkpoint
from .camera import CameraCapture
from .sensor_sub import SensorSubscriber
from .alert_pub import AlertPublisher
from .inference import InferenceEngine
from .data_buffer import DataBuffer
from .preprocessing import SensorNormalizer
from .fl_client import start_fl_client


def load_config(path: str = "config.yaml") -> dict:
    """Load YAML configuration."""
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main():
    """Entry point for the FL edge client."""

    print("╔═════════════════════════════════════════════════╗")
    print("║  FL Edge Client v0.1.0 — Multimodal Hazard AI  ║")
    print("╚═════════════════════════════════════════════════╝")

    # ─── Load Configuration ──────────────────────────────────────────────────

    config_path = os.environ.get("FL_CONFIG", "config.yaml")
    config = load_config(config_path)
    print(f"[Main] Configuration loaded from {config_path}")

    # ─── Device Setup ────────────────────────────────────────────────────────

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Main] Using device: {device}")

    # ─── Model ───────────────────────────────────────────────────────────────

    model = get_model(device)
    checkpoint_path = config.get("model", {}).get("checkpoint_path", "checkpoints/model.pt")

    if os.path.exists(checkpoint_path):
        load_checkpoint(model, checkpoint_path, device)
        print(f"[Main] Loaded model checkpoint from {checkpoint_path}")
    else:
        print("[Main] No checkpoint found — starting with fresh model")
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

    # ─── Sensor Normalizer ───────────────────────────────────────────────────

    norm_config = config.get("normalization", None)
    normalizer = SensorNormalizer(config=norm_config)
    print("[Main] Sensor normalizer initialized")

    # ─── Data Buffer ─────────────────────────────────────────────────────────

    data_config = config.get("data", {})
    data_buffer = DataBuffer(
        max_size=data_config.get("max_buffer_size", 10000),
        save_dir=data_config.get("save_dir", "data/collected"),
    )
    print(f"[Main] Data buffer initialized (max={data_buffer.max_size})")

    # ─── ZMQ Endpoints ───────────────────────────────────────────────────────

    zmq_config = config.get("zmq", {})
    sensor_endpoint = zmq_config.get("sensor_endpoint", "tcp://127.0.0.1:5555")
    alert_endpoint = zmq_config.get("alert_endpoint", "tcp://127.0.0.1:5556")

    # ─── Start Components ────────────────────────────────────────────────────

    sensor_sub = SensorSubscriber(endpoint=sensor_endpoint)
    sensor_sub.start()

    cam_config = config.get("camera", {})
    camera = CameraCapture(
        device_id=cam_config.get("device_id", 0),
        width=cam_config.get("width", 640),
        height=cam_config.get("height", 480),
        fps=cam_config.get("fps", 10),
        target_size=config.get("model", {}).get("input_image_size", 224),
    )
    camera.start()

    alert_pub = AlertPublisher(endpoint=alert_endpoint)

    # ─── Inference Engine ────────────────────────────────────────────────────

    engine = InferenceEngine(
        model=model,
        camera=camera,
        sensor_sub=sensor_sub,
        alert_pub=alert_pub,
        normalizer=normalizer,
        device=device,
        config=config,
    )

    # ─── Federated Learning Schedule ─────────────────────────────────────────

    fl_config = config.get("federated", {})
    fl_interval = fl_config.get("training_interval_hours", 24) * 3600  # Convert to seconds
    fl_server = fl_config.get("server_address", "10.0.0.1:8080")
    buffer_window = fl_config.get("buffer_hours", 24) * 3600

    fl_stop_event = threading.Event()

    def fl_training_loop():
        """Periodically connects to FL server for federated training rounds."""
        while not fl_stop_event.is_set():
            # Wait for the training interval
            fl_stop_event.wait(timeout=fl_interval)
            if fl_stop_event.is_set():
                break

            print("[FL Schedule] Starting federated training round...")

            # Trim buffer to window
            removed = data_buffer.trim_to_window(buffer_window)
            if removed > 0:
                print(f"[FL Schedule] Trimmed {removed} old samples from buffer")

            if data_buffer.size > 0:
                try:
                    start_fl_client(
                        model=model,
                        data_buffer=data_buffer,
                        device=device,
                        server_address=fl_server,
                        config=config,
                    )
                    # Save checkpoint after successful FL round
                    save_checkpoint(model, checkpoint_path)
                except Exception as e:
                    print(f"[FL Schedule] Error: {e}")
            else:
                print("[FL Schedule] Buffer empty, skipping round")

    fl_thread = threading.Thread(target=fl_training_loop, daemon=True)
    fl_thread.start()
    print(f"[Main] FL training scheduled every {fl_interval / 3600:.0f} hours")

    # ─── Data Collection (passive labeling) ──────────────────────────────────

    def collect_training_data():
        """
        Periodically stores inference samples into the training buffer.
        Uses the inference engine's alert state as an automatic label.
        """
        while not fl_stop_event.is_set():
            time.sleep(1.0)  # Collect at ~1Hz

            image = camera.get_tensor(augment=False)
            sensor = sensor_sub.get_latest_array()

            if image is not None and sensor is not None:
                sensor_normalized = normalizer.normalize(sensor, update_stats=False)
                label = 1 if engine.is_alert_active else 0
                data_buffer.append(image.squeeze(0), sensor_normalized, label)

    collect_thread = threading.Thread(target=collect_training_data, daemon=True)
    collect_thread.start()
    print("[Main] Passive data collection started")

    # ─── Graceful Shutdown ───────────────────────────────────────────────────

    def shutdown(sig, frame):
        print("\n[Main] Shutdown signal received...")
        engine.stop()
        fl_stop_event.set()

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    # ─── Run Inference (blocks) ──────────────────────────────────────────────

    print("[Main] All systems ready — entering inference loop")
    print("=" * 50)

    try:
        engine.run()
    except KeyboardInterrupt:
        pass
    finally:
        # ─── Cleanup ─────────────────────────────────────────────────────
        print("[Main] Cleaning up...")
        fl_stop_event.set()
        camera.stop()
        sensor_sub.stop()
        alert_pub.close()

        # Save data buffer and model
        data_buffer.save_to_disk()
        save_checkpoint(model, checkpoint_path)

        print("[Main] FL Edge Client stopped.")


if __name__ == "__main__":
    main()
