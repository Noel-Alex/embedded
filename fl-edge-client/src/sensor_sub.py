"""
ZeroMQ Sensor Data Subscriber

Subscribes to the Rust sensor-daemon's PUB socket and provides
the latest sensor reading in a thread-safe manner.
"""

import json
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

import zmq
import numpy as np


@dataclass
class SensorReading:
    """Parsed sensor data from the Rust daemon."""
    timestamp: str = ""
    temperature: float = 0.0
    humidity: float = 0.0
    pressure: float = 0.0
    gas_resistance: float = 0.0
    gas_valid: bool = False

    def to_array(self) -> np.ndarray:
        """Convert to a numpy array [temp, humidity, pressure, gas_resistance]."""
        return np.array([
            self.temperature,
            self.humidity,
            self.pressure,
            self.gas_resistance,
        ], dtype=np.float32)


class SensorSubscriber:
    """
    Background thread that subscribes to ZMQ sensor data
    and maintains the latest reading.
    """

    def __init__(self, endpoint: str = "tcp://127.0.0.1:5555"):
        self.endpoint = endpoint

        self._lock = threading.Lock()
        self._latest: Optional[SensorReading] = None
        self._reading_count: int = 0
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        """Start the background subscriber thread."""
        if self._running:
            return

        self._running = True
        self._thread = threading.Thread(target=self._subscribe_loop, daemon=True)
        self._thread.start()
        print(f"[SensorSub] Subscribing to {self.endpoint}")

    def stop(self) -> None:
        """Stop the background subscriber thread."""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        print("[SensorSub] Stopped")

    def _subscribe_loop(self) -> None:
        """Background thread: receives messages from ZMQ PUB socket."""
        context = zmq.Context()
        socket = context.socket(zmq.SUB)
        socket.connect(self.endpoint)
        socket.setsockopt_string(zmq.SUBSCRIBE, "")  # Subscribe to all

        # Set receive timeout so we can check _running flag periodically
        socket.setsockopt(zmq.RCVTIMEO, 500)  # 500ms timeout

        print(f"[SensorSub] Connected to {self.endpoint}")

        while self._running:
            try:
                msg = socket.recv_string()
                data = json.loads(msg)

                reading = SensorReading(
                    timestamp=data.get("timestamp", ""),
                    temperature=data.get("temperature", 0.0),
                    humidity=data.get("humidity", 0.0),
                    pressure=data.get("pressure", 0.0),
                    gas_resistance=data.get("gas_resistance", 0.0),
                    gas_valid=data.get("gas_valid", False),
                )

                with self._lock:
                    self._latest = reading
                    self._reading_count += 1

            except zmq.Again:
                # Timeout — no message available, continue loop
                continue
            except json.JSONDecodeError as e:
                print(f"[SensorSub] JSON parse error: {e}")
            except Exception as e:
                print(f"[SensorSub] Error: {e}")
                time.sleep(0.1)

        socket.close()
        context.term()

    def get_latest(self) -> Optional[SensorReading]:
        """Get the most recent sensor reading (thread-safe)."""
        with self._lock:
            return self._latest

    def get_latest_array(self) -> Optional[np.ndarray]:
        """Get the most recent sensor data as numpy array [temp, hum, press, gas]."""
        reading = self.get_latest()
        if reading is None:
            return None
        return reading.to_array()

    @property
    def reading_count(self) -> int:
        """Total number of readings received."""
        with self._lock:
            return self._reading_count

    @property
    def is_running(self) -> bool:
        return self._running

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.stop()
