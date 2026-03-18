"""
ZeroMQ Alert Publisher

Sends alert commands (ACTIVATE / DEACTIVATE) back to the Rust daemon
to control the GPIO relay and buzzer.
"""

import json
import zmq


class AlertPublisher:
    """Publishes alert commands to the Rust sensor-daemon via ZMQ."""

    def __init__(self, endpoint: str = "tcp://127.0.0.1:5556"):
        self.endpoint = endpoint
        self._context = zmq.Context()
        self._socket = self._context.socket(zmq.PUB)
        self._socket.bind(self.endpoint)
        print(f"[AlertPub] Bound to {self.endpoint}")

    def activate_alert(self) -> None:
        """Send ACTIVATE_ALERT command to the Rust daemon."""
        self._send_command("ACTIVATE_ALERT")
        print("[AlertPub] ⚠ ALERT ACTIVATED")

    def deactivate_alert(self) -> None:
        """Send DEACTIVATE_ALERT command to the Rust daemon."""
        self._send_command("DEACTIVATE_ALERT")
        print("[AlertPub] Alert deactivated")

    def _send_command(self, command: str) -> None:
        """Send a JSON command message."""
        msg = json.dumps({"command": command})
        self._socket.send_string(msg)

    def close(self) -> None:
        """Clean up ZMQ resources."""
        self._socket.close()
        self._context.term()
        print("[AlertPub] Closed")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
