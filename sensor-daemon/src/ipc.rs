use chrono::Utc;
use serde::{Deserialize, Serialize};
use zeromq::{PubSocket, Socket, SubSocket, SocketRecv, SocketSend};

use crate::config::ZmqConfig;

// ─── Message Types ───────────────────────────────────────────────────────────

/// Sensor data payload published to the Python client
#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct SensorPayload {
    /// ISO 8601 UTC timestamp
    pub timestamp: String,
    /// Temperature in °C
    pub temperature: f64,
    /// Relative humidity in %
    pub humidity: f64,
    /// Atmospheric pressure in hPa
    pub pressure: f64,
    /// Gas resistance in Ohms
    pub gas_resistance: f64,
    /// Whether the gas reading is valid
    pub gas_valid: bool,
}

/// Alert command received from the Python client
#[derive(Debug, Serialize, Deserialize)]
pub struct AlertCommand {
    pub command: String,
}

impl AlertCommand {
    pub const ACTIVATE: &'static str = "ACTIVATE_ALERT";
    pub const DEACTIVATE: &'static str = "DEACTIVATE_ALERT";
}

// ─── Publisher (Sensor Data → Python) ────────────────────────────────────────

/// ZeroMQ PUB socket that publishes sensor data
pub struct SensorPublisher {
    socket: PubSocket,
}

impl SensorPublisher {
    /// Create and bind a PUB socket on the configured endpoint.
    pub async fn new(config: &ZmqConfig) -> Result<Self, Box<dyn std::error::Error>> {
        let mut socket = PubSocket::new();
        socket.bind(&config.pub_endpoint).await?;
        log::info!("ZMQ PUB socket bound to {}", config.pub_endpoint);

        // Small delay to let subscribers connect
        tokio::time::sleep(tokio::time::Duration::from_millis(100)).await;

        Ok(SensorPublisher { socket })
    }

    /// Publish a sensor reading as JSON.
    pub async fn publish(
        &mut self,
        temp: f64,
        humidity: f64,
        pressure: f64,
        gas_resistance: f64,
        gas_valid: bool,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let payload = SensorPayload {
            timestamp: Utc::now().to_rfc3339(),
            temperature: temp,
            humidity: humidity,
            pressure: pressure,
            gas_resistance: gas_resistance,
            gas_valid: gas_valid,
        };

        let json = serde_json::to_string(&payload)?;
        self.socket.send(json.into()).await?;

        log::trace!(
            "Published: T={:.1}°C H={:.1}% P={:.1}hPa G={:.0}Ω",
            temp,
            humidity,
            pressure,
            gas_resistance
        );

        Ok(())
    }
}

// ─── Subscriber (Alert Commands ← Python) ───────────────────────────────────

/// ZeroMQ SUB socket that receives alert commands from the Python client
pub struct AlertSubscriber {
    socket: SubSocket,
}

impl AlertSubscriber {
    /// Create and connect a SUB socket to the configured endpoint.
    pub async fn new(config: &ZmqConfig) -> Result<Self, Box<dyn std::error::Error>> {
        let mut socket = SubSocket::new();
        socket.connect(&config.sub_endpoint).await?;
        socket.subscribe("").await?; // Subscribe to all messages
        log::info!("ZMQ SUB socket connected to {}", config.sub_endpoint);

        Ok(AlertSubscriber { socket })
    }

    /// Attempt to receive an alert command (non-blocking with timeout).
    /// Returns None if no message is available within the timeout.
    pub async fn try_receive(
        &mut self,
        timeout: tokio::time::Duration,
    ) -> Option<AlertCommand> {
        match tokio::time::timeout(timeout, self.socket.recv()).await {
            Ok(Ok(msg)) => {
                let text = msg.try_into().ok()
                    .and_then(|s: String| Some(s))
                    .unwrap_or_default();

                match serde_json::from_str::<AlertCommand>(&text) {
                    Ok(cmd) => {
                        log::info!("Received alert command: {}", cmd.command);
                        Some(cmd)
                    }
                    Err(e) => {
                        log::warn!("Failed to parse alert command: {}", e);
                        None
                    }
                }
            }
            Ok(Err(e)) => {
                log::warn!("ZMQ receive error: {}", e);
                None
            }
            Err(_) => None, // Timeout — no message available
        }
    }
}
