# Embedded IoT Safety System

**Multimodal Hazard Detection with Federated Learning**

A privacy-preserving edge AI system that fuses BME688 environmental sensor data with Pi Camera visual input through a multimodal neural network, with federated model training via Flower.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     Raspberry Pi 5                          │
│                                                             │
│  ┌──────────────────┐    ZMQ (5555)    ┌─────────────────┐  │
│  │  sensor-daemon   │ ──────────────→  │  fl-edge-client │  │
│  │     (Rust)       │                  │    (Python)     │  │
│  │                  │  ←────────────── │                 │  │
│  │  • BME688 (I2C)  │    ZMQ (5556)    │  • PyTorch CNN  │  │
│  │  • EMA Filter    │    Alert Cmds    │  • MobileNetV3  │  │
│  │  • GPIO Relay    │                  │  • Camera (CV2) │  │
│  │  • Buzzer        │                  │  • Flower FL    │  │
│  └──────────────────┘                  └────────┬────────┘  │
│                                                 │           │
└─────────────────────────────────────────────────┼───────────┘
                                                  │ WireGuard
                                                  │ (weights)
┌─────────────────────────────────────────────────┼───────────┐
│                     Laptop                      │           │
│  ┌──────────────────────────────────────────────┴────────┐  │
│  │               fl-server (Python)                      │  │
│  │           Flower FedAvg Aggregation                   │  │
│  └───────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

## Hardware Required

| Component | Purpose |
|-----------|---------|
| Raspberry Pi 5 (8GB) | Edge compute |
| BME688 (Bosch) | Temperature, humidity, pressure, gas resistance (I2C) |
| Pi Camera V2 | Visual hazard detection (CSI-2) |
| 5V Relay Module | Alert actuation (GPIO) |
| Passive Buzzer | Audible alert (GPIO) |
| GL.iNet Beryl AX | IoT gateway / WireGuard VPN |
| Laptop | Federated learning server |

## Wiring

| BME688 Pin | Pi 5 Pin | Function |
|------------|----------|----------|
| VCC | Pin 1 (3.3V) | Power |
| GND | Pin 6 (GND) | Ground |
| SDA | Pin 3 (GPIO 2) | I2C Data |
| SCL | Pin 5 (GPIO 3) | I2C Clock |
| SDO | GND | Address = 0x76 |

| Module | Pi 5 Pin | Function |
|--------|----------|----------|
| Relay Signal | Pin 11 (GPIO 17) | Alert relay |
| Buzzer Signal | Pin 13 (GPIO 27) | Alert buzzer |
| Relay/Buzzer VCC | Pin 2 (5V) | Power |
| Relay/Buzzer GND | Pin 14 (GND) | Ground |

## Quick Start

### 1. Build the Rust Sensor Daemon (on Raspberry Pi)

```bash
# Install Rust
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

# Build
cd sensor-daemon
cargo build --release

# Test run
RUST_LOG=info ./target/release/sensor-daemon
```

### 2. Set Up the Python Edge Client (on Raspberry Pi)

```bash
cd fl-edge-client

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Generate synthetic data for initial testing
python scripts/generate_synthetic.py --normal 500 --hazard 500

# Run the client
python -m src.main
```

### 3. Start the FL Server (on Laptop)

```bash
cd fl-server

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Start the server
python -m src.server
```

### 4. Deploy as Services (on Raspberry Pi)

```bash
# Copy service files
sudo cp deploy/sensor-daemon.service /etc/systemd/system/
sudo cp deploy/fl-edge-client.service /etc/systemd/system/

# Install to /opt
sudo mkdir -p /opt/embedded
sudo cp -r sensor-daemon /opt/embedded/
sudo cp -r fl-edge-client /opt/embedded/

# Build the Rust daemon
cd /opt/embedded/sensor-daemon
cargo build --release

# Set up Python venv
cd /opt/embedded/fl-edge-client
python3 -m venv venv
./venv/bin/pip install -r requirements.txt

# Enable and start services
sudo systemctl daemon-reload
sudo systemctl enable sensor-daemon fl-edge-client
sudo systemctl start sensor-daemon fl-edge-client

# Check status
sudo systemctl status sensor-daemon fl-edge-client
```

### 5. Set Up WireGuard (see `deploy/router-setup.md`)

## Project Structure

```
├── sensor-daemon/              # Rust — hardware I/O daemon
│   ├── Cargo.toml
│   ├── config.toml
│   └── src/
│       ├── main.rs             # Daemon entry point
│       ├── bme688.rs           # I2C sensor driver
│       ├── filter.rs           # EMA low-pass filter
│       ├── gpio_actuator.rs    # Relay/buzzer control
│       ├── ipc.rs              # ZeroMQ PUB/SUB
│       └── config.rs           # Configuration
│
├── fl-edge-client/             # Python — AI & federated learning
│   ├── config.yaml
│   ├── requirements.txt
│   └── src/
│       ├── main.py             # Orchestrator
│       ├── model.py            # MultimodalHazardNet
│       ├── camera.py           # OpenCV capture
│       ├── sensor_sub.py       # ZMQ sensor subscriber
│       ├── alert_pub.py        # ZMQ alert publisher
│       ├── inference.py        # Inference engine
│       ├── data_buffer.py      # Training data buffer
│       ├── fl_client.py        # Flower FL client
│       └── preprocessing.py    # Data normalization
│
├── fl-server/                  # Python — federated aggregation
│   ├── config.yaml
│   └── src/server.py           # Flower FedAvg server
│
└── deploy/                     # Deployment configs
    ├── *.service               # systemd units
    ├── wireguard/              # VPN configs
    └── router-setup.md         # GL.iNet setup guide
```

## Model Architecture

```
Image (224×224×3)                    Sensor (4,)
      │                                 │
  MobileNetV3-Small                 Linear(4→16)
      │                              ReLU
  AvgPool → Flatten                Linear(16→32)
      │                              ReLU
  Linear(576→128)                     │
    ReLU                              │
      │                               │
      └──────── Concat ───────────────┘
                  │ (160)
            Linear(160→64)
                ReLU
              Dropout(0.3)
            Linear(64→1)
               Sigmoid
                  │
          Hazard Probability
```

## Configuration

All configuration is in YAML/TOML files — no hardcoded values:

- **Rust daemon**: `sensor-daemon/config.toml`
- **Python client**: `fl-edge-client/config.yaml`
- **FL server**: `fl-server/config.yaml`

## License

MIT
