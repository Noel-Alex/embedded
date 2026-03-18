use serde::Deserialize;
use std::fs;

/// Top-level daemon configuration, loaded from config.toml
#[derive(Debug, Deserialize, Clone)]
pub struct Config {
    pub i2c: I2cConfig,
    pub polling: PollingConfig,
    pub gpio: GpioConfig,
    pub zmq: ZmqConfig,
    pub bme688: Bme688Config,
}

#[derive(Debug, Deserialize, Clone)]
pub struct I2cConfig {
    /// I2C bus number (typically 1 on Raspberry Pi)
    pub bus: u8,
    /// BME688 I2C slave address (0x76 or 0x77)
    pub bme688_address: u16,
}

#[derive(Debug, Deserialize, Clone)]
pub struct PollingConfig {
    /// Sensor polling rate in Hz
    pub rate_hz: u32,
    /// EMA smoothing factor (0.0 to 1.0)
    pub alpha: f64,
}

#[derive(Debug, Deserialize, Clone)]
pub struct GpioConfig {
    /// BCM pin number for the relay module
    pub relay_pin: u8,
    /// BCM pin number for the buzzer
    pub buzzer_pin: u8,
    /// Auto-silence timeout in seconds (0 = disabled)
    pub alert_timeout_secs: u64,
}

#[derive(Debug, Deserialize, Clone)]
pub struct ZmqConfig {
    /// ZeroMQ PUB endpoint for sensor data
    pub pub_endpoint: String,
    /// ZeroMQ SUB endpoint for alert commands
    pub sub_endpoint: String,
}

#[derive(Debug, Deserialize, Clone)]
pub struct Bme688Config {
    /// Temperature oversampling factor
    pub temp_oversampling: u8,
    /// Humidity oversampling factor
    pub humidity_oversampling: u8,
    /// Pressure oversampling factor
    pub pressure_oversampling: u8,
    /// Gas heater target temperature in °C
    pub heater_temp_c: u16,
    /// Gas heater duration in milliseconds
    pub heater_duration_ms: u16,
}

impl Config {
    /// Load configuration from a TOML file
    pub fn load(path: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let contents = fs::read_to_string(path)?;
        let config: Config = toml::from_str(&contents)?;
        Ok(config)
    }

    /// Load from default path, falling back to built-in defaults
    pub fn load_default() -> Self {
        Self::load("config.toml").unwrap_or_else(|e| {
            log::warn!("Failed to load config.toml ({}), using defaults", e);
            Self::defaults()
        })
    }

    /// Built-in default configuration
    pub fn defaults() -> Self {
        Config {
            i2c: I2cConfig {
                bus: 1,
                bme688_address: 0x76,
            },
            polling: PollingConfig {
                rate_hz: 10,
                alpha: 0.3,
            },
            gpio: GpioConfig {
                relay_pin: 17,
                buzzer_pin: 27,
                alert_timeout_secs: 60,
            },
            zmq: ZmqConfig {
                pub_endpoint: "tcp://127.0.0.1:5555".to_string(),
                sub_endpoint: "tcp://127.0.0.1:5556".to_string(),
            },
            bme688: Bme688Config {
                temp_oversampling: 4,
                humidity_oversampling: 2,
                pressure_oversampling: 4,
                heater_temp_c: 320,
                heater_duration_ms: 150,
            },
        }
    }
}
