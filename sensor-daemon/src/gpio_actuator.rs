use rppal::gpio::{Gpio, OutputPin};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::config::GpioConfig;

/// Controls the relay module and buzzer via GPIO pins.
/// Provides alert activation/deactivation with auto-timeout.
pub struct GpioActuator {
    relay_pin: OutputPin,
    buzzer_pin: OutputPin,
    alert_active: Arc<AtomicBool>,
    alert_timeout: Duration,
    alert_start: Option<Instant>,
}

impl GpioActuator {
    /// Initialize GPIO pins for relay and buzzer control.
    pub fn new(config: &GpioConfig) -> Result<Self, Box<dyn std::error::Error>> {
        let gpio = Gpio::new()?;

        let relay_pin = gpio.get(config.relay_pin)?.into_output_low();
        let buzzer_pin = gpio.get(config.buzzer_pin)?.into_output_low();

        let timeout = if config.alert_timeout_secs > 0 {
            Duration::from_secs(config.alert_timeout_secs)
        } else {
            Duration::from_secs(u64::MAX) // Effectively no timeout
        };

        log::info!(
            "GPIO actuator initialized: relay=BCM{}, buzzer=BCM{}, timeout={}s",
            config.relay_pin,
            config.buzzer_pin,
            config.alert_timeout_secs
        );

        Ok(GpioActuator {
            relay_pin,
            buzzer_pin,
            alert_active: Arc::new(AtomicBool::new(false)),
            alert_timeout: timeout,
            alert_start: None,
        })
    }

    /// Activate the alert: set relay HIGH and buzzer HIGH.
    pub fn activate_alert(&mut self) {
        if !self.alert_active.load(Ordering::Relaxed) {
            log::warn!("⚠ ALERT ACTIVATED — Relay and buzzer ON");
            self.relay_pin.set_high();
            self.buzzer_pin.set_high();
            self.alert_active.store(true, Ordering::Relaxed);
            self.alert_start = Some(Instant::now());
        }
    }

    /// Deactivate the alert: set relay LOW and buzzer LOW.
    pub fn deactivate_alert(&mut self) {
        if self.alert_active.load(Ordering::Relaxed) {
            log::info!("Alert deactivated — Relay and buzzer OFF");
            self.relay_pin.set_low();
            self.buzzer_pin.set_low();
            self.alert_active.store(false, Ordering::Relaxed);
            self.alert_start = None;
        }
    }

    /// Check if the alert has exceeded the auto-timeout and silence if so.
    /// Should be called periodically from the main loop.
    pub fn check_timeout(&mut self) {
        if let Some(start) = self.alert_start {
            if start.elapsed() > self.alert_timeout {
                log::warn!("Alert auto-silenced after timeout");
                self.deactivate_alert();
            }
        }
    }

    /// Returns whether the alert is currently active.
    pub fn is_alert_active(&self) -> bool {
        self.alert_active.load(Ordering::Relaxed)
    }

    /// Get a thread-safe handle to the alert state (for reading from other threads).
    pub fn alert_state_handle(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.alert_active)
    }
}

impl Drop for GpioActuator {
    fn drop(&mut self) {
        // Safety: ensure outputs are LOW when the daemon exits
        self.relay_pin.set_low();
        self.buzzer_pin.set_low();
        log::info!("GPIO actuator dropped — all outputs LOW");
    }
}
