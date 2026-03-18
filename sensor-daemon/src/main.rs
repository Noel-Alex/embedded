mod bme688;
mod config;
mod filter;
mod gpio_actuator;
mod ipc;

use config::Config;
use filter::SensorFilterBank;
use gpio_actuator::GpioActuator;
use ipc::{AlertCommand, AlertSubscriber, SensorPublisher};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Initialize logger
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info"))
        .format_timestamp_millis()
        .init();

    log::info!("╔════════════════════════════════════════════╗");
    log::info!("║   Sensor Daemon v0.1.0 — Starting up...   ║");
    log::info!("╚════════════════════════════════════════════╝");

    // Load configuration
    let config = Config::load_default();
    log::info!("Configuration loaded: polling at {}Hz, EMA α={}", 
        config.polling.rate_hz, config.polling.alpha);

    // ─── Initialize Hardware ─────────────────────────────────────────────────

    // BME688 sensor via I2C
    let mut sensor = bme688::Bme688::new(
        config.i2c.bus,
        config.i2c.bme688_address,
        config.bme688.clone(),
    )?;
    log::info!("BME688 sensor initialized");

    // GPIO actuator (relay + buzzer)
    let mut actuator = GpioActuator::new(&config.gpio)?;

    // EMA filter bank
    let mut filters = SensorFilterBank::new(config.polling.alpha);

    // ─── Initialize IPC ──────────────────────────────────────────────────────

    let mut publisher = SensorPublisher::new(&config.zmq).await?;
    let mut alert_sub = AlertSubscriber::new(&config.zmq).await?;

    // ─── Graceful Shutdown ───────────────────────────────────────────────────

    let running = Arc::new(AtomicBool::new(true));
    let r = running.clone();
    ctrlc::set_handler(move || {
        log::info!("Shutdown signal received");
        r.store(false, Ordering::SeqCst);
    })?;

    // ─── Main Polling Loop ───────────────────────────────────────────────────

    let poll_interval = Duration::from_micros(1_000_000 / config.polling.rate_hz as u64);
    let alert_check_interval = Duration::from_millis(50);
    let mut poll_count: u64 = 0;

    log::info!("Entering main loop (poll interval: {:?})", poll_interval);

    while running.load(Ordering::SeqCst) {
        let loop_start = tokio::time::Instant::now();

        // ── Read sensor ──────────────────────────────────────────────────
        match sensor.read_forced() {
            Ok(reading) => {
                // Apply EMA filtering
                let (temp, hum, press, gas) = filters.update(
                    reading.temperature,
                    reading.humidity,
                    reading.pressure,
                    reading.gas_resistance,
                );

                // Publish filtered data via ZMQ
                if let Err(e) = publisher
                    .publish(temp, hum, press, gas, reading.gas_valid)
                    .await
                {
                    log::error!("Failed to publish sensor data: {}", e);
                }

                // Periodic status log (every ~10 seconds)
                poll_count += 1;
                if poll_count % (config.polling.rate_hz as u64 * 10) == 0 {
                    log::info!(
                        "Status: T={:.1}°C H={:.1}% P={:.1}hPa G={:.0}Ω [{}]",
                        temp,
                        hum,
                        press / 100.0, // Pa → hPa
                        gas,
                        if reading.gas_valid { "OK" } else { "INVALID" }
                    );
                }
            }
            Err(e) => {
                log::error!("Sensor read error: {}", e);
                // Continue running; transient I2C errors can happen
                tokio::time::sleep(Duration::from_millis(100)).await;
                continue;
            }
        }

        // ── Check for alert commands from Python ─────────────────────────
        if let Some(cmd) = alert_sub.try_receive(alert_check_interval).await {
            match cmd.command.as_str() {
                AlertCommand::ACTIVATE => actuator.activate_alert(),
                AlertCommand::DEACTIVATE => actuator.deactivate_alert(),
                other => log::warn!("Unknown alert command: {}", other),
            }
        }

        // ── Check alert timeout ──────────────────────────────────────────
        actuator.check_timeout();

        // ── Maintain polling rate ────────────────────────────────────────
        let elapsed = loop_start.elapsed();
        if elapsed < poll_interval {
            tokio::time::sleep(poll_interval - elapsed).await;
        }
    }

    // ─── Cleanup ─────────────────────────────────────────────────────────────
    log::info!("Shutting down gracefully...");
    actuator.deactivate_alert();
    log::info!("Sensor daemon stopped.");

    Ok(())
}
