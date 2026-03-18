/// Exponential Moving Average (EMA) low-pass filter.
///
/// Smooths noisy sensor readings while preserving trends.
/// The filter equation is:
///   output[n] = α * input[n] + (1 - α) * output[n-1]
///
/// - α close to 1.0 = minimal filtering (fast response, more noise)
/// - α close to 0.0 = heavy filtering (slow response, less noise)
#[derive(Debug, Clone)]
pub struct EmaFilter {
    alpha: f64,
    state: Option<f64>,
}

impl EmaFilter {
    /// Create a new EMA filter with the given smoothing factor.
    ///
    /// # Arguments
    /// * `alpha` - Smoothing factor in range (0.0, 1.0].
    ///             Typical values for environmental sensors: 0.2 - 0.4
    ///
    /// # Panics
    /// Panics if alpha is not in (0.0, 1.0]
    pub fn new(alpha: f64) -> Self {
        assert!(
            alpha > 0.0 && alpha <= 1.0,
            "Alpha must be in range (0.0, 1.0], got {}",
            alpha
        );
        EmaFilter { alpha, state: None }
    }

    /// Apply the filter to a new sample, returning the smoothed value.
    pub fn update(&mut self, sample: f64) -> f64 {
        let filtered = match self.state {
            Some(prev) => self.alpha * sample + (1.0 - self.alpha) * prev,
            None => sample, // First sample: initialize directly
        };
        self.state = Some(filtered);
        filtered
    }

    /// Reset the filter state (next sample will re-initialize)
    pub fn reset(&mut self) {
        self.state = None;
    }

    /// Get the current filtered value, if any
    pub fn current(&self) -> Option<f64> {
        self.state
    }
}

/// A bank of EMA filters for multiple sensor channels.
/// Applies independent filtering to each channel (temp, humidity, pressure, gas).
pub struct SensorFilterBank {
    pub temperature: EmaFilter,
    pub humidity: EmaFilter,
    pub pressure: EmaFilter,
    pub gas_resistance: EmaFilter,
}

impl SensorFilterBank {
    /// Create a filter bank with the same alpha for all channels
    pub fn new(alpha: f64) -> Self {
        SensorFilterBank {
            temperature: EmaFilter::new(alpha),
            humidity: EmaFilter::new(alpha),
            pressure: EmaFilter::new(alpha),
            gas_resistance: EmaFilter::new(alpha),
        }
    }

    /// Apply filtering to all four sensor channels simultaneously.
    /// Returns (filtered_temp, filtered_humidity, filtered_pressure, filtered_gas)
    pub fn update(
        &mut self,
        temp: f64,
        humidity: f64,
        pressure: f64,
        gas_resistance: f64,
    ) -> (f64, f64, f64, f64) {
        (
            self.temperature.update(temp),
            self.humidity.update(humidity),
            self.pressure.update(pressure),
            self.gas_resistance.update(gas_resistance),
        )
    }

    /// Reset all filters
    pub fn reset(&mut self) {
        self.temperature.reset();
        self.humidity.reset();
        self.pressure.reset();
        self.gas_resistance.reset();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ema_initialization() {
        let mut filter = EmaFilter::new(0.3);
        assert_eq!(filter.current(), None);
        let result = filter.update(100.0);
        assert_eq!(result, 100.0); // First sample passes through
    }

    #[test]
    fn test_ema_smoothing() {
        let mut filter = EmaFilter::new(0.5);
        filter.update(100.0);
        let result = filter.update(200.0);
        // 0.5 * 200 + 0.5 * 100 = 150
        assert!((result - 150.0).abs() < 1e-10);
    }

    #[test]
    fn test_ema_convergence() {
        let mut filter = EmaFilter::new(0.3);
        // Feed constant value; filter should converge to it
        for _ in 0..100 {
            filter.update(42.0);
        }
        assert!((filter.current().unwrap() - 42.0).abs() < 1e-10);
    }

    #[test]
    #[should_panic]
    fn test_ema_invalid_alpha() {
        EmaFilter::new(0.0); // Should panic: alpha must be > 0
    }
}
