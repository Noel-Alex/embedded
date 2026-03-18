use rppal::i2c::I2c;
use std::thread;
use std::time::Duration;

use crate::config::Bme688Config;

// ─── BME688 Register Addresses ───────────────────────────────────────────────

const REG_CHIP_ID: u8 = 0xD0;
const REG_RESET: u8 = 0xE0;
const REG_CTRL_HUM: u8 = 0x72;
const REG_CTRL_MEAS: u8 = 0x74;
const REG_CTRL_GAS_1: u8 = 0x71;
const REG_CTRL_GAS_0: u8 = 0x70;

// Gas heater registers
const REG_GAS_WAIT_0: u8 = 0x64;
const REG_RES_HEAT_0: u8 = 0x5A;

// Data registers (forced mode)
const REG_MEAS_STATUS: u8 = 0x1D;
const REG_PRESS_MSB: u8 = 0x1F;
const REG_TEMP_MSB: u8 = 0x22;
const REG_HUM_MSB: u8 = 0x25;
const REG_GAS_MSB: u8 = 0x2A;

// Calibration data registers
const REG_PAR_T1_LSB: u8 = 0xE9;
const REG_PAR_T2_LSB: u8 = 0x8A;
const REG_PAR_T3: u8 = 0x8C;
const REG_PAR_P1_LSB: u8 = 0x8E;
const REG_PAR_P2_LSB: u8 = 0x90;
const REG_PAR_P3: u8 = 0x92;
const REG_PAR_P4_LSB: u8 = 0x94;
const REG_PAR_P5_LSB: u8 = 0x96;
const REG_PAR_P6: u8 = 0x99;
const REG_PAR_P7: u8 = 0x98;
const REG_PAR_P8_LSB: u8 = 0x9C;
const REG_PAR_P9_LSB: u8 = 0x9E;
const REG_PAR_P10: u8 = 0xA0;
const REG_PAR_H1_MSB: u8 = 0xE3;
const REG_PAR_H1_LSB: u8 = 0xE2; // shared nibble with H2
const REG_PAR_H2_MSB: u8 = 0xE1;
const REG_PAR_H3: u8 = 0xE4;
const REG_PAR_H4: u8 = 0xE5;
const REG_PAR_H5: u8 = 0xE6;
const REG_PAR_H6: u8 = 0xE7;
const REG_PAR_H7: u8 = 0xE8;
const REG_PAR_GH1: u8 = 0xED;
const REG_PAR_GH2_LSB: u8 = 0xEB;
const REG_PAR_GH3: u8 = 0xEE;
const REG_RES_HEAT_RANGE: u8 = 0x02;
const REG_RES_HEAT_VAL: u8 = 0x00;
const REG_RANGE_SW_ERR: u8 = 0x04;

const CHIP_ID_BME688: u8 = 0x61;
const SOFT_RESET_CMD: u8 = 0xB6;

// ─── Data Structures ─────────────────────────────────────────────────────────

/// Raw sensor reading from the BME688
#[derive(Debug, Clone)]
pub struct Bme688Reading {
    /// Temperature in degrees Celsius
    pub temperature: f64,
    /// Relative humidity in percent
    pub humidity: f64,
    /// Atmospheric pressure in hectopascals (hPa)
    pub pressure: f64,
    /// Gas resistance in Ohms (higher = cleaner air)
    pub gas_resistance: f64,
    /// Whether the gas reading is valid (heater was stable)
    pub gas_valid: bool,
}

/// Calibration coefficients read from the sensor's NVM
#[derive(Debug, Default)]
struct CalibrationData {
    // Temperature
    par_t1: u16,
    par_t2: i16,
    par_t3: i8,
    // Pressure
    par_p1: u16,
    par_p2: i16,
    par_p3: i8,
    par_p4: i16,
    par_p5: i16,
    par_p6: i8,
    par_p7: i8,
    par_p8: i16,
    par_p9: i16,
    par_p10: u8,
    // Humidity
    par_h1: u16,
    par_h2: u16,
    par_h3: i8,
    par_h4: i8,
    par_h5: i8,
    par_h6: u8,
    par_h7: i8,
    // Gas
    par_gh1: i8,
    par_gh2: i16,
    par_gh3: i8,
    res_heat_range: u8,
    res_heat_val: i8,
    range_sw_err: i8,
}

/// BME688 driver communicating over I2C
pub struct Bme688 {
    i2c: I2c,
    calib: CalibrationData,
    config: Bme688Config,
    t_fine: f64,
}

// ─── Gas resistance lookup tables ────────────────────────────────────────────

const GAS_RANGE_LOOKUP_1: [f64; 16] = [
    1.0, 1.0, 1.0, 1.0, 1.0, 0.99, 1.0, 0.992,
    1.0, 1.0, 0.998, 0.995, 1.0, 0.99, 1.0, 1.0,
];

const GAS_RANGE_LOOKUP_2: [f64; 16] = [
    8000000.0, 4000000.0, 2000000.0, 1000000.0,
    499500.4995, 248262.1648, 125000.0, 63004.03226,
    31281.28128, 15625.0, 7812.5, 3906.25,
    1953.125, 976.5625, 488.28125, 244.140625,
];

impl Bme688 {
    /// Initialize the BME688 sensor on the given I2C bus and address.
    pub fn new(bus: u8, address: u16, config: Bme688Config) -> Result<Self, Box<dyn std::error::Error>> {
        let mut i2c = I2c::with_bus(bus)?;
        i2c.set_slave_address(address)?;

        let mut sensor = Bme688 {
            i2c,
            calib: CalibrationData::default(),
            config,
            t_fine: 0.0,
        };

        sensor.verify_chip_id()?;
        sensor.soft_reset()?;
        sensor.read_calibration_data()?;

        log::info!(
            "BME688 initialized on I2C bus {} at address 0x{:02X}",
            bus,
            address
        );

        Ok(sensor)
    }

    /// Verify the sensor chip ID
    fn verify_chip_id(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        let chip_id = self.read_byte(REG_CHIP_ID)?;
        if chip_id != CHIP_ID_BME688 {
            return Err(format!(
                "Unexpected chip ID: 0x{:02X} (expected 0x{:02X})",
                chip_id, CHIP_ID_BME688
            )
            .into());
        }
        Ok(())
    }

    /// Perform a soft reset
    fn soft_reset(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        self.write_byte(REG_RESET, SOFT_RESET_CMD)?;
        thread::sleep(Duration::from_millis(10));
        Ok(())
    }

    /// Read all calibration coefficients from NVM
    fn read_calibration_data(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        // Temperature calibration
        self.calib.par_t1 = self.read_u16_le(REG_PAR_T1_LSB)?;
        self.calib.par_t2 = self.read_i16_le(REG_PAR_T2_LSB)?;
        self.calib.par_t3 = self.read_byte(REG_PAR_T3)? as i8;

        // Pressure calibration
        self.calib.par_p1 = self.read_u16_le(REG_PAR_P1_LSB)?;
        self.calib.par_p2 = self.read_i16_le(REG_PAR_P2_LSB)?;
        self.calib.par_p3 = self.read_byte(REG_PAR_P3)? as i8;
        self.calib.par_p4 = self.read_i16_le(REG_PAR_P4_LSB)?;
        self.calib.par_p5 = self.read_i16_le(REG_PAR_P5_LSB)?;
        self.calib.par_p6 = self.read_byte(REG_PAR_P6)? as i8;
        self.calib.par_p7 = self.read_byte(REG_PAR_P7)? as i8;
        self.calib.par_p8 = self.read_i16_le(REG_PAR_P8_LSB)?;
        self.calib.par_p9 = self.read_i16_le(REG_PAR_P9_LSB)?;
        self.calib.par_p10 = self.read_byte(REG_PAR_P10)?;

        // Humidity calibration (note: H1 and H2 share a register byte)
        let h1_msb = self.read_byte(REG_PAR_H1_MSB)? as u16;
        let h1_h2_lsb = self.read_byte(REG_PAR_H1_LSB)?;
        self.calib.par_h1 = (h1_msb << 4) | ((h1_h2_lsb & 0x0F) as u16);

        let h2_msb = self.read_byte(REG_PAR_H2_MSB)? as u16;
        self.calib.par_h2 = (h2_msb << 4) | ((h1_h2_lsb >> 4) as u16);

        self.calib.par_h3 = self.read_byte(REG_PAR_H3)? as i8;
        self.calib.par_h4 = self.read_byte(REG_PAR_H4)? as i8;
        self.calib.par_h5 = self.read_byte(REG_PAR_H5)? as i8;
        self.calib.par_h6 = self.read_byte(REG_PAR_H6)?;
        self.calib.par_h7 = self.read_byte(REG_PAR_H7)? as i8;

        // Gas calibration
        self.calib.par_gh1 = self.read_byte(REG_PAR_GH1)? as i8;
        self.calib.par_gh2 = self.read_i16_le(REG_PAR_GH2_LSB)?;
        self.calib.par_gh3 = self.read_byte(REG_PAR_GH3)? as i8;

        // Heater calibration
        let rhr = self.read_byte(REG_RES_HEAT_RANGE)?;
        self.calib.res_heat_range = (rhr >> 4) & 0x03;
        self.calib.res_heat_val = self.read_byte(REG_RES_HEAT_VAL)? as i8;
        let rswe = self.read_byte(REG_RANGE_SW_ERR)?;
        self.calib.range_sw_err = ((rswe & 0xF0) as i8) >> 4;

        log::debug!("BME688 calibration data loaded");
        Ok(())
    }

    /// Perform a single forced-mode measurement and return the reading.
    pub fn read_forced(&mut self) -> Result<Bme688Reading, Box<dyn std::error::Error>> {
        // Configure gas heater
        self.configure_heater()?;

        // Set oversampling: humidity
        let osrs_h = self.oversampling_bits(self.config.humidity_oversampling);
        self.write_byte(REG_CTRL_HUM, osrs_h)?;

        // Enable gas measurement, select heater profile 0
        self.write_byte(REG_CTRL_GAS_0, 0x00)?; // no heater off
        self.write_byte(REG_CTRL_GAS_1, 0x10 | 0x00)?; // run_gas = 1, nb_conv = 0

        // Set oversampling: temp and pressure, trigger forced mode
        let osrs_t = self.oversampling_bits(self.config.temp_oversampling);
        let osrs_p = self.oversampling_bits(self.config.pressure_oversampling);
        let ctrl_meas = (osrs_t << 5) | (osrs_p << 2) | 0x01; // mode = forced (0x01)
        self.write_byte(REG_CTRL_MEAS, ctrl_meas)?;

        // Wait for measurement to complete
        self.wait_for_measurement()?;

        // Read raw ADC data
        let (temp, hum, press, gas_res, gas_valid) = self.read_raw_data()?;

        Ok(Bme688Reading {
            temperature: temp,
            humidity: hum,
            pressure: press,
            gas_resistance: gas_res,
            gas_valid,
        })
    }

    /// Configure the gas heater for the measurement
    fn configure_heater(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        let ambient_temp = 25; // Assume 25°C ambient for heater calculation
        let res_heat = self.calc_res_heat(self.config.heater_temp_c, ambient_temp);
        let gas_wait = self.calc_gas_wait(self.config.heater_duration_ms);

        self.write_byte(REG_RES_HEAT_0, res_heat)?;
        self.write_byte(REG_GAS_WAIT_0, gas_wait)?;
        Ok(())
    }

    /// Wait for the forced measurement to complete (polling meas_status)
    fn wait_for_measurement(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        let timeout = Duration::from_millis(500);
        let start = std::time::Instant::now();

        loop {
            let status = self.read_byte(REG_MEAS_STATUS)?;
            let new_data = (status & 0x80) != 0;
            let measuring = (status & 0x20) != 0;
            let gas_measuring = (status & 0x40) != 0;

            if new_data && !measuring && !gas_measuring {
                return Ok(());
            }

            if start.elapsed() > timeout {
                return Err("BME688 measurement timeout".into());
            }

            thread::sleep(Duration::from_millis(5));
        }
    }

    /// Read raw ADC values and apply calibration compensation
    fn read_raw_data(&mut self) -> Result<(f64, f64, f64, f64, bool), Box<dyn std::error::Error>> {
        // Read 15 bytes starting from pressure MSB
        let mut buf = [0u8; 15];
        self.i2c.block_read(REG_PRESS_MSB, &mut buf)?;

        // Pressure: bytes 0-2 (20-bit, MSB first)
        let adc_press = ((buf[0] as u32) << 12) | ((buf[1] as u32) << 4) | ((buf[2] as u32) >> 4);

        // Temperature: bytes 3-5 (20-bit, MSB first)
        let adc_temp = ((buf[3] as u32) << 12) | ((buf[4] as u32) << 4) | ((buf[5] as u32) >> 4);

        // Humidity: bytes 6-7 (16-bit, MSB first)
        let adc_hum = ((buf[6] as u16) << 8) | (buf[7] as u16);

        // Gas resistance: read from dedicated registers
        let gas_msb = self.read_byte(REG_GAS_MSB)?;
        let gas_lsb = self.read_byte(REG_GAS_MSB + 1)?;

        let adc_gas = ((gas_msb as u16) << 2) | ((gas_lsb & 0xC0) as u16 >> 6);
        let gas_range = gas_lsb & 0x0F;
        let gas_valid = (gas_lsb & 0x20) != 0;
        let heat_stab = (gas_lsb & 0x10) != 0;

        // Compensate readings using calibration data
        let temperature = self.compensate_temperature(adc_temp);
        let pressure = self.compensate_pressure(adc_press);
        let humidity = self.compensate_humidity(adc_hum);
        let gas_resistance = if gas_valid && heat_stab {
            self.compensate_gas(adc_gas, gas_range)
        } else {
            0.0
        };

        Ok((temperature, humidity, pressure, gas_resistance, gas_valid && heat_stab))
    }

    // ─── Compensation Algorithms (from Bosch BME68x datasheet) ───────────────

    fn compensate_temperature(&mut self, adc_temp: u32) -> f64 {
        let var1 = ((adc_temp as f64 / 16384.0) - (self.calib.par_t1 as f64 / 1024.0))
            * self.calib.par_t2 as f64;
        let var2 = ((adc_temp as f64 / 131072.0) - (self.calib.par_t1 as f64 / 8192.0))
            * ((adc_temp as f64 / 131072.0) - (self.calib.par_t1 as f64 / 8192.0))
            * (self.calib.par_t3 as f64 * 16.0);
        self.t_fine = var1 + var2;
        self.t_fine / 5120.0
    }

    fn compensate_pressure(&self, adc_press: u32) -> f64 {
        let mut var1 = (self.t_fine / 2.0) - 64000.0;
        let mut var2 = var1 * var1 * (self.calib.par_p6 as f64 / 131072.0);
        var2 += var1 * self.calib.par_p5 as f64 * 2.0;
        var2 = (var2 / 4.0) + (self.calib.par_p4 as f64 * 65536.0);
        var1 = (((self.calib.par_p3 as f64 * var1 * var1) / 16384.0)
            + (self.calib.par_p2 as f64 * var1))
            / 524288.0;
        var1 = (1.0 + (var1 / 32768.0)) * self.calib.par_p1 as f64;

        let mut press = 1048576.0 - adc_press as f64;
        if var1 == 0.0 {
            return 0.0;
        }
        press = ((press - (var2 / 4096.0)) * 6250.0) / var1;
        var1 = (self.calib.par_p9 as f64 * press * press) / 2147483648.0;
        var2 = press * (self.calib.par_p8 as f64 / 32768.0);
        let var3 = (press / 256.0)
            * (press / 256.0)
            * (press / 256.0)
            * (self.calib.par_p10 as f64 / 131072.0);

        press + (var1 + var2 + var3 + (self.calib.par_p7 as f64 * 128.0)) / 16.0
    }

    fn compensate_humidity(&self, adc_hum: u16) -> f64 {
        let temp_comp = self.t_fine / 5120.0;
        let var1 = adc_hum as f64
            - ((self.calib.par_h1 as f64 * 16.0)
                + ((self.calib.par_h3 as f64 / 2.0) * temp_comp));
        let var2 = var1
            * ((self.calib.par_h2 as f64 / 262144.0)
                * (1.0
                    + ((self.calib.par_h4 as f64 / 16384.0) * temp_comp)
                    + ((self.calib.par_h5 as f64 / 1048576.0) * temp_comp * temp_comp)));
        let var3 = self.calib.par_h6 as f64 / 16384.0;
        let var4 = self.calib.par_h7 as f64 / 2097152.0;
        let hum = var2 + ((var3 + (var4 * temp_comp)) * var2 * var2);

        hum.clamp(0.0, 100.0)
    }

    fn compensate_gas(&self, adc_gas: u16, gas_range: u8) -> f64 {
        let range_idx = gas_range as usize;
        if range_idx >= 16 {
            return 0.0;
        }

        let var1 = (1340.0 + 5.0 * self.calib.range_sw_err as f64)
            * GAS_RANGE_LOOKUP_1[range_idx];
        let gas_res = var1 * GAS_RANGE_LOOKUP_2[range_idx]
            / (adc_gas as f64 - 512.0 + var1);

        gas_res
    }

    // ─── Heater Calculations ─────────────────────────────────────────────────

    fn calc_res_heat(&self, target_temp: u16, ambient_temp: i32) -> u8 {
        let var1 = (self.calib.par_gh1 as f64 / 16.0) + 49.0;
        let var2 = ((self.calib.par_gh2 as f64 / 32768.0) * 0.0005) + 0.00235;
        let var3 = self.calib.par_gh3 as f64 / 1024.0;
        let var4 = var1 * (1.0 + (var2 * target_temp as f64));
        let var5 = var4 + (var3 * ambient_temp as f64);
        let res_heat = (3.4
            * ((var5
                * (4.0 / (4.0 + self.calib.res_heat_range as f64))
                * (1.0 / (1.0 + (self.calib.res_heat_val as f64 * 0.002))))
                - 25.0)) as u8;
        res_heat
    }

    fn calc_gas_wait(&self, duration_ms: u16) -> u8 {
        let mut factor: u8 = 0;
        let mut dur = duration_ms;

        if dur >= 0xFC0 {
            return 0xFF; // Maximum duration
        }

        while dur > 0x3F {
            dur /= 4;
            factor += 1;
        }

        (dur as u8) + (factor * 64)
    }

    /// Map oversampling factor to register bits
    fn oversampling_bits(&self, factor: u8) -> u8 {
        match factor {
            0 => 0b000,  // Skipped
            1 => 0b001,  // 1x
            2 => 0b010,  // 2x
            4 => 0b011,  // 4x
            8 => 0b100,  // 8x
            16 => 0b101, // 16x
            _ => 0b011,  // Default to 4x
        }
    }

    // ─── I2C Helpers ─────────────────────────────────────────────────────────

    fn read_byte(&mut self, reg: u8) -> Result<u8, Box<dyn std::error::Error>> {
        let mut buf = [0u8; 1];
        self.i2c.block_read(reg, &mut buf)?;
        Ok(buf[0])
    }

    fn read_u16_le(&mut self, reg: u8) -> Result<u16, Box<dyn std::error::Error>> {
        let mut buf = [0u8; 2];
        self.i2c.block_read(reg, &mut buf)?;
        Ok(u16::from_le_bytes(buf))
    }

    fn read_i16_le(&mut self, reg: u8) -> Result<i16, Box<dyn std::error::Error>> {
        let mut buf = [0u8; 2];
        self.i2c.block_read(reg, &mut buf)?;
        Ok(i16::from_le_bytes(buf))
    }

    fn write_byte(&mut self, reg: u8, value: u8) -> Result<(), Box<dyn std::error::Error>> {
        self.i2c.block_write(reg, &[value])?;
        Ok(())
    }
}
