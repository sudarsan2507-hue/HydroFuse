# HydroFuse node: wiring, flashing, running

## Wiring (ESP32-S3, everything on 3.3 V)

| Part | Pin | ESP32-S3 |
|---|---|---|
| HW-290 (MPU6050 0x68, QMC5883L 0x0D, BMP180 0x77) | SDA / SCL | GPIO8 / GPIO9 |
| BME280 (temp + humidity + pressure, chip id 0x60) | SDA / SCL | GPIO8 / GPIO9 (same bus) |
| DHT11 *(optional fallback for humidity)* | DAT | GPIO41 |
| Capacitive soil probe 1 | AO | GPIO15 → stored as `node_01` |
| Capacitive soil probe 2 | AO | GPIO7 → stored as `node_02` |

The magnetometer sits behind the MPU6050; the firmware enables I2C bypass
before scanning, so it shows up at 0x0D.

**BME280 address:** the HW-290's BMP180 already uses **0x77**, so the BME280
must be at **0x76** (SDO tied to GND; the default on most breakout boards).
Without an HW-290 either address works. The firmware probes 0x76 then 0x77
and checks chip id 0x60, so a BMP280 (id 0x58, no humidity) is not mistaken
for a BME280. Wire VCC to **3.3 V**; most 5 V-labelled modules have a
regulator, but a bare 3.3 V-only chip is destroyed by 5 V.

**Which sensor is used:** when the BME280 answers, it supplies `temp_c`,
`humidity_pct` and `pressure_hpa`. If it is missing, or fails 3 reads in a
row, the node falls back to BMP180 (temp, pressure) + DHT11 (humidity), as in
firmware 1.1. STATUS reports the active source per value (`bme280`, `bmp180`,
`dht11` or `simulated`), and each DATA line carries `bme_ok` and `dht_ok`.

## Flash (no Arduino IDE needed)

```powershell
.venv\Scripts\python firmware\build_flash.py            # build + flash, auto-detects the board
.venv\Scripts\python firmware\build_flash.py --build-only
```

Uses the ESP32 Arduino core 2.0.14 already in `%LOCALAPPDATA%\Arduino15`.
**After flashing, press RST/EN once**: on this board a USB reset always lands
in download mode, so the new firmware only starts after a physical reset.

The board's original program is backed up in `firmware/backup/` (first 4 MB of
flash). Restore with:
`esptool --chip esp32s3 -p COM4 write_flash 0x0 firmware/backup/original_flash_0x0_4MB.bin`

## Run

```powershell
.venv\Scripts\python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. The server starts the USB serial bridge itself
(`hardware:` in config.yaml). It never toggles DTR/RTS, so restarting the
server does not reset the board.

## 3-step demo (dashboard → "3-step demo")

1. **Normal**: probes dry, hands off → `NORMAL`.
2. **Leak**: Start, dip probe 2 in water, press **BOOT** once (adds a 60 Hz
   leak-band tone on top of the real MPU6050 signal) → `LEAK`, probe 2 lit.
   Press BOOT again to stop the tone.
3. **Rain, not a leak**: wipe probes, tone off, Start, breathe on the BME280
   (or the DHT11 if no BME280 is fitted) for 3–4 s, then dip probe 1 → `RAIN`.

## Troubleshooting

Open the dashboard's **Live status** panel first: it shows every connection's live state and
what to check. Since firmware 1.4, I2C sensors connected or powered *after* boot are found
within 10 s (no reset), and a probe stuck near 0 V is reported as `no-signal`.

- **Dashboard shows "I2C bus stuck low"** (STATUS `"i2c_bus":"stuck_low"`): SDA
  (GPIO8) and/or SCL (GPIO9) read LOW at boot. Almost always a sensor board on
  the bus (HW-290, BME280) without power: check its **3.3 V and GND** wires,
  then make sure SDA/SCL are not touching GND. Firmware 1.3+ skips the I2C
  sensors in this state (their values are flagged `simulated`) so the soil
  probes and DHT11 keep reporting; earlier firmware froze before the first
  reading.
- **A soil probe reads ~0-100 raw while dry**: its AO wire is loose or shorted
  to GND (an unconnected ADC pin reads near zero, which the calibration treats
  as fully wet).
- **`dht_ok` stays false**: check the DHT11's VCC, GND and DATA (GPIO41).
