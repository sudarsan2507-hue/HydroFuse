# HydroFuse node: wiring, flashing, running

## Wiring (ESP32-S3, everything on 3.3 V)

| Part | Pin | ESP32-S3 |
|---|---|---|
| HW-290 (MPU6050 0x68, QMC5883L 0x0D, BMP180 0x77) | SDA / SCL | GPIO8 / GPIO9 |
| DHT11 | DAT | GPIO4 |
| Capacitive soil probe 1 | AO | GPIO5 → stored as `node_01` |
| Capacitive soil probe 2 | AO | GPIO6 → stored as `node_02` |

The magnetometer sits behind the MPU6050; the firmware enables I2C bypass
before scanning, so it shows up at 0x0D.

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
3. **Rain, not a leak**: wipe probes, tone off, Start, breathe on the DHT11
   for 3–4 s, then dip probe 1 → `RAIN`.
