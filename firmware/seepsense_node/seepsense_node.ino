// HydroFuse ground node firmware (ESP32-S3, Arduino core 2.0.x).
//
// Wiring (see firmware/WIRING.md):
//   HW-290 (MPU6050 + HMC5883L/QMC5883L + BMP180)  SDA=GPIO8  SCL=GPIO9
//   BME280 (temp + humidity + pressure), same bus  SDA=GPIO8  SCL=GPIO9
//     -> address 0x76 (SDO to GND) when the HW-290 is fitted: its BMP180 owns 0x77
//   DHT11 data (optional fallback humidity)        GPIO41
//   Capacitive soil probe 1 (AO)                   GPIO15 (ADC2_CH4)
//   Capacitive soil probe 2 (AO)                   GPIO7  (ADC1_CH6)
//   Everything on 3.3 V.
//
// Every READING_INTERVAL_MS it prints over the USB serial port:
//
//   STATUS {...}   which sensors answered, I2C scan, uptime, tone-injection state
//   DATA {...}     one reading. soil_raw/accel/mag/temp_c/humidity_pct/pressure_hpa
//                  are exactly the fields POST /ingest expects; the extra fields
//                  (soil_raw_2, tone_injected, dht_ok, ...) are read by the host
//                  bridge and stripped before ingest. node_id and timestamp are
//                  added by the bridge (the board has no real-time clock).
//
// A sensor that fails to answer is SIMULATED and flagged as such in STATUS,
// so the dashboard never presents a made-up number as a measurement.
//
// Environment source priority: BME280 (temp, humidity, pressure) when it answers;
// otherwise BMP180 for temp + pressure and DHT11 for humidity, as before.
//
// BOOT button: toggles injection of a 60 Hz tone (centre of the configured
// 40-80 Hz leak band) on top of the *real* accelerometer burst - a stand-in
// for a pressurised-leak hiss, which is hard to produce on a desk. The DATA
// line marks every reading where this is on (tone_injected=true).

#include <Arduino.h>
#include <Wire.h>
#include <math.h>

// ---------------------------------------------------------------- pins / settings
static const int SDA_PIN = 8;
static const int SCL_PIN = 9;
static const int DHT_PIN = 41;
static const int SOIL1_PIN = 15;
static const int SOIL2_PIN = 7;
static const int BOOT_PIN = 0;

static const uint32_t READING_INTERVAL_MS = 2000;  // fast cadence for live demos
static const int BURST_SAMPLES = 256;              // sensor.accel_burst_samples
static const int SAMPLE_RATE_HZ = 500;             // sensor.accel_sample_rate_hz
static const float TONE_HZ = 60.0f;                // centre of synthetic.leak_band_hz
static const float TONE_G = 0.02f;                 // synthetic.leak_vibration_amplitude_g

// ---------------------------------------------------------------- state
static bool hasMpu = false;  static uint8_t mpuAddr = 0x68;
static bool hasHmc = false;
static bool hasQmc = false;
static bool hasBmp = false;
static bool hasBme = false;  static uint8_t bmeAddr = 0x76;
static bool bmeOk = false;   // last BME280 read succeeded
static int bmeFailStreak = 0;
static bool dhtOk = false;
static int dhtFailStreak = 0;

static bool toneInjected = false;
static bool lastButton = true;
static uint32_t lastReadingMs = 0;
static uint32_t sequence = 0;

static float lastDhtTemp = NAN, lastDhtHum = NAN;
// Last raw soil readings. A capacitive probe outputs ~1.2-2.6 V; a reading this
// close to 0 V means its VCC/GND is missing, so STATUS reports "no-signal".
static int lastSoil1 = -1, lastSoil2 = -1;
static const int SOIL_NO_SIGNAL_RAW = 60;
static float simPressure = 1013.0f;
static float simMag[3] = {22.0f, -8.0f, 38.0f};
static float accel[BURST_SAMPLES][3];
static uint8_t i2cFound[16];
static int i2cFoundCount = 0;
static bool i2cBusOk = true;    // false: SDA/SCL held low, I2C sensors skipped

// ---------------------------------------------------------------- helpers
static float gaussian(float sigma) {
  float u1 = (esp_random() + 1.0f) / 4294967297.0f;
  float u2 = (esp_random() + 1.0f) / 4294967297.0f;
  return sigma * sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);
}

static bool i2cPresent(uint8_t addr) {
  Wire.beginTransmission(addr);
  return Wire.endTransmission() == 0;
}

static void i2cWrite(uint8_t addr, uint8_t reg, uint8_t value) {
  Wire.beginTransmission(addr);
  Wire.write(reg);
  Wire.write(value);
  Wire.endTransmission();
}

static bool i2cRead(uint8_t addr, uint8_t reg, uint8_t *buf, size_t len) {
  Wire.beginTransmission(addr);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom((int)addr, (int)len) != (int)len) return false;
  for (size_t i = 0; i < len; i++) buf[i] = Wire.read();
  return true;
}

// An unpowered sensor board, or SDA/SCL wired to GND, holds the bus lines low.
// The I2C driver then blocks for a very long time on every transaction, which
// used to freeze the whole node (soil probes and DHT11 included). Check the
// idle levels first; if SDA is low, clock SCL up to 9 times (standard bus
// recovery for a slave stuck mid-byte). Still low -> skip every I2C sensor.
static bool i2cLinesHigh() {
  pinMode(SDA_PIN, INPUT_PULLUP);
  pinMode(SCL_PIN, INPUT_PULLUP);
  delayMicroseconds(100);
  int lowCount = 0;
  for (int i = 0; i < 50; i++) {
    if (!digitalRead(SDA_PIN) || !digitalRead(SCL_PIN)) lowCount++;
    delayMicroseconds(20);
  }
  return lowCount < 5;
}

static bool i2cBusRecover() {
  if (i2cLinesHigh()) return true;
  if (digitalRead(SCL_PIN)) {             // only SDA stuck: clock it free
    pinMode(SCL_PIN, OUTPUT_OPEN_DRAIN);
    for (int i = 0; i < 9 && !digitalRead(SDA_PIN); i++) {
      digitalWrite(SCL_PIN, LOW);  delayMicroseconds(10);
      digitalWrite(SCL_PIN, HIGH); delayMicroseconds(10);
    }
    pinMode(SCL_PIN, INPUT_PULLUP);
  }
  return i2cLinesHigh();
}

static void i2cScan() {
  i2cFoundCount = 0;
  for (uint8_t a = 0x08; a < 0x78 && i2cFoundCount < 16; a++) {
    if (i2cPresent(a)) i2cFound[i2cFoundCount++] = a;
  }
}

// ---------------------------------------------------------------- MPU6050 (+ aux bypass)
static bool mpuInit(uint8_t addr) {
  if (!i2cPresent(addr)) return false;
  uint8_t who = 0;
  if (!i2cRead(addr, 0x75, &who, 1)) return false;
  mpuAddr = addr;
  i2cWrite(addr, 0x6B, 0x00);   // wake up, internal oscillator
  delay(50);
  i2cWrite(addr, 0x1C, 0x00);   // accel +/-2 g
  i2cWrite(addr, 0x1A, 0x00);   // DLPF off -> full bandwidth for the FFT
  i2cWrite(addr, 0x19, 0x00);   // sample-rate divider 0
  // HW-290 / GY-87: the magnetometer sits on the MPU's auxiliary I2C bus.
  // Disable the MPU's I2C master and enable bypass so it appears on the main bus.
  i2cWrite(addr, 0x6A, 0x00);   // USER_CTRL: I2C_MST_EN = 0
  i2cWrite(addr, 0x37, 0x02);   // INT_PIN_CFG: I2C_BYPASS_EN = 1
  delay(10);
  return true;
}

static bool mpuSample(float &ax, float &ay, float &az) {
  uint8_t d[6];
  if (!i2cRead(mpuAddr, 0x3B, d, 6)) return false;
  ax = (int16_t)((d[0] << 8) | d[1]) / 16384.0f;
  ay = (int16_t)((d[2] << 8) | d[3]) / 16384.0f;
  az = (int16_t)((d[4] << 8) | d[5]) / 16384.0f;
  return true;
}

// ---------------------------------------------------------------- magnetometer
static bool hmcInit() {
  if (!i2cPresent(0x1E)) return false;
  i2cWrite(0x1E, 0x00, 0x70);   // 8-sample average, 15 Hz
  i2cWrite(0x1E, 0x01, 0xA0);   // gain 390 LSB/gauss
  i2cWrite(0x1E, 0x02, 0x00);   // continuous
  return true;
}

static bool qmcInit() {
  if (!i2cPresent(0x0D)) return false;
  i2cWrite(0x0D, 0x0B, 0x01);
  i2cWrite(0x0D, 0x09, 0x1D);   // continuous, 200 Hz, 8 G, OSR 512
  return true;
}

static bool readMag(float out[3]) {
  uint8_t d[6];
  if (hasHmc) {
    if (!i2cRead(0x1E, 0x03, d, 6)) return false;
    // big-endian X, Z, Y; 390 LSB/gauss; 1 gauss = 100 uT
    out[0] = (int16_t)((d[0] << 8) | d[1]) / 3.9f;
    out[2] = (int16_t)((d[2] << 8) | d[3]) / 3.9f;
    out[1] = (int16_t)((d[4] << 8) | d[5]) / 3.9f;
    return true;
  }
  if (hasQmc) {
    if (!i2cRead(0x0D, 0x00, d, 6)) return false;
    for (int i = 0; i < 3; i++) out[i] = (int16_t)(d[2 * i] | (d[2 * i + 1] << 8)) / 30.0f;
    return true;
  }
  return false;
}

// ---------------------------------------------------------------- BMP180
static int16_t ac1, ac2, ac3, b1, b2, mb, mc, md;
static uint16_t ac4, ac5, ac6;

static bool bmpInit() {
  uint8_t id = 0;
  if (!i2cRead(0x77, 0xD0, &id, 1) || id != 0x55) return false;
  uint8_t c[22];
  if (!i2cRead(0x77, 0xAA, c, 22)) return false;
  ac1 = (c[0] << 8) | c[1];   ac2 = (c[2] << 8) | c[3];   ac3 = (c[4] << 8) | c[5];
  ac4 = (c[6] << 8) | c[7];   ac5 = (c[8] << 8) | c[9];   ac6 = (c[10] << 8) | c[11];
  b1 = (c[12] << 8) | c[13];  b2 = (c[14] << 8) | c[15];
  mb = (c[16] << 8) | c[17];  mc = (c[18] << 8) | c[19];  md = (c[20] << 8) | c[21];
  return true;
}

static bool bmpRead(float &tempC, float &pressureHpa) {
  const uint8_t oss = 1;
  uint8_t d[3];
  i2cWrite(0x77, 0xF4, 0x2E);
  delay(5);
  if (!i2cRead(0x77, 0xF6, d, 2)) return false;
  int32_t ut = (d[0] << 8) | d[1];

  i2cWrite(0x77, 0xF4, 0x34 + (oss << 6));
  delay(8);
  if (!i2cRead(0x77, 0xF6, d, 3)) return false;
  int32_t up = (((int32_t)d[0] << 16) | ((int32_t)d[1] << 8) | d[2]) >> (8 - oss);

  // Bosch BMP180 datasheet, section 3.5.
  int32_t x1 = ((ut - (int32_t)ac6) * (int32_t)ac5) >> 15;
  int32_t x2 = ((int32_t)mc << 11) / (x1 + md);
  int32_t b5 = x1 + x2;
  tempC = ((b5 + 8) >> 4) / 10.0f;

  int32_t b6 = b5 - 4000;
  x1 = (b2 * ((b6 * b6) >> 12)) >> 11;
  x2 = (ac2 * b6) >> 11;
  int32_t x3 = x1 + x2;
  int32_t b3 = ((((int32_t)ac1 * 4 + x3) << oss) + 2) / 4;
  x1 = (ac3 * b6) >> 13;
  x2 = (b1 * ((b6 * b6) >> 12)) >> 16;
  x3 = ((x1 + x2) + 2) >> 2;
  uint32_t b4 = ((uint32_t)ac4 * (uint32_t)(x3 + 32768)) >> 15;
  if (b4 == 0) return false;
  uint32_t b7 = ((uint32_t)up - b3) * (uint32_t)(50000 >> oss);
  int32_t p = (b7 < 0x80000000) ? (int32_t)((b7 * 2) / b4) : (int32_t)((b7 / b4) * 2);
  x1 = (p >> 8) * (p >> 8);
  x1 = (x1 * 3038) >> 16;
  x2 = (-7357 * p) >> 16;
  p = p + ((x1 + x2 + 3791) >> 4);
  pressureHpa = p / 100.0f;
  return true;
}

// ---------------------------------------------------------------- BME280
// Bosch BME280 datasheet: chip id 0x60 at 0xD0, calibration at 0x88-0xA1 and
// 0xE1-0xE7, compensation formulas from section 8.1 (floating point).
static uint16_t bT1, bP1;
static int16_t bT2, bT3, bP2, bP3, bP4, bP5, bP6, bP7, bP8, bP9;
static uint8_t bH1, bH3;
static int16_t bH2, bH4, bH5;
static int8_t bH6;

static bool bmeInitAt(uint8_t addr) {
  uint8_t id = 0;
  if (!i2cPresent(addr) || !i2cRead(addr, 0xD0, &id, 1) || id != 0x60) return false;
  i2cWrite(addr, 0xE0, 0xB6);   // soft reset
  delay(5);
  uint8_t c[26], h[7];
  if (!i2cRead(addr, 0x88, c, 26) || !i2cRead(addr, 0xE1, h, 7)) return false;
  bT1 = c[0] | (c[1] << 8);   bT2 = c[2] | (c[3] << 8);   bT3 = c[4] | (c[5] << 8);
  bP1 = c[6] | (c[7] << 8);   bP2 = c[8] | (c[9] << 8);   bP3 = c[10] | (c[11] << 8);
  bP4 = c[12] | (c[13] << 8); bP5 = c[14] | (c[15] << 8); bP6 = c[16] | (c[17] << 8);
  bP7 = c[18] | (c[19] << 8); bP8 = c[20] | (c[21] << 8); bP9 = c[22] | (c[23] << 8);
  bH1 = c[25];
  bH2 = h[0] | (h[1] << 8);
  bH3 = h[2];
  bH4 = (int16_t)((int8_t)h[3] * 16) | (h[4] & 0x0F);
  bH5 = (int16_t)((int8_t)h[5] * 16) | (h[4] >> 4);
  bH6 = (int8_t)h[6];
  // ctrl_hum must be written before ctrl_meas for it to take effect.
  i2cWrite(addr, 0xF2, 0x01);   // humidity oversampling x1
  i2cWrite(addr, 0xF5, 0x00);   // standby 0.5 ms, IIR filter off (fast breath response)
  i2cWrite(addr, 0xF4, 0x27);   // temp x1, pressure x1, normal mode
  delay(10);
  bmeAddr = addr;
  return true;
}

static bool bmeInit() {
  return bmeInitAt(0x76) || bmeInitAt(0x77);
}

static bool bmeRead(float &tempC, float &humidity, float &pressureHpa) {
  uint8_t d[8];
  if (!i2cRead(bmeAddr, 0xF7, d, 8)) return false;
  int32_t adcP = ((int32_t)d[0] << 12) | ((int32_t)d[1] << 4) | (d[2] >> 4);
  int32_t adcT = ((int32_t)d[3] << 12) | ((int32_t)d[4] << 4) | (d[5] >> 4);
  int32_t adcH = ((int32_t)d[6] << 8) | d[7];
  if (adcT == 0x80000 || adcP == 0x80000 || adcH == 0x8000) return false;  // not measured yet

  double v1 = (adcT / 16384.0 - bT1 / 1024.0) * bT2;
  double v2 = (adcT / 131072.0 - bT1 / 8192.0);
  v2 = v2 * v2 * bT3;
  double tFine = v1 + v2;
  tempC = (float)(tFine / 5120.0);

  v1 = tFine / 2.0 - 64000.0;
  v2 = v1 * v1 * bP6 / 32768.0;
  v2 = v2 + v1 * bP5 * 2.0;
  v2 = v2 / 4.0 + bP4 * 65536.0;
  v1 = (bP3 * v1 * v1 / 524288.0 + bP2 * v1) / 524288.0;
  v1 = (1.0 + v1 / 32768.0) * bP1;
  if (v1 == 0.0) return false;
  double p = 1048576.0 - adcP;
  p = (p - v2 / 4096.0) * 6250.0 / v1;
  v1 = bP9 * p * p / 2147483648.0;
  v2 = p * bP8 / 32768.0;
  p = p + (v1 + v2 + bP7) / 16.0;
  pressureHpa = (float)(p / 100.0);

  double h = tFine - 76800.0;
  h = (adcH - (bH4 * 64.0 + bH5 / 16384.0 * h)) *
      (bH2 / 65536.0 * (1.0 + bH6 / 67108864.0 * h * (1.0 + bH3 / 67108864.0 * h)));
  h = h * (1.0 - bH1 * h / 524288.0);
  humidity = (float)constrain(h, 0.0, 100.0);
  return pressureHpa > 300.0f && pressureHpa < 1100.0f;
}

// ---------------------------------------------------------------- DHT11 (bit-banged)
static bool waitLevel(int level, uint32_t timeoutUs, uint32_t &elapsed) {
  uint32_t start = micros();
  while (digitalRead(DHT_PIN) != level) {
    if (micros() - start > timeoutUs) return false;
  }
  elapsed = micros() - start;
  return true;
}

static bool dhtRead(float &tempC, float &humidity) {
  uint8_t data[5] = {0, 0, 0, 0, 0};
  pinMode(DHT_PIN, OUTPUT);
  digitalWrite(DHT_PIN, LOW);
  delay(20);                        // start signal: >= 18 ms low
  pinMode(DHT_PIN, INPUT_PULLUP);
  delayMicroseconds(30);

  bool ok = true;
  uint32_t t;
  portDISABLE_INTERRUPTS();
  if (!waitLevel(LOW, 100, t) || !waitLevel(HIGH, 100, t) || !waitLevel(LOW, 100, t)) {
    ok = false;
  }
  for (int i = 0; ok && i < 40; i++) {
    uint32_t highUs;
    if (!waitLevel(HIGH, 80, t)) { ok = false; break; }       // ~50 us low preamble
    if (!waitLevel(LOW, 100, highUs)) { ok = false; break; }  // 26-28 us = 0, ~70 us = 1
    data[i / 8] <<= 1;
    if (highUs > 45) data[i / 8] |= 1;
  }
  portENABLE_INTERRUPTS();

  if (!ok) return false;
  if ((uint8_t)(data[0] + data[1] + data[2] + data[3]) != data[4]) return false;
  humidity = data[0] + data[1] / 10.0f;
  tempC = data[2] + (data[3] & 0x7F) / 10.0f;
  if (data[3] & 0x80) tempC = -tempC;
  return humidity > 0.0f && humidity <= 100.0f;
}

// ---------------------------------------------------------------- readings
static void captureBurst() {
  const uint32_t periodUs = 1000000UL / SAMPLE_RATE_HZ;
  uint32_t next = micros();
  for (int i = 0; i < BURST_SAMPLES; i++) {
    float ax, ay, az;
    if (!(hasMpu && mpuSample(ax, ay, az))) {
      ax = gaussian(0.01f); ay = gaussian(0.01f); az = 1.0f + gaussian(0.01f);
    }
    if (toneInjected) {
      float tone = TONE_G * sinf(6.2831853f * TONE_HZ * (float)i / SAMPLE_RATE_HZ);
      ax += tone; ay += tone * 0.6f; az += tone * 0.3f;
    }
    accel[i][0] = constrain(ax, -16.0f, 16.0f);
    accel[i][1] = constrain(ay, -16.0f, 16.0f);
    accel[i][2] = constrain(az, -16.0f, 16.0f);
    next += periodUs;
    while ((int32_t)(micros() - next) < 0) { }
  }
}

static int readSoil(int pin) {
  uint32_t sum = 0;
  for (int i = 0; i < 16; i++) sum += analogRead(pin);
  return (int)(sum / 16);
}

static void printStatus() {
  Serial.print("STATUS {\"fw\":\"hydrofuse-node 1.4\",\"chip\":\"ESP32-S3\",\"seq\":");
  Serial.print(sequence);
  Serial.print(",\"uptime_ms\":");
  Serial.print(millis());
  Serial.print(",\"tone_injected\":");
  Serial.print(toneInjected ? "true" : "false");
  Serial.print(",\"i2c\":[");
  for (int i = 0; i < i2cFoundCount; i++) {
    if (i) Serial.print(',');
    Serial.print("\"0x");
    if (i2cFound[i] < 0x10) Serial.print('0');
    Serial.print(i2cFound[i], HEX);
    Serial.print('"');
  }
  Serial.print("],\"i2c_bus\":\"");
  Serial.print(i2cBusOk ? "ok" : "stuck_low");
  Serial.printf("\",\"pins\":{\"sda\":%d,\"scl\":%d,\"dht\":%d,\"soil1\":%d,\"soil2\":%d}", SDA_PIN, SCL_PIN, DHT_PIN, SOIL1_PIN, SOIL2_PIN);
  Serial.print(",\"sensors\":{\"soil1\":\"");
  Serial.print(lastSoil1 >= 0 && lastSoil1 < SOIL_NO_SIGNAL_RAW ? "no-signal-gpio15" : "capacitive-gpio15");
  Serial.print("\",\"soil2\":\"");
  Serial.print(lastSoil2 >= 0 && lastSoil2 < SOIL_NO_SIGNAL_RAW ? "no-signal-gpio7" : "capacitive-gpio7");
  Serial.print("\",\"accel\":\"");
  Serial.print(hasMpu ? "mpu6050" : "simulated");
  Serial.print("\",\"mag\":\"");
  Serial.print(hasHmc ? "hmc5883l" : (hasQmc ? "qmc5883l" : "simulated"));
  Serial.print("\",\"pressure\":\"");
  Serial.print(bmeOk ? "bme280" : (hasBmp ? "bmp180" : "simulated"));
  Serial.print("\",\"temp\":\"");
  Serial.print(bmeOk ? "bme280" : (hasBmp ? "bmp180" : (dhtOk ? "dht11" : "esp32s3-internal")));
  Serial.print("\",\"humidity\":\"");
  Serial.print(bmeOk ? "bme280" : (dhtOk ? "dht11" : "simulated"));
  Serial.println("\"}}");
}

static void printReading() {
  int soil1 = readSoil(SOIL1_PIN);
  int soil2 = readSoil(SOIL2_PIN);
  lastSoil1 = soil1; lastSoil2 = soil2;
  captureBurst();

  float mag[3];
  if (!readMag(mag)) {
    for (int i = 0; i < 3; i++) { simMag[i] += gaussian(0.05f); mag[i] = simMag[i] + gaussian(0.2f); }
  }

  float dt, dh;
  if (dhtRead(dt, dh)) {
    lastDhtTemp = dt; lastDhtHum = dh; dhtOk = true; dhtFailStreak = 0;
  } else if (++dhtFailStreak >= 5) {
    dhtOk = false;  // one missed read is normal for a DHT11; five in a row is not
  }

  // BME280 first: one chip gives temperature, humidity and pressure.
  float et, eh, ep;
  bool bmeNow = hasBme && bmeRead(et, eh, ep);
  if (bmeNow) {
    bmeOk = true; bmeFailStreak = 0;
  } else if (hasBme && ++bmeFailStreak >= 3) {
    bmeOk = false;  // fall back to BMP180 + DHT11 until it answers again
  }

  float tempC = !isnan(lastDhtTemp) ? lastDhtTemp : temperatureRead();
  float pressure;
  float humidity;
  float bt, bp;
  if (bmeNow) {
    tempC = et;
    pressure = ep;
  } else if (hasBmp && bmpRead(bt, bp)) {
    tempC = bt;
    pressure = bp;
  } else {
    simPressure += gaussian(0.05f) + (1013.0f - simPressure) * 0.01f;
    pressure = simPressure + gaussian(0.3f);
  }
  if (bmeNow) {
    humidity = eh;
  } else {
    humidity = !isnan(lastDhtHum) ? lastDhtHum : 55.0f + gaussian(1.0f);
  }

  humidity = constrain(humidity, 0.0f, 100.0f);
  pressure = constrain(pressure, 800.0f, 1100.0f);
  tempC = constrain(tempC, -40.0f, 85.0f);

  Serial.print("DATA {\"soil_raw\":");
  Serial.print(constrain(soil1, 0, 4095));
  Serial.print(",\"soil_raw_2\":");
  Serial.print(constrain(soil2, 0, 4095));
  Serial.print(",\"accel\":[");
  for (int i = 0; i < BURST_SAMPLES; i++) {
    if (i) Serial.print(',');
    Serial.print('[');
    Serial.print(accel[i][0], 4); Serial.print(',');
    Serial.print(accel[i][1], 4); Serial.print(',');
    Serial.print(accel[i][2], 4);
    Serial.print(']');
  }
  Serial.print("],\"mag\":[");
  Serial.print(mag[0], 2); Serial.print(',');
  Serial.print(mag[1], 2); Serial.print(',');
  Serial.print(mag[2], 2);
  Serial.print("],\"temp_c\":");
  Serial.print(tempC, 2);
  Serial.print(",\"humidity_pct\":");
  Serial.print(humidity, 1);
  Serial.print(",\"pressure_hpa\":");
  Serial.print(pressure, 2);
  Serial.print(",\"dht_ok\":");
  Serial.print(dhtOk ? "true" : "false");
  Serial.print(",\"bme_ok\":");
  Serial.print(bmeOk ? "true" : "false");
  Serial.print(",\"tone_injected\":");
  Serial.print(toneInjected ? "true" : "false");
  Serial.println('}');
}

// ---------------------------------------------------------------- I2C detection (hot-plug)
// Runs at boot and then every I2C_REDETECT_MS while any I2C sensor is missing or
// the bus is stuck, so a board wired up (or re-powered) after boot is picked up
// without a reset. Sensors already found are left alone.
static const uint32_t I2C_REDETECT_MS = 10000;
static uint32_t lastI2cDetectMs = 0;
static bool wireStarted = false;

static bool i2cSensorMissing() {
  return !i2cBusOk || !hasMpu || !(hasHmc || hasQmc) || !(hasBmp || hasBme);
}

static void detectI2cSensors(bool firstTime) {
  // The line check reconfigures SDA/SCL as plain GPIOs, so release Wire first.
  if (wireStarted) { Wire.end(); wireStarted = false; }
  bool wasOk = i2cBusOk;
  if (!i2cBusRecover()) {
    if (firstTime || wasOk) {
      Serial.println("WARN i2c bus stuck low (SDA/SCL): check sensor VCC/GND wiring; I2C sensors skipped");
    }
    i2cBusOk = false;
    hasMpu = hasHmc = hasQmc = hasBmp = hasBme = false;
    bmeOk = false;
    i2cFoundCount = 0;
    return;
  }
  i2cBusOk = true;
  Wire.begin(SDA_PIN, SCL_PIN, 400000);
  Wire.setTimeOut(20);                         // ms; a sensor dropping out must not stall a reading
  wireStarted = true;
  int before = (int)hasMpu + hasHmc + hasQmc + hasBmp + hasBme;
  if (!hasMpu) hasMpu = mpuInit(0x68) || mpuInit(0x69);   // also enables aux bypass
  i2cScan();                                   // scan after bypass so the mag shows up
  if (!hasHmc && !hasQmc) { hasHmc = hmcInit(); hasQmc = !hasHmc && qmcInit(); }
  if (!hasBmp) hasBmp = bmpInit();
  if (!hasBme) { hasBme = bmeInit(); bmeOk = hasBme; }   // 0x76, then 0x77
  int after = (int)hasMpu + hasHmc + hasQmc + hasBmp + hasBme;
  if (!firstTime && (after != before || !wasOk)) {
    Serial.printf("INFO i2c re-detect: %d device(s) on bus, mpu=%d mag=%d bmp=%d bme=%d\n",
                  i2cFoundCount, hasMpu, hasHmc || hasQmc, hasBmp, hasBme);
  }
}

// ---------------------------------------------------------------- Arduino
void setup() {
  Serial.begin(115200);
  pinMode(BOOT_PIN, INPUT_PULLUP);
  pinMode(DHT_PIN, INPUT_PULLUP);
  analogReadResolution(12);
  analogSetAttenuation(ADC_11db);  // full 0-3.3 V range for the soil probes
  delay(1500);

  detectI2cSensors(true);
  lastI2cDetectMs = millis();

  Serial.println("BOOT hydrofuse-node 1.4 ready");
  printStatus();
}

void loop() {
  bool button = digitalRead(BOOT_PIN);
  if (lastButton && !button) {
    toneInjected = !toneInjected;
    printStatus();
    delay(30);
  }
  lastButton = button;

  if (i2cSensorMissing() && millis() - lastI2cDetectMs >= I2C_REDETECT_MS) {
    lastI2cDetectMs = millis();
    detectI2cSensors(false);
  }

  if (millis() - lastReadingMs >= READING_INTERVAL_MS) {
    lastReadingMs = millis();
    sequence++;
    printStatus();
    printReading();
  }
  delay(5);
}
