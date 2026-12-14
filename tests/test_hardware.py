"""Live hardware path: firmware line parsing, ingest payloads, demo verdicts.

No serial port is opened here - the analyzer is fed synthetic DATA payloads
shaped exactly like the firmware's output.
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from backend.schemas import ReadingIn
from hardware.bridge import parse_line, payloads_from_data
from hardware.live import LiveAnalyzer


def make_data(
    soil1: int = 3000,
    soil2: int = 3000,
    humidity: float = 55.0,
    pressure: float = 1010.0,
    tone_hz: float | None = None,
    seed: int = 0,
) -> dict:
    rng = np.random.default_rng(seed)
    n, fs = 256, 500.0
    t = np.arange(n) / fs
    burst = np.column_stack([rng.normal(0, 0.004, n), rng.normal(0, 0.004, n), 1 + rng.normal(0, 0.004, n)])
    if tone_hz is not None:
        burst[:, 0] += 0.02 * np.sin(2 * np.pi * tone_hz * t)
    return {
        "soil_raw": soil1,
        "soil_raw_2": soil2,
        "accel": burst.round(4).tolist(),
        "mag": [22.0, -8.0, 38.0],
        "temp_c": 27.5,
        "humidity_pct": humidity,
        "pressure_hpa": pressure,
        "dht_ok": True,
        "tone_injected": tone_hz is not None,
    }


def test_parse_line_kinds():
    assert parse_line('STATUS {"fw":"x"}') == ("status", {"fw": "x"})
    kind, payload = parse_line('DATA {"soil_raw": 1}')
    assert kind == "data" and payload == {"soil_raw": 1}
    assert parse_line("waiting for download")[0] == "download_mode"
    assert parse_line("ESP-ROM:esp32s3-20210327")[0] == "boot"
    assert parse_line("DATA {broken")[0] == "log"


def test_payloads_validate_against_ingest_schema(config):
    data = make_data(soil1=2900, soil2=1500)
    payloads = payloads_from_data(data, dict(config.get("hardware.probe_nodes")), datetime.now(timezone.utc))
    assert [p["node_id"] for p in payloads] == ["node_01", "node_02"]
    assert [p["soil_raw"] for p in payloads] == [2900, 1500]
    for p in payloads:
        ReadingIn(**p)  # extra firmware fields (soil_raw_2, dht_ok, ...) must be stripped


def feed(analyzer: LiveAnalyzer, start: float, count: int, **kwargs) -> float:
    for i in range(count):
        analyzer.add(make_data(seed=int(start) + i, **kwargs), now=start + 2 * i)
    return start + 2 * count


@pytest.fixture()
def analyzer(config) -> LiveAnalyzer:
    a = LiveAnalyzer(config)
    feed(a, 1000.0, 5)  # quiet, dry history
    return a


def test_normal_case(analyzer):
    analyzer.start_demo("normal", now=1010.0)
    t = feed(analyzer, 1010.0, 5)
    result = analyzer.analyse(now=t)
    assert result["verdict"] == "normal"
    assert result["demo"]["matched"]


def test_leak_case_wet_plus_leak_band_vibration(analyzer):
    analyzer.start_demo("leak", now=1010.0)
    t = feed(analyzer, 1010.0, 4, soil2=1600, tone_hz=60.0)
    result = analyzer.analyse(now=t)
    assert result["verdict"] == "leak"
    assert result["signals"]["wet"]["on"] and result["signals"]["vibration"]["on"]
    assert result["wettest_probe"] == 2
    assert result["probe_risk"][1] > result["probe_risk"][0]


def test_rain_case_wet_plus_humidity_jump(analyzer):
    analyzer.start_demo("rain", now=1010.0)
    t = feed(analyzer, 1010.0, 2, humidity=75.0)          # breath on the DHT11
    t = feed(analyzer, t, 3, soil1=1700, humidity=72.0)    # then the probe gets wet
    result = analyzer.analyse(now=t)
    assert result["verdict"] == "rain"
    assert result["signals"]["rain"]["on"] and not result["signals"]["vibration"]["on"]


def test_out_of_band_vibration_is_not_a_leak(analyzer):
    t = feed(analyzer, 1010.0, 4, soil1=1600, tone_hz=170.0)  # phone motor, not a leak hiss
    result = analyzer.analyse(now=t)
    assert not result["signals"]["vibration"]["on"]
    assert result["verdict"] != "leak"


def bme_data(**kwargs) -> dict:
    """A firmware 1.2 DATA payload from a node with a BME280 and no DHT11."""
    data = make_data(**kwargs)
    data.update({"dht_ok": False, "bme_ok": True})
    return data


def test_bme280_payload_validates_and_flag_is_kept(config):
    data = bme_data(soil1=2900, soil2=1500, humidity=48.3, pressure=1006.7)
    payloads = payloads_from_data(data, dict(config.get("hardware.probe_nodes")), datetime.now(timezone.utc))
    for p in payloads:
        assert "bme_ok" not in p and "dht_ok" not in p  # firmware-only flags never reach /ingest
        ReadingIn(**p)
        assert p["humidity_pct"] == 48.3 and p["pressure_hpa"] == 1006.7

    entry = LiveAnalyzer(config).add(data, now=1000.0)
    assert entry["bme_ok"] is True and entry["dht_ok"] is False


def test_old_firmware_without_bme_flag_still_works(config):
    data = make_data()  # firmware 1.1 payload: no bme_ok field
    entry = LiveAnalyzer(config).add(data, now=1000.0)
    assert entry["bme_ok"] is False and entry["dht_ok"] is True


def test_rain_case_with_bme280_humidity(config):
    a = LiveAnalyzer(config)
    for i in range(5):
        a.add(bme_data(seed=i), now=1000.0 + 2 * i)
    a.start_demo("rain", now=1010.0)
    t = 1010.0
    for i in range(2):                                   # breath on the BME280
        a.add(bme_data(seed=20 + i, humidity=75.0), now=t); t += 2
    for i in range(3):                                   # then the probe gets wet
        a.add(bme_data(seed=30 + i, soil1=1700, humidity=72.0), now=t); t += 2
    result = a.analyse(now=t)
    assert result["verdict"] == "rain"
