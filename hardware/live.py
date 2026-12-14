"""Live, short-horizon leak analysis for the desk demo.

The Phase 5/6 pipeline works on 10-minute windows and hour-scale moisture
slopes - right for a buried node, far too slow to show anything while
someone dips a probe in a glass of water. This module computes the *same
three signals* the project is built around, over seconds instead of hours,
reusing the Phase 5 feature functions for the actual maths:

1. **Ground getting wetter** - calibrated soil moisture (``features.moisture``)
   rising against the baseline captured when the demo step started.
2. **Leak-band vibration** - share and strength of accelerometer power inside
   ``synthetic.leak_band_hz`` after footstep/tap transients are filtered out
   (``features.vibration``), sustained across consecutive bursts.
3. **Rain signature** - humidity jump / pressure drop, the same rule as
   ``features.environment.rain_likelihood_flag``.

The verdict combines them the way the project's thesis says it should:
wet + leak-band vibration + no rain = leak; wet + rain + no vibration = rain,
not a leak. Every number used is returned alongside the verdict so the
dashboard can show *why*.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from backend.config import Config
from features.moisture import calibrate_moisture_pct
from features.vibration import (
    band_power,
    combined_power_spectrum,
    dominant_frequency,
    filter_transients,
    vibration_rms,
)

DEMO_CASES = {
    "normal": {"title": "Normal - no leak", "expect": "normal"},
    "leak": {"title": "Pipe leak", "expect": "leak"},
    "rain": {"title": "Rain - not a leak", "expect": "rain"},
}


@dataclass
class DemoState:
    case: str | None = None
    started_at: float | None = None
    baseline_moisture: list[float] = field(default_factory=lambda: [math.nan, math.nan])
    baseline_band_power: float | None = None
    matched_at: float | None = None


class LiveAnalyzer:
    """Keeps a rolling history of hardware readings and scores them."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.sample_rate_hz = float(config.get("sensor.accel_sample_rate_hz"))
        self.leak_band = tuple(float(v) for v in config.get("synthetic.leak_band_hz"))
        self.transient_sigma = float(config.get("features.transient_sigma"))
        self.raw_dry = float(config.get("sensor.soil_raw_dry"))
        self.raw_wet = float(config.get("sensor.soil_raw_wet"))
        self.history_seconds = float(config.get("hardware.history_seconds"))
        self.t = {k: float(v) for k, v in config.section("live").items()}
        self.t["leak_band_min_bursts"] = int(self.t["leak_band_min_bursts"])

        self.history: deque[dict] = deque()
        self.demo = DemoState()
        self.rain_seen_at: float | None = None

    # ------------------------------------------------------------ ingest
    def moisture_pct(self, raw: float) -> float:
        value = calibrate_moisture_pct(pd.Series([float(raw)]), self.raw_dry, self.raw_wet).iloc[0]
        return float(value)

    def vibration_summary(self, burst: list[list[float]]) -> dict[str, float]:
        samples = filter_transients(burst, self.transient_sigma)
        freqs, power = combined_power_spectrum(samples, self.sample_rate_hz)
        total = float(power[1:].sum()) or 1e-12
        in_band = band_power(freqs, power, self.leak_band)
        # Coarse spectrum for the dashboard: 25 bins of 10 Hz, 0-250 Hz.
        edges = np.linspace(0.0, self.sample_rate_hz / 2.0, 26)
        bins = [float(power[(freqs >= lo) & (freqs < hi) & (freqs > 0)].sum()) for lo, hi in zip(edges[:-1], edges[1:])]
        return {
            "vib_rms_g": vibration_rms(samples),
            "dominant_freq_hz": dominant_frequency(freqs, power),
            "leak_band_power": float(in_band),
            "leak_band_ratio": float(in_band / total),
            "spectrum": bins,
        }

    def add(self, data: dict, now: float | None = None) -> dict:
        """Add one DATA payload from the firmware; returns the history entry."""
        now = time.time() if now is None else now
        entry = {
            "t": now,
            "soil_raw": [int(data["soil_raw"]), int(data.get("soil_raw_2", data["soil_raw"]))],
            "temp_c": float(data["temp_c"]),
            "humidity_pct": float(data["humidity_pct"]),
            "pressure_hpa": float(data["pressure_hpa"]),
            "mag_ut": float(np.linalg.norm(np.asarray(data["mag"], dtype=float))),
            "tone_injected": bool(data.get("tone_injected", False)),
            "dht_ok": bool(data.get("dht_ok", True)),
            # Firmware 1.2+: BME280 supplies temp/humidity/pressure when present.
            "bme_ok": bool(data.get("bme_ok", False)),
        }
        entry["moisture_pct"] = [self.moisture_pct(r) for r in entry["soil_raw"]]
        entry.update(self.vibration_summary(data["accel"]))

        self.history.append(entry)
        while self.history and now - self.history[0]["t"] > self.history_seconds:
            self.history.popleft()

        if self.demo.case and math.isnan(self.demo.baseline_moisture[0]):
            self._capture_baseline()
        return entry

    # ------------------------------------------------------------ demo control
    def start_demo(self, case: str, now: float | None = None) -> None:
        if case not in DEMO_CASES:
            raise ValueError(f"unknown demo case {case!r}; expected one of {sorted(DEMO_CASES)}")
        self.demo = DemoState(case=case, started_at=time.time() if now is None else now)
        self.rain_seen_at = None
        self._capture_baseline()

    def stop_demo(self) -> None:
        self.demo = DemoState()

    def _capture_baseline(self) -> None:
        recent = list(self.history)[-3:]
        if not recent:
            return
        self.demo.baseline_moisture = [
            float(np.mean([e["moisture_pct"][i] for e in recent])) for i in range(2)
        ]
        quiet = [e["leak_band_power"] for e in recent if not e["tone_injected"]]
        self.demo.baseline_band_power = float(np.median(quiet)) if quiet else None

    # ------------------------------------------------------------ scoring
    def _band_baseline(self) -> float:
        if self.demo.baseline_band_power:
            return self.demo.baseline_band_power
        quiet = [e["leak_band_power"] for e in self.history if not e["tone_injected"]]
        return float(np.percentile(quiet, 25)) if quiet else 1e-9

    def _moisture_signal(self, now: float, latest: dict):
        """Rise vs. step baseline (or vs. the driest reading of the last 2 min)."""
        if self.demo.case and not math.isnan(self.demo.baseline_moisture[0]):
            base = self.demo.baseline_moisture
        else:
            window = [e for e in self.history if now - e["t"] <= 120] or [latest]
            base = [min(e["moisture_pct"][i] for e in window) for i in range(2)]
        rise = [latest["moisture_pct"][i] - base[i] for i in range(2)]
        wettest = int(np.argmax(rise))
        return rise, wettest, rise[wettest] >= self.t["moisture_rise_pct"]

    def _vibration_signal(self):
        """Sustained in-band energy over the last three bursts."""
        t = self.t
        band_base = max(self._band_baseline(), 1e-9)
        last3 = list(self.history)[-3:]
        in_band_hits = sum(
            1 for e in last3
            if e["leak_band_ratio"] >= t["leak_band_ratio"]
            and e["leak_band_power"] >= t["leak_band_power_factor"] * band_base
        )
        return in_band_hits >= min(t["leak_band_min_bursts"], len(last3)), in_band_hits, len(last3), band_base

    def _rain_signal(self, now: float, latest: dict):
        """Humidity jump / pressure drop within the rain window (latched)."""
        t = self.t
        window = [e for e in self.history if now - e["t"] <= t["rain_window_s"]] or [latest]
        humidity_jump = latest["humidity_pct"] - min(e["humidity_pct"] for e in window)
        pressure_drop = max(e["pressure_hpa"] for e in window) - latest["pressure_hpa"]
        if humidity_jump >= t["humidity_jump_pct"] or pressure_drop >= t["pressure_drop_hpa"]:
            self.rain_seen_at = now
        rain = self.rain_seen_at is not None and now - self.rain_seen_at <= t["rain_latch_s"]
        return rain, humidity_jump, pressure_drop

    @staticmethod
    def _probe_risk(verdict: str, probability: float, rise: list[float]) -> list[float]:
        if verdict not in ("leak", "watch"):
            return [round(min(probability, 0.15), 3) for _ in rise]
        top = max(max(rise), 1e-6)
        return [round(float(np.clip(probability * (0.35 + 0.65 * max(r, 0) / top), 0.02, 0.99)), 3) for r in rise]

    def _demo_status(self, verdict: str, now: float) -> dict | None:
        if not self.demo.case:
            return None
        expect = DEMO_CASES[self.demo.case]["expect"]
        if verdict == expect and self.demo.matched_at is None and now - (self.demo.started_at or now) >= 4:
            self.demo.matched_at = now
        return {
            "case": self.demo.case,
            "title": DEMO_CASES[self.demo.case]["title"],
            "expect": expect,
            "elapsed_s": round(now - (self.demo.started_at or now), 1),
            "matched": verdict == expect,
            "matched_once": self.demo.matched_at is not None,
            "baseline_moisture": [round(b, 1) for b in self.demo.baseline_moisture],
        }

    def analyse(self, now: float | None = None) -> dict:
        now = time.time() if now is None else now
        if not self.history:
            return {"ready": False}
        latest = self.history[-1]
        t = self.t

        rise, wettest, wet = self._moisture_signal(now, latest)
        vib, in_band_hits, n_recent, band_base = self._vibration_signal()
        rain, humidity_jump, pressure_drop = self._rain_signal(now, latest)

        verdict, probability, headline = self._verdict(wet, vib, rain)
        probe_risk = self._probe_risk(verdict, probability, rise)
        demo = self._demo_status(verdict, now)

        return {
            "ready": True,
            "verdict": verdict,
            "headline": headline,
            "leak_probability": round(probability, 3),
            "wettest_probe": wettest + 1,
            "probe_risk": probe_risk,
            "signals": {
                "wet": {
                    "on": bool(wet),
                    "value": round(rise[wettest], 1),
                    "threshold": t["moisture_rise_pct"],
                    "unit": "pts",
                    "detail": f"probe {wettest + 1} moisture +{rise[wettest]:.1f} pts vs baseline",
                    "rise": [round(r, 1) for r in rise],
                },
                "vibration": {
                    "on": bool(vib),
                    "value": round(latest["leak_band_ratio"] * 100, 1),
                    "threshold": round(t["leak_band_ratio"] * 100, 1),
                    "unit": "% in band",
                    "detail": (
                        f"{in_band_hits}/{n_recent} recent bursts in {self.leak_band[0]:.0f}-{self.leak_band[1]:.0f} Hz, "
                        f"peak {latest['dominant_freq_hz']:.0f} Hz"
                    ),
                    "band_power_x_baseline": round(latest["leak_band_power"] / band_base, 1),
                    "tone_injected": latest["tone_injected"],
                },
                "rain": {
                    "on": bool(rain),
                    "value": round(humidity_jump, 1),
                    "threshold": t["humidity_jump_pct"],
                    "unit": "% RH jump",
                    "detail": f"humidity +{humidity_jump:.1f}% in {t['rain_window_s']:.0f}s, pressure -{pressure_drop:.2f} hPa",
                    "latched_s_left": (
                        round(t["rain_latch_s"] - (now - self.rain_seen_at), 0) if rain else 0
                    ),
                },
            },
            "demo": demo,
        }

    @staticmethod
    def _verdict(wet: bool, vib: bool, rain: bool) -> tuple[str, float, str]:
        if wet and vib and not rain:
            return "leak", 0.94, "Leak detected - ground wetting with leak-band vibration and no rain"
        if wet and vib and rain:
            return "leak", 0.78, "Probable leak - leak-band vibration persists despite rain"
        if vib and not wet:
            return "watch", 0.46, "Leak-band vibration, ground still dry - early warning"
        if wet and rain:
            return "rain", 0.12, "Rain - ground wetting explained by the weather, no leak vibration"
        if wet:
            return "watch", 0.52, "Ground wetting with no rain and no vibration - watch"
        if rain:
            return "normal", 0.06, "Rain signature, ground still dry - normal"
        return "normal", 0.04, "Normal - dry ground, quiet pipe, steady weather"

    # ------------------------------------------------------------ dashboard series
    def series(self, max_points: int = 150) -> dict:
        items = list(self.history)[-max_points:]
        if not items:
            return {}
        t0 = items[-1]["t"]
        return {
            "t": [round(e["t"] - t0, 1) for e in items],
            "moisture_1": [round(e["moisture_pct"][0], 2) for e in items],
            "moisture_2": [round(e["moisture_pct"][1], 2) for e in items],
            "humidity": [e["humidity_pct"] for e in items],
            "temp": [e["temp_c"] for e in items],
            "pressure": [e["pressure_hpa"] for e in items],
            "band_ratio": [round(e["leak_band_ratio"] * 100, 2) for e in items],
            "vib_rms_mg": [round(e["vib_rms_g"] * 1000, 2) for e in items],
            "tone": [e["tone_injected"] for e in items],
        }

    def latest(self) -> dict | None:
        if not self.history:
            return None
        e = dict(self.history[-1])
        return e
