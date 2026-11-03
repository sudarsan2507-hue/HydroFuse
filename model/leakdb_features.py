"""Richer LeakDB features: per-sensor pressure vs. that sensor's usual value.

The original LeakDB model (model/train_leakdb.py) summarises the whole network
into 4 numbers (mean/min/std pressure and a 2-hour change). Tested across 110
scenarios that only catches ~15-20% of leak events: most leaks barely move a
network-wide average, and daily demand swings dwarf them.

These features instead compare every sensor with its *own normal* at the same
time of day:

* ``resid_<node>``      - pressure minus the median of that sensor at the same
                          half-hour slot over all *previous* days (causal: no
                          future data is used; day 0 has no history -> 0)
* ``resid6h_<node>``    - that residual averaged over the last 6 hours
* ``resid24h_<node>``   - ... and over the last 24 hours (small steady leaks add up)
* ``resid_mean`` / ``resid_min`` / ``resid24h_mean`` / ``resid24h_min`` -
                          network-wide summaries of the above

A leak lowers pressure near it, so it shows up as a sustained negative
residual on nearby sensors, independent of the time-of-day demand pattern.
The baseline is a median over all prior days, so it stays anchored to
pre-leak behaviour until a leak has been running for more than half the
scenario so far.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SLOTS_PER_DAY = 48  # LeakDB: 30-minute steps


def causal_same_slot_median(pressures: np.ndarray) -> np.ndarray:
    """Median of each sensor at the same time-of-day slot over all *previous* days.

    Args:
        pressures: ``(n_steps, n_nodes)`` array, ``n_steps`` a multiple of 48.

    Returns:
        Same shape; rows of day 0 are NaN (no history yet).
    """
    n_steps, n_nodes = pressures.shape
    days = n_steps // SLOTS_PER_DAY
    cube = pressures[: days * SLOTS_PER_DAY].reshape(days, SLOTS_PER_DAY, n_nodes)
    baseline = np.full_like(cube, np.nan, dtype=np.float32)
    for d in range(1, days):
        baseline[d] = np.median(cube[:d], axis=0)
    out = np.full((n_steps, n_nodes), np.nan, dtype=np.float32)
    out[: days * SLOTS_PER_DAY] = baseline.reshape(days * SLOTS_PER_DAY, n_nodes)
    return out


def build_baseline_features(scenario_df: pd.DataFrame) -> pd.DataFrame:
    """Per-sensor residual features for one scenario (output of external_data.leakdb.load_scenario).

    Returns:
        One row per timestamp with the residual features described in the
        module docstring (float32), in the scenario's row order.
    """
    node_cols = sorted(c for c in scenario_df.columns if c.startswith("pressure_node_"))
    p = scenario_df[node_cols].to_numpy(dtype=np.float32)
    resid = p - causal_same_slot_median(p)
    resid = np.nan_to_num(resid, nan=0.0)

    names = [c.replace("pressure_node_", "") for c in node_cols]
    r = pd.DataFrame(resid, columns=[f"resid_{n}" for n in names])
    r6 = r.rolling(12, min_periods=1).mean()
    r24 = r.rolling(48, min_periods=1).mean()
    r6.columns = [f"resid6h_{n}" for n in names]
    r24.columns = [f"resid24h_{n}" for n in names]

    out = pd.concat([r, r6, r24], axis=1)
    out["resid_mean"] = r.mean(axis=1)
    out["resid_min"] = r.min(axis=1)
    out["resid24h_mean"] = r24.mean(axis=1)
    out["resid24h_min"] = r24.min(axis=1)
    return out.astype(np.float32)
