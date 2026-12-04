"""Data quality control: frozen values, spikes (Hampel), gaps, ranges; Kalman gap fill."""
from __future__ import annotations

import numpy as np
import pandas as pd

RANGES = {  # physical plausibility (field units)
    "p_intake": (0, 6000), "p_discharge": (0, 8000), "t_motor": (40, 450), "t_intake": (40, 400),
    "amps": (0, 400), "volts": (0, 5000), "freq": (0, 80), "vibration": (0, 5), "q_liquid": (0, 30000),
    "whp": (0, 5000), "p_casing": (0, 3000), "p_tubing_head": (0, 3000), "q_inj_mscf": (0, 10000),
    "torque_ftlb": (0, 5000), "rpm": (0, 800),
}


def hampel(x: pd.Series, window=11, k=3.5):
    med = x.rolling(window, center=True, min_periods=3).median()
    mad = (x - med).abs().rolling(window, center=True, min_periods=3).median() * 1.4826
    return (x - med).abs() > k * np.maximum(mad, 1e-6 + 0.002 * med.abs())


def frozen(x: pd.Series, min_run=6):
    same = x.diff().eq(0)
    run_id = (~same).cumsum()
    lengths = same.groupby(run_id).transform("sum")
    return same & (lengths >= min_run - 1)


def kalman_fill(x: pd.Series, max_gap=6, q_ratio=0.05):
    """Local-level Kalman filter + RTS smoother; fills gaps up to max_gap samples."""
    y = x.to_numpy(float)
    n = len(y)
    if n == 0 or np.sum(~np.isnan(y)) < 3:
        return x
    r = np.nanvar(np.diff(y[~np.isnan(y)])) / 2 + 1e-9
    q = r * q_ratio
    m, p = np.zeros(n), np.zeros(n)
    mp, pp = np.zeros(n), np.zeros(n)
    m_prev, p_prev = y[~np.isnan(y)][0], r
    for t in range(n):
        mp[t], pp[t] = m_prev, p_prev + q
        if np.isnan(y[t]):
            m[t], p[t] = mp[t], pp[t]
        else:
            k = pp[t] / (pp[t] + r)
            m[t] = mp[t] + k * (y[t] - mp[t])
            p[t] = (1 - k) * pp[t]
        m_prev, p_prev = m[t], p[t]
    s = m.copy()
    for t in range(n - 2, -1, -1):
        c = p[t] / pp[t + 1]
        s[t] = m[t] + c * (s[t + 1] - mp[t + 1])
    out = y.copy()
    isn = np.isnan(y)
    run_id = np.cumsum(~isn)
    gap_len = pd.Series(isn).groupby(run_id).transform("sum").to_numpy()
    fill = isn & (gap_len <= max_gap)
    out[fill] = s[fill]
    return pd.Series(out, index=x.index)


SETPOINTS = {"freq", "volts", "rpm", "run_status"}   # legitimately constant: no frozen/spike checks


def qc_frame(df: pd.DataFrame, cols=None, max_gap=6):
    """Return cleaned frame and a per-tag QC report. Bad points -> NaN -> Kalman fill (short gaps)."""
    cols = cols or [c for c in df.columns if c in RANGES]
    clean = df.copy()
    report = {}
    for c in cols:
        x = df[c].astype(float)
        n = len(x)
        gaps = x.isna()
        zero_diff = float(x.diff().eq(0).mean())
        if c in SETPOINTS or zero_diff > 0.5:   # setpoint or quantised tag: constancy is normal
            sp = fr = pd.Series(False, index=x.index)
        else:
            sp = hampel(x) & ~gaps
            fr = frozen(x) & ~gaps
        lo, hi = RANGES.get(c, (-np.inf, np.inf))
        rng = ((x < lo) | (x > hi)) & ~gaps
        bad = sp | fr | rng
        y = x.mask(bad)
        filled = kalman_fill(y, max_gap=max_gap)
        clean[c] = filled
        report[c] = {"n": int(n), "missing": int(gaps.sum()), "spikes": int(sp.sum()), "frozen": int(fr.sum()),
                     "out_of_range": int(rng.sum()), "filled": int((y.isna() & filled.notna()).sum()),
                     "coverage": round(float(filled.notna().mean()), 4)}
    score = float(np.mean([r["coverage"] * (1 - (r["spikes"] + r["frozen"]) / max(r["n"], 1)) for r in report.values()])) if report else 1.0
    return clean, {"tags": report, "data_quality_score": round(score, 3),
                   "method": "Hampel spikes (k=3.5), frozen runs >= 6, range checks, Kalman local-level fill <= 6 samples"}
