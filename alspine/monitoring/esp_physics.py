"""ESP physics-expected values and residuals (vectorised over a sensor frame).

Residual = measured - expected; both rules and ML read these, so ML never has to
learn the pump curve itself.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ..physics import esp, vlp
from ..physics.well import Well


def q_from_head(model, head_per_stage, freq):
    """Invert the stage head curve (new pump) for rate: virtual flow meter."""
    p = esp.PUMPS[model]
    s = np.maximum(np.asarray(freq, float), 1e-3) / 60.0
    ratio = 1 - np.asarray(head_per_stage, float) / (p["h0"] * s ** 2)
    x = (-0.25 + np.sqrt(np.maximum(0.0625 + 3 * ratio, 0))) / 1.5
    return np.clip(x, 0, 1) * p["q_max"] * s


def expected(df: pd.DataFrame, well: Well, design: dict) -> pd.DataFrame:
    d = esp.ESPDesign(**design)
    sg = vlp.static_gradient(well) / 0.433
    out = pd.DataFrame(index=df.index)
    freq = df["freq"].where(df["freq"] > 1, np.nan)
    head_meas = (df["p_discharge"] - df["p_intake"]) / (0.433 * sg)
    hps = head_meas / d.stages
    q_curve = q_from_head(d.model, hps, freq.fillna(d.freq))
    out["head_ft"] = head_meas
    out["q_curve"] = q_curve
    out["q_resid"] = (df["q_liquid"] - q_curve) / np.maximum(q_curve, 1)
    eff = esp.stage_eff(d.model, df["q_liquid"].clip(lower=1), freq.fillna(d.freq))
    bhp = 7.366e-6 * df["q_liquid"].clip(lower=0) * head_meas.clip(lower=0) * sg / eff
    i_np = d.motor_hp * 746 / (math.sqrt(3) * d.motor_volts * esp.PF * esp.MOTOR_EFF)
    load = bhp / (d.motor_hp * freq.fillna(d.freq) / 60)
    out["amps_exp"] = 0.30 * i_np + 0.70 * i_np * load
    out["amps_resid"] = (df["amps"] - out["amps_exp"]) / np.maximum(out["amps_exp"], 1)
    out["motor_load"] = df["amps"] / i_np
    ann = math.pi / 4 * ((well.comp.casing_id / 12) ** 2 - (esp.PUMPS[d.model]["od"] / 12) ** 2)
    v = df["q_liquid"].clip(lower=1) * 5.615 / 86400 / ann
    out["t_motor_exp"] = df["t_intake"] + 0.9 * bhp * (1 - esp.MOTOR_EFF) / (0.05 + v) ** 0.6
    out["t_motor_resid"] = df["t_motor"] - out["t_motor_exp"]
    bep = esp.PUMPS[d.model]["q_bep"] * freq.fillna(d.freq) / 60
    out["frac_bep"] = df["q_liquid"] / bep
    out["vib_exp"] = 0.12 + 0.25 * (out["frac_bep"] - 1).abs()
    out["vib_resid"] = df["vibration"] - out["vib_exp"]
    out["pin_over_pb"] = df["p_intake"] / max(well.fluid.bubble_point(), 1)
    out["amps_cv"] = df["amps"].rolling(12, min_periods=4).std() / df["amps"].rolling(12, min_periods=4).mean()
    out["q_cv"] = df["q_liquid"].rolling(12, min_periods=4).std() / df["q_liquid"].rolling(12, min_periods=4).mean().clip(lower=1)
    out["running"] = (df["run_status"] > 0) & (df["amps"] > 0.1 * i_np)
    out["ror_low"] = esp.ROR[0] * bep
    out["ror_high"] = esp.ROR[1] * bep
    return out
