"""Offset-well analysis: benchmark a well against its neighbours and estimate
missing inputs from offsets (inverse-distance weighting)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..physics import ipr, vlp
from . import data
from .trend import decline


def well_kpis(name: str, window_days=90):
    rec = data.well_record(name)
    w = data.get_well(name)
    prod = data.production()
    p = prod[prod.well == rec["name"]].sort_values("date")
    t = data.tests()
    tw = t[(t.well == rec["name"]) & (t.test_type == "rate")].sort_values("date")
    last = p.tail(window_days)
    up = last["uptime"].clip(lower=1e-3)
    q_oil = float((last["q_oil"] / up)[last["uptime"] > 0.5].mean())
    q_liq = float((last["q_liquid"] / up)[last["uptime"] > 0.5].mean())
    # PI from the latest test with a BHP (gauge) or fluid level
    j_est, pwf_src = None, None
    pr = w.res.pr
    if len(tw):
        r = tw.iloc[-1]
        pwf = r["pwf_gauge"]
        if pd.isna(pwf) and not pd.isna(r.get("fluid_level_ft")):
            pwf = 50 + vlp.static_gradient(w, r["wc"]) * (w.comp.tvd - r["fluid_level_ft"])
            pwf_src = "fluid level"
        elif not pd.isna(pwf):
            pwf_src = "gauge"
        if not pd.isna(pwf) and pwf < pr:
            j_est = ipr.j_from_test(r["q_liquid"], pwf, pr, min(w.fluid.bubble_point(), pr))
    full = p[p.uptime > 0.5]
    dec = decline(np.arange(len(full.tail(240))), (full["q_oil"] / full["uptime"]).tail(240).to_numpy(), n_boot=0)
    wc_slope = np.polyfit(np.arange(len(p.tail(180))), p["wc"].tail(180).to_numpy(), 1)[0] * 100
    outages = (p["uptime"].eq(0).astype(int).diff().eq(1)).sum()
    return {
        "well": rec["name"], "lift": rec["lift"], "x": rec["x"], "y": rec["y"], "tvd": round(w.comp.tvd),
        "api": w.fluid.api, "q_oil": round(q_oil, 1), "q_liquid": round(q_liq, 1), "wc": round(float(last["wc"].iloc[-1]), 3),
        "wc_slope_per_100d": round(float(wc_slope), 4), "gor": round(float(last["gor"].mean()), 0),
        "pi_est": round(j_est, 3) if j_est else None, "pi_source": pwf_src,
        "pi_per_ft": round(j_est / w.res.h_ft, 4) if j_est else None, "h_ft": w.res.h_ft,
        "pr": pr, "decline_per_year": dec.get("di_per_year"),
        "uptime_pct": round(float(p["uptime"].tail(180).mean() * 100), 1), "outages_total": int(outages),
    }


def offset_analysis(name: str, k=4, same_lift=False):
    target = data.well_record(name)
    others = [r for r in data.wells_raw() if r["name"] != target["name"]
              and (not same_lift or r["lift"] == target["lift"])]
    dist = {r["name"]: float(np.hypot(r["x"] - target["x"], r["y"] - target["y"])) for r in others}
    near = sorted(dist, key=dist.get)[:k]
    tk = well_kpis(target["name"])
    ok = [well_kpis(n) | {"distance_m": round(dist[n])} for n in near]
    df = pd.DataFrame(ok)
    flags = []
    bench = {}
    for col, label, good in [("pi_per_ft", "PI per ft of pay", "high"), ("decline_per_year", "decline rate", "low"),
                             ("wc_slope_per_100d", "water-cut rise", "low"), ("uptime_pct", "uptime", "high"),
                             ("gor", "GOR", None), ("q_oil", "oil rate", "high")]:
        vals = pd.to_numeric(df[col], errors="coerce").dropna()
        tv = tk.get(col)
        if len(vals) == 0 or tv is None:
            continue
        med = float(vals.median())
        dev = (tv - med) / abs(med) * 100 if med else 0.0
        pct = float((vals < tv).mean() * 100)
        bench[col] = {"target": tv, "offset_median": round(med, 4), "deviation_pct": round(dev, 1), "percentile_vs_offsets": round(pct)}
        if good == "high" and dev < -25:
            flags.append(f"{label} {abs(dev):.0f}% below offset median")
        if good == "low" and dev > 50 and abs(tv) > 1e-3:
            flags.append(f"{label} {dev:.0f}% above offset median")
    interp = []
    if any("PI per ft" in f for f in flags):
        interp.append("low productivity vs offsets: check skin/damage, stimulation candidate, or PI input error")
    if any("water-cut" in f for f in flags):
        interp.append("faster water breakthrough than offsets: possible coning/channelling or completion integrity")
    if any("uptime" in f for f in flags):
        interp.append("reliability below offsets: review failure history and lift operating range")
    expected = None
    if bench.get("pi_per_ft") and tk.get("h_ft"):
        w = data.get_well(target["name"])
        j_off = bench["pi_per_ft"]["offset_median"] * tk["h_ft"]
        pwf_t = ipr.target_pwf(w)
        expected = round(float(ipr.composite_rate(pwf_t, w.res.pr, j_off, min(w.fluid.bubble_point(), w.res.pr))), 1)
    return {"target": tk, "offsets": ok, "benchmark": bench, "flags": flags, "interpretation": interp,
            "offset_expected_rate_at_target_pwf": expected,
            "method": f"{k} nearest wells by surface distance; KPIs from last 90-240 days of allocated production and tests"}


def idw_estimate(name: str, prop: str, k=4, power=2.0):
    """Inverse-distance-weighted estimate of a property from offsets (e.g. 'fluid.gor', 'res.pr')."""
    target = data.well_record(name)
    sec, _, key = prop.partition(".")
    vals, ws, used = [], [], []
    others = sorted([r for r in data.wells_raw() if r["name"] != target["name"]],
                    key=lambda r: np.hypot(r["x"] - target["x"], r["y"] - target["y"]))[:k]
    for r in others:
        v = r.get(sec, {}).get(key)
        if v is None:
            continue
        d = max(np.hypot(r["x"] - target["x"], r["y"] - target["y"]), 1.0)
        vals.append(v)
        ws.append(1 / d ** power)
        used.append(r["name"])
    if not vals:
        return None
    vals, ws = np.array(vals, float), np.array(ws)
    est = float(np.sum(vals * ws) / ws.sum())
    sd = float(np.sqrt(np.sum(ws * (vals - est) ** 2) / ws.sum()))
    return {"property": prop, "estimate": round(est, 3), "spread_sd": round(sd, 3), "offsets_used": used,
            "method": "inverse-distance weighting (p=2)", "confidence": "low" if sd > 0.2 * abs(est) else "medium"}
