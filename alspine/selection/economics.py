"""Incremental economics of lift over natural flow (vectorised for Monte Carlo).

NPV = sum_t [dQ_t (P_oil (1-royalty) - opex_var) - water - energy - OPEX_fixed - W_t] / (1+r)^t - CAPEX
W_t (expected workover cost) = (rig + equipment + deferred production) / MTTF.
"""
from __future__ import annotations

import numpy as np

# Indicative cost data (USD, prototype defaults; editable)
LIFT_COST = {
    "srp":       dict(capex=180_000, opex_fixed=25_000, mttf_yr=3.0, equip=35_000, downtime_d=4),
    "gas_lift":  dict(capex=160_000, opex_fixed=30_000, mttf_yr=6.0, equip=20_000, downtime_d=3),
    "pcp":       dict(capex=130_000, opex_fixed=20_000, mttf_yr=1.8, equip=30_000, downtime_d=4),
    "plunger":   dict(capex=25_000,  opex_fixed=6_000,  mttf_yr=3.0, equip=4_000,  downtime_d=1),
    "esp":       dict(capex=350_000, opex_fixed=40_000, mttf_yr=2.2, equip=140_000, downtime_d=21),
    "hydraulic": dict(capex=240_000, opex_fixed=80_000, mttf_yr=1.8, equip=15_000, downtime_d=1),
}


def npv(dq_oil0, q_liq0, wc, oil_price, royalty, opex_var, water_cost, kwh_per_bbl, power_cost,
        capex, opex_fixed, mttf_yr, equip_cost, rig_cost, downtime_d, discount, decline, years=5):
    """All arguments broadcast (arrays for Monte Carlo). Monthly steps, annual rates."""
    dq_oil0 = np.asarray(dq_oil0, float)
    months = np.arange(1, int(years * 12) + 1)
    t = months / 12.0
    shape = np.broadcast(dq_oil0, q_liq0, wc, oil_price, capex, mttf_yr, decline).shape
    dec = np.exp(-np.asarray(decline)[..., None] * t) if np.ndim(decline) else np.exp(-decline * t)
    dq = np.asarray(dq_oil0)[..., None] * dec
    ql = np.asarray(q_liq0)[..., None] * dec
    wcv = np.asarray(wc)[..., None] if np.ndim(wc) else wc
    days = 30.4
    net_price = np.asarray(oil_price)[..., None] * (1 - royalty) - opex_var if np.ndim(oil_price) else oil_price * (1 - royalty) - opex_var
    revenue = dq * days * net_price
    water = ql * wcv * days * water_cost
    energy = ql * days * (np.asarray(kwh_per_bbl)[..., None] if np.ndim(kwh_per_bbl) else kwh_per_bbl) * power_cost
    mt = np.asarray(mttf_yr)[..., None] if np.ndim(mttf_yr) else mttf_yr
    wo_per_month = (rig_cost + equip_cost + dq * downtime_d * net_price) / (np.maximum(mt, 0.05) * 12)
    ofix = (np.asarray(opex_fixed)[..., None] if np.ndim(opex_fixed) else opex_fixed) / 12
    cash = revenue - water - energy - ofix - wo_per_month
    disc = (1 + discount) ** -t
    pv = (cash * disc).sum(axis=-1)
    value = pv - np.asarray(capex)
    cum = np.cumsum(cash * disc, axis=-1) - np.asarray(capex)[..., None] if np.ndim(capex) else np.cumsum(cash * disc, axis=-1) - capex
    payback = np.where((cum > 0).any(axis=-1), np.argmax(cum > 0, axis=-1) + 1, np.nan) / 12.0
    return np.broadcast_to(value, shape) if shape else float(value), payback


def breakeven_price(dq_oil0, **kw):
    """Oil price at which NPV = 0 (bisection, scalar)."""
    lo, hi = 0.0, 300.0
    for _ in range(50):
        mid = (lo + hi) / 2
        v, _ = npv(dq_oil0, oil_price=mid, **kw)
        lo, hi = (mid, hi) if v < 0 else (lo, mid)
    return round((lo + hi) / 2, 2)
