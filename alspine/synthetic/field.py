"""Synthetic field: wells, reservoir depletion ODEs, daily production and well tests.

Physics, not curve drawing:
  * Tank material balance with aquifer support:
        dPr/dt = -(q_o Bo + q_w Bw) / (Vp ct) + a (Pi - Pr)
  * Water cut follows a fractional-flow S-curve in recovered fraction Np/N.
  * Producing GOR rises below the bubble point (solution-gas drive).
  * The liquid rate each day comes from the installed lift's operating point
    against the composite IPR at the current reservoir state.
Noise: gauge noise, test-separator error, downtime, missing tests.
"""
from __future__ import annotations

import copy
import math

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.interpolate import RegularGridInterpolator

from ..physics import esp, gaslift, ipr, lifts, nodal, srp, vlp
from ..physics.pvt import Fluid
from ..physics.well import Completion, Economics, Reservoir, Well

START = pd.Timestamp("2025-01-01")
N_DAYS = 700


def _smooth_field(rng, n_bumps=5, scale=1800.0):
    cx = rng.uniform(0, 5000, n_bumps)
    cy = rng.uniform(0, 5000, n_bumps)
    amp = rng.normal(0, 1, n_bumps)

    def f(x, y):
        return float(sum(a * math.exp(-((x - i) ** 2 + (y - j) ** 2) / scale ** 2) for a, i, j in zip(amp, cx, cy)))
    return f


# lift type, base depth (ft), J range, API, GOR, WC0, fault scenario for the high-frequency window
SPECS = [
    ("W01", "esp", 6800, (1.6, 2.2), 34, 420, 0.35, "normal"),
    ("W02", "esp", 7000, (1.4, 1.9), 33, 450, 0.45, "pump_wear"),
    ("W03", "esp", 6900, (1.0, 1.3), 35, 600, 0.25, "gas_lock"),
    ("W04", "esp", 7200, (1.5, 2.0), 31, 380, 0.55, "overheating"),
    ("W05", "srp", 4800, (0.4, 0.6), 30, 250, 0.30, "full_pump"),
    ("W06", "srp", 5200, (0.25, 0.4), 29, 280, 0.25, "fluid_pound"),
    ("W07", "srp", 5000, (0.4, 0.6), 31, 300, 0.40, "travelling_valve_leak"),
    ("W08", "srp", 5400, (0.35, 0.5), 35, 650, 0.20, "gas_interference"),
    ("W09", "gas_lift", 7500, (1.4, 1.8), 38, 800, 0.30, "stable"),
    ("W10", "gas_lift", 7300, (1.2, 1.6), 37, 700, 0.35, "heading"),
    ("W11", "pcp", 3600, (1.0, 1.4), 19, 80, 0.30, "elastomer_wear"),
    ("W12", "none", 7800, (1.5, 2.0), 40, 700, 0.05, "natural"),
]


def make_wells(seed=7):
    rng = np.random.default_rng(seed)
    f_pr, f_k = _smooth_field(rng), _smooth_field(rng)
    wells = []
    for i, (name, lift, depth, jr, api, gor, wc0, scen) in enumerate(SPECS):
        x, y = rng.uniform(300, 4700), rng.uniform(300, 4700)
        tvd = depth + rng.normal(0, 120)
        pr = 0.42 * tvd + 120 * f_pr(x, y) + rng.normal(0, 40)
        j = rng.uniform(*jr) * (1 + 0.15 * f_k(x, y))
        dev = lift in ("esp", "gas_lift") and rng.random() < 0.6
        comp = Completion(md=tvd * (1.08 if dev else 1.0), tvd=tvd, kickoff_md=2200.0,
                          tubing_id=2.992 if lift in ("esp", "gas_lift", "none") else 2.441,
                          casing_id=8.681 if lift == "esp" else 6.094,
                          whp=120.0 + rng.uniform(0, 80), max_dls=2.5 if dev else 1.0)
        t_res = 80 + 0.016 * tvd
        fl = Fluid(api=api, gas_sg=0.72 + rng.uniform(0, 0.08), gor=gor, wc=wc0, t_res=round(t_res, 1),
                   water_salinity=round(rng.uniform(1.5, 6), 2))
        res = Reservoir(pr=round(pr, 1), j=round(j, 3), k_md=round(40 * j / 1.0, 1), h_ft=round(rng.uniform(25, 60), 1),
                        sand_ppm=round(rng.uniform(5, 60) if lift != "pcp" else 400, 1),
                        h2s_pct=0.0, co2_pct=round(rng.uniform(0.5, 3), 2))
        wells.append({"well": Well(name=name, fluid=fl, res=res, comp=comp, econ=Economics(), lift=lift,
                                   x=round(x, 1), y=round(y, 1)), "scenario": scen})
    # Candidate for Module 1: mature well losing natural flow, with missing data (derived inputs)
    cand = Well(name="W13", fluid=Fluid(api=33, gas_sg=0.75, gor=380, wc=0.40, t_res=190.0, pb=None),
                res=Reservoir(pr=2750.0, j=1.3, k_md=55, h_ft=38, sand_ppm=30),
                comp=Completion(md=7350, tvd=7000, kickoff_md=2400, tubing_id=2.441, whp=160), lift="none",
                x=2600.0, y=2400.0,
                derived={"pb": {"method": "Standing correlation (no lab PVT)", "confidence": "medium"},
                         "j": {"method": "back-calculated from last test rate and flowing BHP", "confidence": "low-medium"},
                         "survey": {"method": "J-profile assumed from offset W03", "confidence": "low"}})
    wells.append({"well": cand, "scenario": "candidate"})
    return wells


# --------------------------------------------------------------------------- lift rate surfaces

def _with(well: Well, pr=None, wc=None, gor=None):
    w = copy.deepcopy(well)
    if pr is not None:
        w.res.pr = pr
    if wc is not None:
        w.fluid.wc = wc
    if gor is not None:
        w.fluid.gor = gor
    return w


def install_lift(well: Well):
    """Design the installed lift at initial conditions (Module 1 handover equivalent)."""
    if well.lift == "esp":
        d = esp.design(well)
        if not d["feasible"]:
            d = esp.design(well, target_q=0.8 * ipr.target_rate(well))
        return d["design"]
    if well.lift == "srp":
        q = ipr.target_rate(well, pwf=max(0.2 * well.res.pr, 150))
        for frac in (1.0, 0.8, 0.6, 0.45):
            d = srp.design(well, target_q=q * frac)
            if d["feasible"]:
                return d["design"]
    if well.lift == "gas_lift":
        return gaslift.design(well)["design"]
    if well.lift == "pcp":
        d = lifts.pcp_design(well)
        return d["design"] or sorted(d["candidates"], key=lambda c: len(c["reasons"]))[0]
    return None


def rate_surface(well: Well, design: dict):
    """q_liquid(Pr, wc) table for the installed lift -> interpolator."""
    pr0 = well.res.pr
    prs = np.linspace(0.45 * pr0, 1.02 * pr0, 7)
    wcs = np.array([0.0, 0.3, 0.6, 0.85, 0.97])
    pb = well.fluid.bubble_point()
    Q = np.zeros((len(prs), len(wcs)))
    if well.lift == "esp":
        d = esp.ESPDesign(**design)
        cache = vlp.VLPCache(well, md_bot=d.setting_md, q_max=esp.PUMPS[d.model]["q_max"] * 1.2)
    elif well.lift == "none":
        cache = vlp.VLPCache(well, q_max=ipr.qmax(pr0 * 1.05, well.res.j, pb))
    for a, pr in enumerate(prs):
        for b, wc in enumerate(wcs):
            w = _with(well, pr=pr, wc=wc)
            if well.lift == "esp":
                Q[a, b] = esp.operating_point(w, d, cache=cache)["q"]
            elif well.lift == "srp":
                ap = 0.1166 * design["stroke_in"] * design["spm"] * design["plunger_in"] ** 2 * 0.85
                p_min = 60 + vlp.static_gradient(w) * (w.comp.tvd - float(w.comp.tvd_at(design["pump_md"])))
                Q[a, b] = min(ap, float(ipr.composite_rate(p_min, pr, w.res.j, min(pb, pr))))
            elif well.lift == "gas_lift":
                Q[a, b] = gaslift.rate_at_injection(w, design["q_inj_mscf"], design["injection_md"])
            elif well.lift == "pcp":
                disp = lifts.PCP_MODELS[design["model"]][0]
                p_min = 80 + vlp.static_gradient(w) * 150
                Q[a, b] = min(disp * design["rpm"] * design["vol_eff"], float(ipr.composite_rate(p_min, pr, w.res.j, min(pb, pr))))
            else:
                qm = ipr.qmax(pr, w.res.j, min(pb, pr))
                qs = np.linspace(5, qm * 0.99, 40)
                diff = ipr.composite_pwf(qs, pr, w.res.j, min(pb, pr)) - cache(qs, wc)
                idx = np.where((diff[:-1] > 0) & (diff[1:] <= 0))[0]
                Q[a, b] = float(qs[idx[-1]]) if len(idx) else 0.0
    return RegularGridInterpolator((prs, wcs), Q, bounds_error=False, fill_value=None)


# --------------------------------------------------------------------------- production ODE

def simulate_history(well: Well, design: dict, rng, n_days=N_DAYS):
    qfun = rate_surface(well, design)
    pr0 = well.res.pr
    pb = well.fluid.bubble_point()
    n_stoiip = rng.uniform(1.2e6, 2.5e6) * (well.res.j / 1.0) ** 0.5  # STB drained by this well
    ct = 1.5e-5
    bo = 1.2
    q0 = max(float(qfun([[pr0, well.fluid.wc]])[0]), 50.0)
    vp_ct = q0 * bo / rng.uniform(0.5, 1.1)  # rb/psi: initial depletion ~0.5-1.1 psi/day at full rate
    aquifer = rng.uniform(0.0005, 0.002)     # 1/day
    wc0 = well.fluid.wc
    wc_max = 0.97
    k_wc = rng.uniform(4, 8)

    def wc_of(np_):
        x = np_ / n_stoiip
        return wc0 + (wc_max - wc0) / (1 + math.exp(-k_wc * (x - 0.18))) - (wc_max - wc0) / (1 + math.exp(k_wc * 0.18))

    def rhs(t, y):
        pr, np_ = y
        wc = min(max(wc_of(np_), 0.0), 0.99)
        q = max(float(qfun([[min(max(pr, 0.45 * pr0), 1.02 * pr0), wc]])[0]), 0.0)
        qo, qw = q * (1 - wc), q * wc
        dpr = -(qo * bo + qw * 1.02) / vp_ct + aquifer * (pr0 - pr)
        return [dpr, qo]

    sol = solve_ivp(rhs, (0, n_days), [pr0, 0.0], t_eval=np.arange(n_days), method="RK45", max_step=5.0)
    pr, np_ = sol.y
    wc = np.clip([wc_of(v) for v in np_], 0, 0.99)
    q = np.array([max(float(qfun([[min(max(p, 0.45 * pr0), 1.02 * pr0), w]])[0]), 0) for p, w in zip(pr, wc)])
    gor = np.where(pr >= pb, well.fluid.gor, well.fluid.gor * (1 + 1.8 * (pb - pr) / pb))
    # downtime: random short stops + run-life failures for pumps
    uptime = np.ones(n_days)
    for _ in range(rng.poisson(5)):
        d = rng.integers(0, n_days)
        uptime[d] = rng.uniform(0.2, 0.9)
    if well.lift in ("esp", "pcp", "srp"):
        t_fail = rng.weibull(1.5) * {"esp": 600, "pcp": 400, "srp": 900}[well.lift]
        if t_fail < n_days - 120:
            d0 = int(t_fail)
            uptime[d0:d0 + {"esp": 18, "pcp": 5, "srp": 4}[well.lift]] = 0.0
    df = pd.DataFrame({
        "date": START + pd.to_timedelta(np.arange(n_days), "D"),
        "well": well.name,
        "q_liquid": q * uptime, "wc": wc, "q_oil": q * (1 - wc) * uptime, "q_water": q * wc * uptime,
        "gor": gor, "q_gas_mscf": q * (1 - wc) * gor / 1000 * uptime, "uptime": uptime,
        "whp": well.comp.whp + rng.normal(0, 4, n_days),
        "pr_true": pr,
    })
    # Allocation noise (daily allocated rates are not exact)
    for c in ["q_liquid", "q_oil", "q_water", "q_gas_mscf"]:
        df[c] = (df[c] * (1 + rng.normal(0, 0.025, n_days))).clip(lower=0).round(1)
    df["wc"] = df["wc"].round(4)
    df["gor"] = df["gor"].round(1)
    df["whp"] = df["whp"].round(1)
    df["pr_true"] = df["pr_true"].round(1)
    return df


def well_tests(prod: pd.DataFrame, well: Well, rng):
    """Monthly test-separator tests and semi-annual static surveys (with gaps)."""
    rows = []
    pb = well.fluid.bubble_point()
    for d in range(10, len(prod), 30):
        if rng.random() < 0.12:
            continue  # missed test
        r = prod.iloc[d]
        if r["uptime"] < 0.9:
            continue
        ql = r["q_liquid"] / max(r["uptime"], 1e-3) * (1 + rng.normal(0, 0.03))
        wc = float(np.clip(r["wc"] + rng.normal(0, 0.015), 0, 1))
        pwf = float(ipr.composite_pwf(ql, r["pr_true"], well.res.j, min(pb, r["pr_true"]))) + rng.normal(0, 15)
        rows.append({"date": r["date"], "well": well.name, "test_type": "rate", "q_liquid": round(ql, 1), "wc": round(wc, 3),
                     "gor": round(r["gor"] * (1 + rng.normal(0, 0.05)), 1),
                     "pwf_gauge": round(pwf, 1) if well.lift in ("esp", "none", "gas_lift") else None,
                     "fluid_level_ft": None, "p_static": None})
        if well.lift in ("srp", "pcp"):
            grad = vlp.static_gradient(well, wc)
            pump_tvd = well.comp.tvd - 200
            fl = pump_tvd - max(pwf - 60 - grad * 200, 0) / grad
            rows[-1]["fluid_level_ft"] = round(fl + rng.normal(0, 40), 0)
    for d in range(60, len(prod), 180):
        if rng.random() < 0.3:
            continue
        r = prod.iloc[d]
        rows.append({"date": r["date"], "well": well.name, "test_type": "static_survey", "q_liquid": None, "wc": None,
                     "gor": None, "pwf_gauge": None, "fluid_level_ft": None,
                     "p_static": round(r["pr_true"] + rng.normal(0, 25), 1)})
    return pd.DataFrame(rows)
