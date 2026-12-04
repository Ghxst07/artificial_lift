"""Electrical submersible pump: catalogue, affinity laws, operating point and design.

Pump models are generic (illustrative catalogue, not vendor data). Per-stage
head at 60 Hz: H = h0 (1 - 0.25 x - 0.75 x^2), x = q/q_max. Efficiency peaks
at the best efficiency point (BEP). Affinity laws: Q ~ f, H ~ f^2, P ~ f^3.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import numpy as np
from scipy.optimize import brentq

from . import ipr, pvt, vlp
from .well import Well

PUMPS = {
    "AL-400":  dict(q_max=750.0,  q_bep=450.0,  h0=22.0, eta_max=0.58, od=4.00, cost_stage=900.0),
    "AL-1000": dict(q_max=1700.0, q_bep=1000.0, h0=28.0, eta_max=0.65, od=4.00, cost_stage=1100.0),
    "AL-1600": dict(q_max=2700.0, q_bep=1600.0, h0=30.0, eta_max=0.67, od=4.56, cost_stage=1300.0),
    "AL-2500": dict(q_max=4200.0, q_bep=2500.0, h0=34.0, eta_max=0.70, od=5.13, cost_stage=1500.0),
    "AL-5000": dict(q_max=8000.0, q_bep=5000.0, h0=42.0, eta_max=0.73, od=5.38, cost_stage=2100.0),
}
MOTORS_HP = [30, 60, 100, 150, 225, 300, 450, 600]
ROR = (0.70, 1.30)          # recommended operating range as fraction of BEP rate (vendor-specific)
GAS_LIMIT = {"none": 0.10, "separator": 0.30, "gas_handler": 0.45}
MOTOR_EFF, PF = 0.85, 0.85


def stage_head(model, q, freq=60.0, wear=1.0):
    p = PUMPS[model]
    s = freq / 60.0
    x = np.asarray(q, float) / (p["q_max"] * s)
    return np.maximum(p["h0"] * s ** 2 * (1 - 0.25 * x - 0.75 * x ** 2) * wear, 0.0)


def stage_eff(model, q, freq=60.0):
    p = PUMPS[model]
    r = np.asarray(q, float) / (p["q_bep"] * freq / 60.0)
    return np.clip(p["eta_max"] * (2 * r - r ** 2), 0.02, None)


def bhp(model, q, stages, sg, freq=60.0, wear=1.0):
    """Brake horsepower: HP = 7.366e-6 q H SG / eta."""
    return 7.366e-6 * q * stage_head(model, q, freq, wear) * stages * sg / stage_eff(model, q, freq)


@dataclass
class ESPDesign:
    model: str = "AL-1000"
    stages: int = 150
    freq: float = 60.0
    motor_hp: int = 150
    motor_volts: float = 2300.0
    setting_md: float = 6500.0
    gas_handling: str = "none"
    wear: float = 1.0       # head degradation factor (1 = new)

    def to_dict(self):
        return asdict(self)


def mixture_sg(well: Well, wc=None):
    return vlp.static_gradient(well, wc) / 0.433


def intake_pressure(well: Well, pwf, setting_md, wc=None):
    """Pump intake pressure from flowing BHP minus the liquid column between pump and perfs."""
    dtvd = well.comp.tvd - float(well.comp.tvd_at(setting_md))
    return pwf - vlp.static_gradient(well, wc) * dtvd


def operating_point(well: Well, d: ESPDesign, pr=None, wc=None, whp=None, cache: "vlp.VLPCache | None" = None):
    """Solve pump-well coupling: intake + pump dP = discharge requirement."""
    pr = well.res.pr if pr is None else pr
    wc = well.fluid.wc if wc is None else wc
    whp = well.comp.whp if whp is None else whp
    pb = min(well.fluid.bubble_point(), pr)
    sg = mixture_sg(well, wc)
    qm = ipr.qmax(pr, well.res.j, pb)

    def p_dis(q):
        if cache is not None:
            return float(cache(q, wc)[0]) + (whp - well.comp.whp)
        return vlp.traverse(well, q, whp, md_bot=d.setting_md, wc=wc, step=150.0)

    def resid(q):
        pwf = float(ipr.composite_pwf(q, pr, well.res.j, pb))
        pin = intake_pressure(well, pwf, d.setting_md, wc)
        dp = d.stages * float(stage_head(d.model, q, d.freq, d.wear)) * 0.433 * sg
        return pin + dp - p_dis(q)

    lo, hi = 1.0, min(qm * 0.999, PUMPS[d.model]["q_max"] * d.freq / 60.0 * 0.999)
    if resid(lo) < 0:
        return {"q": 0.0, "status": "no flow: pump cannot overcome discharge pressure"}
    if resid(hi) > 0:
        q = hi
        status = "inflow-limited (pumped off)"
    else:
        q = brentq(resid, lo, hi, xtol=0.5)
        status = "ok"
    pwf = float(ipr.composite_pwf(q, pr, well.res.j, pb))
    pin = intake_pressure(well, pwf, d.setting_md, wc)
    head = d.stages * float(stage_head(d.model, q, d.freq, d.wear))
    hp = float(bhp(d.model, q, d.stages, sg, d.freq, d.wear))
    t_int = float(well.temperature(d.setting_md))
    gvf = float(pvt.free_gas_fraction(well.fluid, max(pin, 15.0), t_int))
    bep = PUMPS[d.model]["q_bep"] * d.freq / 60.0
    load = hp / (d.motor_hp * d.freq / 60.0)
    amps = hp * 746 / (math.sqrt(3) * d.motor_volts * PF * MOTOR_EFF)
    # Motor temperature rise: losses over coolant velocity past the motor (annulus flow)
    ann = math.pi / 4 * ((well.comp.casing_id / 12) ** 2 - (PUMPS[d.model]["od"] / 12) ** 2)
    v = q * 5.615 / 86400 / max(ann, 1e-3)
    t_motor = t_int + 0.9 * hp * (1 - MOTOR_EFF) / (0.05 + v) ** 0.6
    return {
        "q": round(q, 1), "q_oil": round(q * (1 - wc), 1), "pwf": round(pwf, 1), "p_intake": round(pin, 1),
        "p_discharge": round(pin + head * 0.433 * sg, 1), "tdh_ft": round(head, 1), "bhp": round(hp, 1),
        "motor_load": round(load, 3), "amps": round(amps, 1), "t_motor": round(t_motor, 1),
        "t_intake": round(t_int, 1), "gvf_intake": round(gvf, 3), "q_bep": round(bep, 1),
        "ror_low": round(ROR[0] * bep, 1), "ror_high": round(ROR[1] * bep, 1),
        "in_ror": bool(ROR[0] * bep <= q <= ROR[1] * bep), "efficiency": round(float(stage_eff(d.model, q, d.freq)), 3),
        "status": status, "frequency": d.freq,
    }


def design(well: Well, target_q=None, target_pwf=None, freqs=(50.0, 55.0, 60.0, 65.0)):
    """Enumerate pump models x gas handling; size stages and motor; pick best NPV-proxy.

    Objective follows IFPR 4.7.5: maximise value (oil revenue - power) with a
    tie-break on efficiency at BEP. Returns the chosen design and all candidates.
    """
    pb = well.fluid.bubble_point()
    pr, j = well.res.pr, well.res.j
    if target_q is None:
        target_q = ipr.target_rate(well, target_pwf)
    pwf = float(ipr.composite_pwf(target_q, pr, j, pb))
    setting_md = max(well.comp.md - 300.0, 500.0)
    if well.comp.max_inclination > 60:  # keep the pump in the tangent above high build
        setting_md = min(setting_md, well.comp.kickoff_md + 1500)
    pin = intake_pressure(well, pwf, setting_md)
    pdis = vlp.traverse(well, target_q, well.comp.whp, md_bot=setting_md, step=100.0)
    sg = mixture_sg(well)
    tdh = (pdis - pin) / (0.433 * sg)
    t_int = float(well.temperature(setting_md))
    gvf = float(pvt.free_gas_fraction(well.fluid, max(pin, 15.0), t_int))
    gas = "none" if gvf <= GAS_LIMIT["none"] else "separator" if gvf <= GAS_LIMIT["separator"] else "gas_handler"
    cands = []
    for model, pm in PUMPS.items():
        for freq in freqs:
            bep = pm["q_bep"] * freq / 60
            frac = target_q / bep
            ok_ror = ROR[0] <= frac <= ROR[1]
            h = float(stage_head(model, target_q, freq))
            if h <= 0.5:
                cands.append({"model": model, "freq": freq, "feasible": False, "reasons": [f"rate {target_q:.0f} beyond pump curve at {freq:.0f} Hz"]})
                continue
            stages = int(math.ceil(tdh / h))
            hp = float(bhp(model, target_q, stages, sg, freq))
            motor = next((m for m in MOTORS_HP if m >= hp * 1.15), None)
            reasons = []
            if not ok_ror:
                reasons.append(f"rate {target_q:.0f} outside ROR {ROR[0]*bep:.0f}-{ROR[1]*bep:.0f} bpd")
            if stages > 450:
                reasons.append(f"{stages} stages exceeds 450-stage housing limit")
            if motor is None:
                reasons.append(f"{hp:.0f} HP exceeds largest motor")
            if gvf > GAS_LIMIT["gas_handler"]:
                reasons.append(f"intake free gas {gvf:.0%} above gas-handler limit")
            if pm["od"] + 0.8 > well.comp.casing_id:
                reasons.append("pump OD too large for casing")
            eff = float(stage_eff(model, target_q, freq))
            kw = hp * 0.7457 / MOTOR_EFF
            power_cost_yr = kw * 24 * 365 * well.econ.power_cost
            capex = 120_000 + stages * pm["cost_stage"] + (motor or 600) * 400 + {"none": 0, "separator": 25_000, "gas_handler": 60_000}[gas]
            cands.append({
                "model": model, "freq": freq, "stages": stages, "motor_hp": motor, "bhp": round(hp, 1), "efficiency": round(eff, 3),
                "frac_bep": round(frac, 2), "feasible": not reasons, "reasons": reasons,
                "power_kw": round(kw, 1), "power_cost_yr": round(power_cost_yr), "capex": round(capex),
                "kwh_per_bbl": round(kw * 24 / max(target_q, 1), 2),
            })
    feas = [c for c in cands if c["feasible"]]
    oil_value = target_q * (1 - well.fluid.wc) * well.econ.oil_price * 365
    for c in cands:
        if "capex" not in c:
            continue
        c["value_proxy_yr"] = round(oil_value - c["power_cost_yr"] - c["capex"] / well.econ.years)
    # Design at 60 Hz when possible to keep VSD headroom both ways; otherwise the best other frequency
    pool = [c for c in feas if c["freq"] == 60.0] or feas
    best = max(pool, key=lambda c: (c["value_proxy_yr"], c["efficiency"])) if pool else None
    d = None
    if best:
        d = ESPDesign(model=best["model"], stages=best["stages"], freq=best["freq"], motor_hp=best["motor_hp"],
                      setting_md=round(setting_md), gas_handling=gas)
    return {
        "target_q": round(target_q, 1), "target_pwf": round(pwf, 1), "setting_md": round(setting_md),
        "p_intake": round(pin, 1), "p_discharge": round(pdis, 1), "tdh_ft": round(tdh, 1),
        "gvf_intake": round(gvf, 3), "gas_handling": gas, "candidates": cands,
        "design": d.to_dict() if d else None,
        "feasible": d is not None,
        "method": "catalogue enumeration x stage sizing at design rate; affinity laws for VSD range",
    }
