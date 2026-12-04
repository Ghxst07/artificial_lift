"""Preliminary designers: progressive cavity pump, plunger lift, hydraulic jet and piston pump."""
from __future__ import annotations

import math

import numpy as np

from . import ipr, pvt, vlp
from .well import Well

# ------------------------------------------------------------------ PCP
PCP_MODELS = {  # displacement bbl/d/rpm, pressure rating psi
    "PC-0.5-2000": (0.5, 2000.0), "PC-1.0-3000": (1.0, 3000.0), "PC-2.0-2500": (2.0, 2500.0),
    "PC-1.5-4000": (1.5, 4000.0), "PC-3.0-3500": (3.0, 3500.0), "PC-3.5-2000": (3.5, 2000.0), "PC-5.0-1500": (5.0, 1500.0),
}
ELASTOMERS = {"NBR": 250.0, "HNBR": 300.0, "FKM": 350.0}   # max temperature degF
ROD_TORQUE = {0.875: 1600.0, 1.0: 2400.0, 1.125: 3500.0}   # ft-lbf limit


def pcp_volumetric_eff(dp, rating, visc_cp):
    slip = 0.25 * (dp / rating) ** 1.2 / max(visc_cp, 1.0) ** 0.25
    return float(np.clip(1 - slip, 0.3, 0.98))


def pcp_torque(disp, dp, rpm=None):
    """Hydraulic torque (ft-lbf) = 0.0894 V dP, plus friction ~ 50 + 0.1 rpm."""
    return 0.0894 * disp * dp + 50.0 + 0.1 * (rpm or 0.0)


def pcp_design(well: Well, target_q=None):
    pb = well.fluid.bubble_point()
    if target_q is None:
        target_q = ipr.target_rate(well)
    pwf = float(ipr.composite_pwf(target_q, well.res.pr, well.res.j, pb))
    pump_md = well.comp.md - 150
    grad = vlp.static_gradient(well)
    p_int = max(pwf - grad * (well.comp.tvd - float(well.comp.tvd_at(pump_md))), 30.0)
    dp = well.comp.whp + grad * float(well.comp.tvd_at(pump_md)) - p_int
    t_pump = float(well.temperature(pump_md))
    visc = float(pvt.beggs_robinson_dead(well.fluid.api, t_pump))
    aromatic = well.fluid.api > 35
    cands = []
    for name, (disp, rating) in PCP_MODELS.items():
        eta = pcp_volumetric_eff(dp, rating, visc)
        rpm = target_q / (disp * eta)
        tq = pcp_torque(disp, dp, rpm)
        rod = next((r for r, lim in ROD_TORQUE.items() if lim >= tq * 1.2), None)
        elast = next((e for e, tmax in ELASTOMERS.items() if tmax >= t_pump + 20 and not (aromatic and e == "NBR")), None)
        reasons = []
        if dp > 0.8 * rating:
            reasons.append(f"differential {dp:.0f} psi > 80% of {rating:.0f} psi rating")
        if not 50 <= rpm <= 450:
            reasons.append(f"speed {rpm:.0f} rpm outside 50-450")
        if rod is None:
            reasons.append(f"torque {tq:.0f} ft-lbf exceeds rod limits")
        if elast is None:
            reasons.append("no elastomer for temperature/aromatics")
        if well.res.h2s_pct > 2 and elast == "NBR":
            reasons.append("H2S with NBR")
        hp = tq * rpm / 5252.0
        cands.append(dict(model=name, rpm=round(rpm), vol_eff=round(eta, 3), torque_ftlb=round(tq), rod_in=rod,
                          elastomer=elast, hp=round(hp, 1), feasible=not reasons, reasons=reasons,
                          kwh_per_bbl=round(hp * 0.7457 / 0.8 * 24 / max(target_q, 1), 3)))
    feas = sorted([c for c in cands if c["feasible"]], key=lambda c: c["rpm"])
    return {"target_q": round(target_q, 1), "pump_md": round(pump_md), "differential_psi": round(dp),
            "pump_temp_f": round(t_pump), "dead_oil_visc_cp": round(visc, 1), "candidates": cands,
            "design": feas[0] if feas else None, "feasible": bool(feas),
            "method": "Q = V x rpm x eta_v (slip vs dP); T = 0.0894 V dP + friction; lowest rpm wins"}


# ------------------------------------------------------------------ Plunger lift
def plunger_design(well: Well, q_gas_mscf=None):
    """Feasibility by GLR rule and Foss & Gaul minimum casing pressure; cycle grid search."""
    wc = well.fluid.wc
    depth_kft = well.comp.tvd / 1000
    glr = well.fluid.gor * (1 - wc)
    glr_req = 400 * depth_kft
    q_liq = 30.0 if q_gas_mscf is None else max(q_gas_mscf * 1000 / max(glr, 1), 1)
    # Foss & Gaul (simplified): Pc_min = (Pp + Pt + (Plh + Plf) * slug) * (1 + D/K)
    tub_area = math.pi / 4 * well.comp.tubing_id ** 2
    p_plunger = 10.0 / tub_area
    slug_bbl = 1.0
    slug_ft = slug_bbl * 5.615 / (tub_area / 144)
    p_slug = vlp.static_gradient(well) * slug_ft
    k_fg = 33500.0
    pc_min = (p_plunger + well.comp.whp + p_slug + 0.002 * slug_ft) * (1 + well.comp.tvd / k_fg)
    cycles = []
    for t_close in [30, 60, 90, 120, 180]:          # minutes shut-in (buildup)
        for t_after in [10, 30, 60, 90]:             # afterflow minutes
            build = well.res.pr * (1 - math.exp(-t_close / 90)) * 0.8
            rise_min = well.comp.tvd / 750.0          # ~750 ft/min target arrival velocity
            ok = build >= pc_min
            cyc_min = t_close + rise_min + t_after + well.comp.tvd / 250.0
            liq_cycle = min(slug_bbl * (build / max(pc_min, 1)), 3.0)
            cpd = 1440.0 / cyc_min
            gas = (glr * liq_cycle * cpd + 20 * t_after * cpd) / 1000.0
            cycles.append(dict(close_min=t_close, afterflow_min=t_after, cycles_per_day=round(cpd, 1),
                               liquid_bpd=round(liq_cycle * cpd, 1) if ok else 0.0, gas_mscf_d=round(gas, 1) if ok else 0.0,
                               arrival_ok=ok))
    best = max(cycles, key=lambda c: c["gas_mscf_d"])
    reasons = []
    if glr < glr_req:
        reasons.append(f"GLR {glr:.0f} < {glr_req:.0f} scf/bbl rule-of-thumb for {well.comp.tvd:.0f} ft")
    if best["liquid_bpd"] <= 0:
        reasons.append("casing build-up cannot reach Foss & Gaul minimum")
    return {"glr": round(glr), "glr_required": round(glr_req), "pc_min_psi": round(pc_min),
            "best_cycle": best, "feasible": not reasons, "reasons": reasons,
            "design": best if not reasons else None, "q_liquid_capacity": best["liquid_bpd"],
            "method": "GLR rule (400 scf/bbl/1000 ft), Foss & Gaul min casing pressure, cycle grid search"}


# ------------------------------------------------------------------ Hydraulic jet pump
def jet_hm(m, r, kn=0.03, ktd=0.2):
    """Cunningham/Petrie dimensionless pressure ratio N(M, R)."""
    num = 2 * r + (1 - 2 * r) * (m ** 2 * r ** 2) / (1 - r) ** 2 - (1 + ktd) * r ** 2 * (1 + m) ** 2
    return num / ((1 + kn) - num)


def jet_design(well: Well, target_q=None, p_surface=3500.0, power_sg=0.9):
    pb = well.fluid.bubble_point()
    if target_q is None:
        target_q = ipr.target_rate(well)
    pwf = float(ipr.composite_pwf(target_q, well.res.pr, well.res.j, pb))
    pump_md = well.comp.md - 100
    tvd = float(well.comp.tvd_at(pump_md))
    p_s = max(pwf - vlp.static_gradient(well) * (well.comp.tvd - tvd), 50.0)
    sg_s = vlp.static_gradient(well) / 0.433
    cands = []
    for r in [0.20, 0.25, 0.31, 0.40, 0.50, 0.60]:
        for an in [0.0064, 0.0104, 0.0167, 0.0271, 0.0441, 0.0715]:     # nozzle area, in2
            p_n = p_surface + 0.433 * power_sg * tvd - 200.0              # nozzle pressure less friction
            qn = 832.0 * an * math.sqrt(max(p_n - p_s, 0) / power_sg)
            # discharge = mixed column to surface (crude: average gradient)
            sg_mix = (qn * power_sg + target_q * sg_s) / (qn + target_q)
            p_d = well.comp.whp + 0.433 * sg_mix * tvd * 0.95
            n_req = (p_d - p_s) / max(p_n - p_d, 1)
            ms = np.linspace(0.01, 2.5, 250)
            ns = jet_hm(ms, r)
            ok = ns >= n_req
            if not ok.any():
                continue
            m = float(ms[ok][-1])
            qs = m * qn * power_sg / sg_s
            mc = (1 - r) / r * math.sqrt(p_s / (1.35 * max(p_n - p_s, 1)))
            hp = 1.7e-5 * qn * p_surface
            reasons = []
            if m > mc:
                reasons.append(f"cavitation: M {m:.2f} > Mc {mc:.2f}")
            if qs < target_q:
                reasons.append(f"capacity {qs:.0f} < target {target_q:.0f}")
            cands.append(dict(area_ratio=r, nozzle_in2=an, q_power_bpd=round(qn), M=round(m, 3), N=round(n_req, 3),
                              q_suction_bpd=round(qs), m_cavitation=round(mc, 3), surface_hp=round(hp, 1),
                              efficiency=round(m * n_req, 3), feasible=not reasons, reasons=reasons))
    feas = sorted([c for c in cands if c["feasible"]], key=lambda c: c["surface_hp"])
    return {"target_q": round(target_q, 1), "p_suction": round(p_s), "candidates_evaluated": len(cands),
            "top3": feas[:3], "design": feas[0] if feas else None, "feasible": bool(feas),
            "method": "Cunningham H-M curves (Kn=0.03, Ktd=0.2), cavitation index Ic=1.35, min surface HP"}


def piston_design(well: Well, target_q=None, pe_ratio=0.8, pump_eff=0.85):
    pb = well.fluid.bubble_point()
    if target_q is None:
        target_q = ipr.target_rate(well)
    q_power = target_q * pe_ratio / pump_eff
    tvd = well.comp.tvd
    p_surface = (vlp.static_gradient(well) * tvd + well.comp.whp) * pe_ratio + 400
    hp = 1.7e-5 * q_power * p_surface
    return {"target_q": round(target_q, 1), "pe_ratio": pe_ratio, "q_power_bpd": round(q_power),
            "p_surface_psi": round(p_surface), "surface_hp": round(hp, 1), "feasible": True,
            "design": {"pe_ratio": pe_ratio, "q_power_bpd": round(q_power), "p_surface_psi": round(p_surface)},
            "method": "engine/pump area ratio balance; power fluid = displacement / efficiency (preliminary)"}
