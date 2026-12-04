"""Hard-limit screening of the six lift methods (editable vendor envelopes)."""
from __future__ import annotations

import copy

from ..physics import ipr, lifts, pvt, vlp
from ..physics.well import Well

METHODS = ["srp", "gas_lift", "pcp", "plunger", "esp", "hydraulic"]
LABELS = {"srp": "Sucker rod pump", "gas_lift": "Gas lift", "pcp": "Progressive cavity pump",
          "plunger": "Plunger lift", "esp": "Electrical submersible pump", "hydraulic": "Hydraulic (jet/piston)"}

# Editable envelopes (IFPR 4.6: limits vary by manufacturer).
LIMITS = {
    "srp":       dict(min_rate=5, max_rate=2000, max_depth=12000, max_temp=550, max_incl=55, max_dls=6, max_gvf=0.6,
                      max_sand_ppm=200, max_visc=5000, offshore_ok=False),
    "gas_lift":  dict(min_rate=100, max_rate=30000, max_depth=15000, max_temp=400, max_incl=90, max_dls=20, max_gvf=1.0,
                      max_sand_ppm=1000, max_visc=300, offshore_ok=True, needs_gas=True),
    "pcp":       dict(min_rate=5, max_rate=4500, max_depth=7000, max_temp=300, max_incl=60, max_dls=5, max_gvf=0.4,
                      max_sand_ppm=5000, max_visc=50000, offshore_ok=False, max_h2s=2.0),
    "plunger":   dict(min_rate=1, max_rate=200, max_depth=16000, max_temp=500, max_incl=60, max_dls=10, max_gvf=1.0,
                      max_sand_ppm=50, max_visc=100, offshore_ok=True, glr_per_kft=400),
    "esp":       dict(min_rate=200, max_rate=30000, max_depth=15000, max_temp=400, max_incl=90, max_dls=10, max_gvf=0.45,
                      max_sand_ppm=200, max_visc=400, offshore_ok=True),
    "hydraulic": dict(min_rate=50, max_rate=20000, max_depth=18000, max_temp=500, max_incl=90, max_dls=24, max_gvf=0.5,
                      max_sand_ppm=500, max_visc=800, offshore_ok=True),
}

# Qualitative ratings (IFPR Table 4.1) mapped 1 (poor) .. 4 (excellent)
RATINGS = {
    #            free_gas solids viscous deviation footprint efficiency
    "srp":       (2, 2, 3, 1, 1, 3),
    "gas_lift":  (4, 3, 2, 4, 4, 1),
    "pcp":       (2, 3, 4, 2, 2, 4),
    "plunger":   (4, 1, 1, 2, 3, 3),
    "esp":       (1, 2, 2, 3, 4, 3),
    "hydraulic": (3, 2, 3, 3, 3, 1),
}
SERVICE_AVAILABILITY = {"srp": 0.9, "gas_lift": 0.8, "pcp": 0.7, "plunger": 0.6, "esp": 0.85, "hydraulic": 0.5}


def conditions(well: Well):
    """Well conditions used by screening (computed, tagged 'calculated')."""
    pb = well.fluid.bubble_point()
    q_t = ipr.target_rate(well)
    pwf_t = ipr.target_pwf(well)
    pump_md = well.comp.md - 200
    pin = pwf_t - vlp.static_gradient(well) * (well.comp.tvd - float(well.comp.tvd_at(pump_md)))
    t_bh = well.fluid.t_res
    gvf = float(pvt.free_gas_fraction(well.fluid, max(pin, 15.0), float(well.temperature(pump_md))))
    visc = float(pvt.beggs_robinson_dead(well.fluid.api, t_bh))
    return {"target_rate": round(q_t, 1), "target_pwf": round(pwf_t, 1), "pb": round(pb, 1), "intake_gvf": round(gvf, 3),
            "bh_temp": t_bh, "dead_oil_visc_cp": round(visc, 1), "depth_tvd": well.comp.tvd,
            "max_incl": round(well.comp.max_inclination, 1), "dls": well.comp.max_dls,
            "sand_ppm": well.res.sand_ppm, "glr": round(well.fluid.gor * (1 - well.fluid.wc)),
            "offshore": well.comp.offshore, "h2s_pct": well.res.h2s_pct}


def screen(well: Well, limits: dict | None = None, gas_available: bool = True):
    lim = copy.deepcopy(LIMITS)
    for m, over in (limits or {}).items():
        lim[m].update(over)
    c = conditions(well)
    out = {}
    for m in METHODS:
        L = lim[m]
        r = []
        if c["target_rate"] > L["max_rate"]:
            r.append(f"target {c['target_rate']:.0f} bpd > max {L['max_rate']}")
        if c["target_rate"] < L["min_rate"]:
            r.append(f"target {c['target_rate']:.0f} bpd < min {L['min_rate']}")
        if c["depth_tvd"] > L["max_depth"]:
            r.append(f"depth {c['depth_tvd']:.0f} ft > {L['max_depth']}")
        if c["bh_temp"] > L["max_temp"]:
            r.append(f"temperature {c['bh_temp']:.0f} F > {L['max_temp']}")
        if c["max_incl"] > L["max_incl"]:
            r.append(f"inclination {c['max_incl']:.0f} deg > {L['max_incl']}")
        if c["dls"] > L["max_dls"]:
            r.append(f"dogleg {c['dls']} deg/100ft > {L['max_dls']}")
        if c["intake_gvf"] > L["max_gvf"]:
            r.append(f"intake free gas {c['intake_gvf']:.0%} > {L['max_gvf']:.0%}")
        if c["sand_ppm"] > L["max_sand_ppm"]:
            r.append(f"sand {c['sand_ppm']} ppm > {L['max_sand_ppm']}")
        if c["dead_oil_visc_cp"] > L["max_visc"]:
            r.append(f"viscosity {c['dead_oil_visc_cp']} cP > {L['max_visc']}")
        if c["offshore"] and not L["offshore_ok"]:
            r.append("not suited to offshore footprint")
        if L.get("needs_gas") and not gas_available:
            r.append("no injection gas available")
        if "max_h2s" in L and c["h2s_pct"] > L["max_h2s"]:
            r.append(f"H2S {c['h2s_pct']}% > elastomer limit")
        if "glr_per_kft" in L and c["glr"] < L["glr_per_kft"] * c["depth_tvd"] / 1000:
            r.append(f"GLR {c['glr']} < {L['glr_per_kft'] * c['depth_tvd'] / 1000:.0f} scf/bbl needed")
        out[m] = {"pass": not r, "reasons": r, "label": LABELS[m]}
    return {"conditions": c, "results": out, "limits_used": lim,
            "passed": [m for m in METHODS if out[m]["pass"]]}


def operability_score(method: str, cond: dict) -> float:
    """0..1 score from qualitative ratings weighted by how much each condition matters here."""
    fg, so, vi, de, fp, ef = RATINGS[method]
    w_gas = min(cond["intake_gvf"] / 0.2, 1.0)
    w_sol = min(cond["sand_ppm"] / 100.0, 1.0)
    w_vis = min(cond["dead_oil_visc_cp"] / 50.0, 1.0)
    w_dev = min(cond["max_incl"] / 30.0, 1.0)
    w_fp = 1.0 if cond["offshore"] else 0.2
    ws = [w_gas, w_sol, w_vis, w_dev, w_fp, 0.5]
    vals = [fg, so, vi, de, fp, ef]
    return round(sum(w * v for w, v in zip(ws, vals)) / (4 * sum(ws)), 3)
