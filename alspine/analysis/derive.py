"""Missing-data derivation (IFPR 7.4): every derived value carries method + confidence."""
from __future__ import annotations

import pandas as pd

from ..physics import ipr, pvt, vlp
from . import data
from .offset import idw_estimate


def derive_inputs(name: str):
    rec = data.well_record(name)
    w = data.get_well(name)
    t = data.tests()
    tw = t[t.well == rec["name"]].sort_values("date")
    out = []

    # Bubble point
    if rec["fluid"].get("pb") is None:
        pb = pvt.standing_pb(w.fluid.gor, w.fluid.gas_sg, w.fluid.api, w.fluid.t_res)
        out.append({"input": "pb", "value": round(float(pb), 1), "unit": "psia",
                    "method": "Standing correlation from GOR, gas gravity, API, temperature", "confidence": "medium",
                    "status": "derived"})
    else:
        out.append({"input": "pb", "value": rec["fluid"]["pb"], "unit": "psia", "method": "lab PVT", "confidence": "high", "status": "measured"})

    # Reservoir pressure
    st = tw[tw.test_type == "static_survey"]
    if len(st):
        r = st.iloc[-1]
        age = (data.production().date.max() - r["date"]).days
        out.append({"input": "pr", "value": float(r["p_static"]), "unit": "psia", "method": f"static survey {r['date'].date()} ({age} d old)",
                    "confidence": "high" if age < 120 else "medium", "status": "measured"})
    else:
        est = idw_estimate(name, "res.pr")
        out.append({"input": "pr", "value": est["estimate"] if est else None, "unit": "psia",
                    "method": "offset wells (IDW) - no survey on this well", "confidence": "low", "status": "derived",
                    "detail": est})

    # Productivity index
    rt = tw[tw.test_type == "rate"]
    j_val, j_meth, j_conf = None, None, None
    if len(rt):
        r = rt.iloc[-1]
        pb = min(w.fluid.bubble_point(), w.res.pr)
        if not pd.isna(r.get("pwf_gauge")):
            j_val = ipr.j_from_test(r["q_liquid"], r["pwf_gauge"], w.res.pr, pb)
            j_meth, j_conf = f"back-calculated from test {r['date'].date()} rate and gauge BHP", "medium"
        elif not pd.isna(r.get("fluid_level_ft")):
            pwf = 50 + vlp.static_gradient(w, r["wc"]) * (w.comp.tvd - r["fluid_level_ft"])
            j_val = ipr.j_from_test(r["q_liquid"], pwf, w.res.pr, pb)
            j_meth, j_conf = f"test rate + BHP from acoustic fluid level {r['date'].date()}", "medium"
        else:
            # flowing BHP from wellhead pressure via VLP
            pwf = vlp.traverse(w, r["q_liquid"], w.comp.whp, wc=r["wc"])
            j_val = ipr.j_from_test(r["q_liquid"], pwf, w.res.pr, pb)
            j_meth, j_conf = f"test rate + BHP from WHP via Beggs-Brill VLP {r['date'].date()}", "low-medium"
    if j_val is None:
        mu = float(pvt.beggs_robinson_dead(w.fluid.api, w.fluid.t_res))
        j_val = float(ipr.darcy_j(w.res.k_md, w.res.h_ft, mu, 1.2))
        j_meth, j_conf = "Darcy radial flow from log k-h", "low"
    out.append({"input": "j", "value": round(float(j_val), 3), "unit": "STB/d/psi", "method": j_meth,
                "confidence": j_conf, "status": "derived", "engine_value": w.res.j})

    # Water cut and GOR: last valid test, with trend interpolation
    if len(rt):
        r = rt.iloc[-1]
        out.append({"input": "wc", "value": float(r["wc"]), "unit": "fraction", "method": f"last valid test {r['date'].date()}",
                    "confidence": "medium", "status": "measured"})
        out.append({"input": "gor", "value": float(r["gor"]), "unit": "scf/STB", "method": f"last valid test {r['date'].date()}",
                    "confidence": "medium", "status": "measured"})

    # Deviation survey and temperature
    der = rec.get("derived", {})
    if "survey" in der:
        out.append({"input": "deviation_survey", "value": f"J-profile, max inc {w.comp.max_inclination:.1f} deg",
                    "method": der["survey"]["method"], "confidence": der["survey"]["confidence"], "status": "derived"})
    out.append({"input": "temperature_profile", "value": f"{w.fluid.t_surf:.0f} -> {w.fluid.t_res:.0f} F",
                "method": "linear geothermal gradient surface-to-reservoir", "confidence": "medium", "status": "derived"})
    for k, v in der.items():
        if k not in ("survey",) and not any(o["input"] == k for o in out):
            out.append({"input": k, "value": None, "method": v["method"], "confidence": v["confidence"], "status": "derived"})
    n_der = sum(o["status"] == "derived" for o in out)
    return {"well": rec["name"], "inputs": out, "n_derived": n_der,
            "note": "derived inputs get wider Monte Carlo distributions automatically"}
