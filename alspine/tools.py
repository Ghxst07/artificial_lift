"""Engine tool functions (plain Python). The MCP server, the web API and tests all call
these, so every number has one source of truth. Every result carries a receipt ID."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import receipts
from .analysis import data, derive, offset, qc, trend
from .monitoring import diagnose as diag
from .physics import esp, gaslift, ipr, lifts, nodal, pvt, srp, vlp
from .selection import ranking, screening, workflow

ROOT = Path(__file__).resolve().parents[1]
_STUDIES: dict = {}


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating,)):
        v = float(o)
        return None if math.isnan(v) or math.isinf(v) else v
    if isinstance(o, float):
        return None if math.isnan(o) or math.isinf(o) else o
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (pd.Timestamp,)):
        return str(o)
    return o


def _wrap(tool, inputs, out, method=None):
    out = _clean(out)
    rid = receipts.issue(tool, inputs, out, method or (out.get("method", "") if isinstance(out, dict) else ""))
    if isinstance(out, dict):
        out["receipt"] = rid
        return out
    return {"result": out, "receipt": rid}


def _thin(curve: dict, n=12):
    k = len(next(iter(curve.values())))
    idx = np.linspace(0, k - 1, min(n, k)).astype(int)
    return {key: [v[i] for i in idx] for key, v in curve.items()}


def _well(name, overrides=None):
    return data.get_well(name, overrides)


def _study(name, overrides=None):
    key = (name.upper(), json.dumps(overrides or {}, sort_keys=True))
    if key not in _STUDIES:
        _STUDIES[key] = workflow.Study(_well(name, overrides))
    return _STUDIES[key]


# ============================================================== data
def list_wells():
    return _wrap("list_wells", {}, {"wells": data.list_wells(),
                                    "note": "synthetic field (physics-generated with noise); W13 is the Module 1 candidate"})


def get_well(well: str):
    rec = data.well_record(well)
    w = _well(well)
    out = {"well": rec["name"], "lift": rec["lift"], "location_m": [rec["x"], rec["y"]],
           "reservoir": rec["res"], "fluid": rec["fluid"] | {"pb_used": round(w.fluid.bubble_point(), 1)},
           "completion": rec["comp"] | {"max_inclination_deg": round(w.comp.max_inclination, 1)},
           "installed_design": rec.get("design"), "install_date": rec.get("install_date"),
           "derived_inputs": rec.get("derived", {}), "has_high_frequency_data": data.hf(rec["name"]) is not None,
           "has_cards": data.cards(rec["name"]) is not None}
    return _wrap("get_well", {"well": well}, out)


def data_quality(well: str):
    df = data.hf(well)
    if df is None:
        p = data.production()
        p = p[p.well == data.well_record(well)["name"]]
        miss = p[["q_oil", "q_liquid", "wc"]].isna().mean().round(4).to_dict()
        return _wrap("data_quality", {"well": well}, {"source": "daily production", "missing_fraction": miss,
                                                     "days": int(len(p)), "uptime_mean": round(float(p.uptime.mean()), 3)})
    _, rep = qc.qc_frame(df)
    return _wrap("data_quality", {"well": well}, rep | {"source": "high-frequency sensors", "rows": int(len(df)),
                                                       "from": str(df.timestamp.min()), "to": str(df.timestamp.max())})


def derive_missing(well: str):
    return _wrap("derive_missing", {"well": well}, derive.derive_inputs(well))


def pvt_at(well: str, pressure_psia: float, temperature_f: float | None = None):
    w = _well(well)
    t = temperature_f if temperature_f is not None else w.fluid.t_res
    pr = {k: round(float(v), 5) for k, v in pvt.properties(w.fluid, pressure_psia, t).items()}
    pr["free_gas_fraction"] = round(float(pvt.free_gas_fraction(w.fluid, pressure_psia, t)), 4)
    return _wrap("pvt", {"well": well, "p": pressure_psia, "t": t}, pr | {
        "method": "Standing pb/Rs/Bo, Vasquez-Beggs co, Beggs-Robinson viscosity, Hall-Yarborough Z (Sutton Tpc/Ppc), McCain water"})


# ============================================================== Module 1
def run_nodal(well: str, whp: float | None = None, wc: float | None = None, pr: float | None = None, j: float | None = None):
    ov = {k: v for k, v in {"comp.whp": whp, "fluid.wc": wc, "res.pr": pr, "res.j": j}.items() if v is not None}
    w = _well(well, ov)
    r = nodal.solve(w)
    r["ipr"], r["vlp"] = _thin(r["ipr"]), _thin(r["vlp"])
    return _wrap("run_nodal", {"well": well, **ov}, r)


def lift_need(well: str):
    st = _study(well)
    r = workflow.lift_need(st)
    r["curves"] = {k: _thin(v) for k, v in r["curves"].items()}
    return _wrap("lift_need", {"well": well}, r | {"method": "nodal IPR/VLP intersection (Brent); target pwf = 35% Pr"})


def screen_lifts(well: str, gas_available: bool = True):
    r = screening.screen(_well(well), gas_available=gas_available)
    r.pop("limits_used", None)
    st = _study(well)
    r["design_feasibility"] = {m: {"feasible": bool(st.designs[m].get("feasible")), "note": st.designs[m].get("reason") or st.designs[m].get("note")}
                               for m in screening.METHODS}
    r["method"] = "hard-limit screening against editable vendor envelopes + designer feasibility"
    return _wrap("screen_lifts", {"well": well, "gas_available": gas_available}, r)


def design_lift(well: str, method: str, target_rate: float | None = None, target_pwf: float | None = None):
    w = _well(well)
    m = method.lower().replace(" ", "_")
    if m == "esp":
        r = esp.design(w, target_q=target_rate, target_pwf=target_pwf)
        r["candidates"] = [c for c in r["candidates"] if c.get("feasible")][:6] or r["candidates"][:6]
        if r["design"]:
            op = esp.operating_point(w, esp.ESPDesign(**r["design"]))
            r["operating_point"] = op
    elif m == "srp":
        r = srp.design(w, target_q=target_rate, target_pwf=target_pwf)
        if r.get("predicted_cards"):
            r["predicted_cards"] = {k: _thin(v, 40) for k, v in r["predicted_cards"].items()}
    elif m == "gas_lift":
        r = gaslift.design(w)
    elif m == "pcp":
        r = lifts.pcp_design(w, target_q=target_rate)
        r["candidates"] = r["candidates"][:6]
    elif m == "plunger":
        r = lifts.plunger_design(w)
    elif m in ("hydraulic", "jet"):
        r = lifts.jet_design(w, target_q=target_rate)
        r["piston_alternative"] = lifts.piston_design(w, target_q=target_rate)
    else:
        return {"error": f"unknown method {method}; use esp, srp, gas_lift, pcp, plunger, hydraulic"}
    return _wrap("design_lift", {"well": well, "method": m, "target_rate": target_rate, "target_pwf": target_pwf}, r)


def run_montecarlo(well: str, n: int = 5000, preset: str = "onshore", seed: int = 42):
    st = _study(well)
    out, _, _ = workflow.run_montecarlo(st, n=n, preset=preset, seed=seed)
    out["derived_inputs_widened"] = list(st.well.derived)
    out["method"] = "Latin Hypercube (scipy qmc), Iman-Conover WC-GOR rank correlation 0.4, batch convergence on P50 NPV (1%)"
    return _wrap("run_montecarlo", {"well": well, "n": n, "preset": preset, "seed": seed}, out)


def rank_lifts(well: str, preset: str = "onshore", weights: dict | None = None):
    st = _study(well)
    out, _, res = workflow.run_montecarlo(st, n=2000, preset=preset)
    if weights:
        wv = np.array([weights.get(c, out["ahp"]["weights"][c]) for c in ranking.CRITERIA], float)
        wv = wv / wv.sum()
        close = ranking.topsis(st.criteria(res), wv)
        out["custom_weights"] = dict(zip(ranking.CRITERIA, wv.round(4).tolist()))
        for i, m in enumerate(st.methods):
            out["methods"][m]["topsis_mean"] = round(float(close[:, i].mean()), 3)
            out["methods"][m]["rank1_share"] = round(float((close.argmax(axis=1) == i).mean()), 3)
        out["ranking"] = sorted(st.methods, key=lambda m: -out["methods"][m]["topsis_mean"])
    table = [{"rank": i + 1, "method": m, "topsis": out["methods"][m]["topsis_mean"], "rank1_share": out["methods"][m]["rank1_share"],
              "p50_npv": out["methods"][m]["npv"]["p50"], "p_success": out["methods"][m]["p_npv_gt_hurdle"]}
             for i, m in enumerate(out.get("ranking", []))]
    return _wrap("rank_lifts", {"well": well, "preset": preset, "weights": weights},
                 {"ranking": table, "ahp": out["ahp"], "excluded": out["excluded"], "rank_stability": out.get("rank_stability"),
                  "criteria": ranking.CRITERIA, "method": "AHP (Saaty eigenvector, CR) weights + TOPSIS per Monte Carlo sample"})


def sensitivity(well: str, method: str | None = None):
    st = _study(well)
    if not st.methods:
        return {"error": "no feasible method"}
    if method is None:
        out, _, _ = workflow.run_montecarlo(st, n=2000)
        method = out["ranking"][0]
    tor = workflow.tornado(st, method)
    sob = workflow.sobol(st, method)
    return _wrap("sensitivity", {"well": well, "method": method}, {"method_evaluated": method, "tornado": tor, "sobol": sob,
                                                                   "method": "OAT tornado P10/P90; Sobol S1/ST on NPV"})


def decision_flip(well: str):
    return _wrap("decision_flip", {"well": well}, workflow.decision_flip(_study(well)) | {
        "method": "one-at-a-time quantile scan of each input; smallest move that changes the TOPSIS winner"})


def compare_lifts(well: str, method_a: str, method_b: str, wc: float | None = None, oil_price: float | None = None,
                  pr: float | None = None):
    ov = {k: v for k, v in {"fluid.wc": wc, "econ.oil_price": oil_price, "res.pr": pr}.items() if v is not None}
    st = _study(well, ov)
    out, _, _ = workflow.run_montecarlo(st, n=2000)
    res = {}
    for m in (method_a, method_b):
        res[m] = out["methods"].get(m) or {"excluded": out["excluded"].get(m, ["not evaluated"])}
    return _wrap("compare_lifts", {"well": well, "a": method_a, "b": method_b, **ov},
                 {"overrides": ov, "comparison": res, "ranking_all": out.get("ranking"), "decision": out.get("decision"),
                  "method": "Monte Carlo N=2000 with overrides applied to the base case"})


def what_if_esp(well: str, frequency: float | None = None, stages: int | None = None, wear: float | None = None,
                whp: float | None = None, pr: float | None = None, wc: float | None = None, setting_md: float | None = None):
    """Agent commands like set_frequency(55) / move_pump(-300) map here. Refuses infeasible states."""
    rec = data.well_record(well)
    ov = {k: v for k, v in {"comp.whp": whp, "res.pr": pr, "fluid.wc": wc}.items() if v is not None}
    w = _well(well, ov)
    if rec["lift"] == "esp" and rec.get("design"):
        base = esp.ESPDesign(**rec["design"])
    else:
        d = esp.design(w)
        if not d["design"]:
            return {"error": "no feasible ESP design for this well", "reasons": d["candidates"][:3]}
        base = esp.ESPDesign(**d["design"])
    new = copy.copy(base)
    if frequency is not None:
        new.freq = float(frequency)
    if stages is not None:
        new.stages = int(stages)
    if wear is not None:
        new.wear = float(wear)
    if setting_md is not None:
        new.setting_md = float(setting_md)
    refusals = []
    if not 30 <= new.freq <= 70:
        refusals.append(f"frequency {new.freq} Hz outside VSD range 30-70 Hz")
    if new.setting_md > w.comp.md - 100:
        refusals.append(f"setting depth {new.setting_md:.0f} ft below perforations-100 ft ({w.comp.md - 100:.0f})")
    op0 = esp.operating_point(w, base)
    op1 = esp.operating_point(w, new) if not refusals else None
    if op1 and op1.get("q", 0) > 0:
        if not op1["in_ror"]:
            refusals.append(f"rate {op1['q']} outside ROR {op1['ror_low']}-{op1['ror_high']} bpd")
        if op1["motor_load"] > 1.05:
            refusals.append(f"motor load {op1['motor_load']:.0%} above nameplate")
    nearest = None
    if refusals and frequency is not None:
        for f in sorted(np.arange(35, 70.1, 1.0), key=lambda f: abs(f - frequency)):
            t = copy.copy(new)
            t.freq = float(f)
            o = esp.operating_point(w, t)
            if o.get("q", 0) > 0 and o["in_ror"] and o["motor_load"] <= 1.05:
                nearest = {"frequency": float(f), "operating_point": o}
                break
    delta = None
    if op1 and op1.get("q"):
        dq_oil = (op1["q"] - op0.get("q", 0)) * (1 - w.fluid.wc)
        dkw = (op1["bhp"] - op0.get("bhp", 0)) * 0.7457 / esp.MOTOR_EFF
        delta = {"d_q_liquid": round(op1["q"] - op0.get("q", 0), 1), "d_q_oil": round(dq_oil, 1),
                 "d_power_kw": round(dkw, 1), "d_value_per_day_usd": round(dq_oil * w.econ.oil_price * (1 - w.econ.royalty) - dkw * 24 * w.econ.power_cost, 0)}
    return _wrap("what_if_esp", {"well": well, "frequency": frequency, "stages": stages, "wear": wear, "whp": whp, "pr": pr, "wc": wc,
                                 "setting_md": setting_md},
                 {"base_design": base.to_dict(), "new_design": new.to_dict(), "base": op0, "new": op1, "delta": delta,
                  "accepted": not refusals, "refusals": refusals, "nearest_feasible": nearest,
                  "advisory": "advisory only - a human approves setpoint changes",
                  "method": "pump curve x affinity laws coupled to composite IPR and Beggs-Brill tubing traverse (Brent)"})


def what_if_srp(well: str, spm: float | None = None, stroke_in: float | None = None, plunger_in: float | None = None):
    rec = data.well_record(well)
    if rec["lift"] != "srp":
        return {"error": "well is not on SRP"}
    d = dict(rec["design"])
    w = _well(well)
    d.update({k: v for k, v in {"spm": spm, "stroke_in": stroke_in, "plunger_in": plunger_in}.items() if v is not None})
    pump_tvd = float(w.comp.tvd_at(d["pump_md"]))
    grad = vlp.static_gradient(w)
    t = data.tests()
    fl = t[(t.well == rec["name"]) & t.fluid_level_ft.notna()].fluid_level_ft
    p_int = 50 + grad * max(pump_tvd - (fl.iloc[-1] if len(fl) else pump_tvd - 300), 0)
    p_dis = w.comp.whp + grad * pump_tvd
    cap = 0.1166 * d["stroke_in"] * d["spm"] * d["plunger_in"] ** 2 * 0.85
    inflow = float(ipr.composite_rate(60 + grad * (w.comp.tvd - pump_tvd), w.res.pr, w.res.j, min(w.fluid.bubble_point(), w.res.pr)))
    fill = min(inflow / cap, 1.0)
    sim = srp.simulate_card(d["pump_md"], d["rod_in"], d["plunger_in"], d["stroke_in"], d["spm"], p_int, p_dis, fillage=fill,
                            condition="fluid_pound" if fill < 0.9 else "full_pump", severity=float(np.clip((1 - fill) / 0.5, 0, 1)), n_out=80)
    ar, _ = srp.RODS[d["rod_in"]]
    pprl, mprl = max(sim["surface"]["load_lbf"]), min(sim["surface"]["load_lbf"])
    goodman = (pprl / ar) / (0.9 * (srp.TENSILE_D / 4 + 0.5625 * mprl / ar))
    torque = (pprl - mprl) * d["stroke_in"] / 4 / 1000
    refusals = []
    if goodman > 1:
        refusals.append(f"rod stress {goodman:.0%} of Modified Goodman allowable")
    if torque > d["torque_rating"]:
        refusals.append(f"gearbox torque {torque:.0f} > rating {d['torque_rating']} kin-lb")
    return _wrap("what_if_srp", {"well": well, "spm": spm, "stroke_in": stroke_in, "plunger_in": plunger_in},
                 {"design": d, "pump_capacity_bpd": round(cap, 1), "inflow_capacity_bpd": round(inflow, 1), "expected_fillage": round(fill, 2),
                  "expected_rate_bpd": round(min(cap, inflow), 1), "pprl_lbf": round(pprl), "mprl_lbf": round(mprl),
                  "goodman_ratio": round(goodman, 3), "gearbox_torque_kinlb": round(torque, 1), "accepted": not refusals,
                  "refusals": refusals, "predicted_surface_card": _thin(sim["surface"], 40),
                  "method": "Gibbs wave equation (FD) with pump-chamber model; Modified Goodman; torque ~ (PPRL-MPRL) S/4"})


def gas_lift_allocation(total_gas_mscf: float, wells: list[str] | None = None):
    names = wells or [w["well"] for w in data.list_wells() if w["lift"] == "gas_lift"]
    curves = {}
    for n in names:
        w = _well(n)
        rec = data.well_record(n)
        qi, ql = gaslift.performance_curve(w, rec["design"]["injection_md"], [0, 200, 500, 900, 1400, 2000, 2800])
        curves[n] = (qi, ql * (1 - w.fluid.wc))
    r = gaslift.allocate(curves, total_gas_mscf, oil_price=_well(names[0]).econ.oil_price)
    r["curves"] = {n: {"q_inj": c[0].tolist(), "q_oil": np.round(c[1], 1).tolist()} for n, c in curves.items()}
    return _wrap("gas_lift_allocation", {"total_gas": total_gas_mscf, "wells": names}, r)


# ============================================================== Module 2
def diagnose_well(well: str, hours: int | None = None, end: str | None = None):
    kw = {}
    if hours:
        kw["hours"] = hours
    if end:
        kw["end"] = end
    r = diag.diagnose(well, **kw)
    r.pop("latest_card", None)
    if "card_history" in r:
        r["card_history"] = r["card_history"][-7:]
    return _wrap("diagnose", {"well": well, "hours": hours, "end": end}, r)


def classify_card(well: str, date: str | None = None):
    from .ml import card_models
    rec = data.well_record(well)
    cards = data.cards(well)
    if not cards:
        return {"error": "no dynamometer cards for this well"}
    c = next((c for c in cards if c["date"] == date), cards[-1]) if date else cards[-1]
    d = rec["design"]
    cl, dh = card_models.classify(c["t"], c["position_in"], c["load_lbf"], d["pump_md"], d["rod_in"])
    feat = srp.card_features(dh["position_in"], dh["load_lbf"])
    rules = diag._srp_rules(feat, (1, 0, 1))
    return _wrap("classify_card", {"well": well, "date": c["date"]},
                 {"date": c["date"], "ml": cl, "rule_hits": list(rules), "features": feat,
                  "downhole_card": _thin({"position_in": dh["position_in"], "load_lbf": dh["load_lbf"]}, 40),
                  "surface_card": _thin({"position_in": c["position_in"], "load_lbf": c["load_lbf"]}, 40),
                  "method": dh["method"] + "; gradient boosting on shape + Fourier descriptors; rules on fillage/area/loads"})


def trend_analysis(well: str, tag: str, days: int = 60):
    rec = data.well_record(well)
    hf = data.hf(well)
    if hf is not None and tag in hf.columns:
        df = hf[hf.timestamp > hf.timestamp.max() - pd.Timedelta(days=days)]
        clean, rep = qc.qc_frame(df, [tag] if tag in qc.RANGES else None)
        daily = clean.set_index("timestamp")[tag].resample("1D").median()
        src = "high-frequency (daily medians after QC)"
    else:
        p = data.production()
        p = p[p.well == rec["name"]].set_index("date")
        if tag not in p.columns:
            return {"error": f"unknown tag {tag}", "available_hf": list(hf.columns) if hf is not None else [],
                    "available_daily": [c for c in p.columns if c != "well"]}
        daily = p[tag].tail(days)
        src = "daily allocated production"
    r = trend.trend(daily, np.arange(len(daily), dtype=float))
    r["unit_of_slope"] = f"{tag} per day"
    r["source"] = src
    r["recent_daily"] = [round(float(v), 3) if pd.notna(v) else None for v in daily.tail(14).values]
    return _wrap("trend_analysis", {"well": well, "tag": tag, "days": days}, r)


def decline_forecast(well: str, days: int = 365):
    p = data.production()
    p = p[p.well == data.well_record(well)["name"]]
    q = (p["q_oil"] / p["uptime"].clip(lower=1e-3)).where(p["uptime"] > 0.5)
    r = trend.decline(np.arange(len(p)), q.to_numpy(), forecast_days=days)
    if "forecast" in r:
        r["forecast"] = {k: v[::4] for k, v in r["forecast"].items()}
    return _wrap("decline_forecast", {"well": well, "days": days}, r)


def offset_analysis(well: str, k: int = 4, same_lift: bool = False):
    return _wrap("offset_analysis", {"well": well, "k": k, "same_lift": same_lift}, offset.offset_analysis(well, k, same_lift))


def failure_risk(well: str):
    rec = data.well_record(well)
    from .ml import esp_models
    from .selection.economics import LIFT_COST
    lift = rec["lift"]
    age = (data.production().date.max() - pd.Timestamp(rec.get("install_date", "2025-01-01"))).days
    out = {"well": rec["name"], "lift": lift, "days_since_install": int(age)}
    if lift == "esp":
        d = diag.diagnose(rec["name"])
        out.update({"ml": d["ml"], "top_alert": d["alerts"][0] if d["alerts"] else None})
    elif lift in LIFT_COST:
        p = esp_models.weibull_prior_72h(age, LIFT_COST[lift]["mttf_yr"])
        out.update({"p_fail_72h": round(p, 4), "basis": "Weibull run-life prior only (no ML model for this lift yet)"})
    else:
        out["note"] = "no artificial lift installed"
    out["method"] = "Weibull run-life prior (k=1.5) fused with gradient-boosted 72 h risk in log-odds; MC over sensor uncertainty"
    return _wrap("failure_risk", {"well": well}, out)


def fleet_risk():
    return _wrap("fleet_risk", {}, {"wells": diag.fleet_risk(), "method": "diagnose() per well; ranked by oil at risk = current oil rate x top alert score"})


def get_alerts():
    return _wrap("get_alerts", {}, {"alerts": diag.stored_alerts(), "threshold": diag.ALERT_THRESHOLD})


def get_receipt(receipt_id: str):
    r = receipts.get(receipt_id)
    if not r:
        return {"error": f"receipt {receipt_id} not found"}
    s = json.dumps(r["outputs"])
    if len(s) > 6000:
        r["outputs"] = s[:6000] + "...(truncated)"
    return r


def make_report(well: str, kind: str = "auto"):
    """Write a markdown report (design or failure) under reports/ and return its path."""
    rec = data.well_record(well)
    kind = ("design" if rec["lift"] == "none" else "failure") if kind == "auto" else kind
    lines = [f"# AL-Spine {kind} report - {rec['name']}", ""]
    rids = []
    if kind == "design":
        need = lift_need(well); rids.append(need["receipt"])
        mc = run_montecarlo(well, n=3000); rids.append(mc["receipt"])
        lines += ["## Lift need", f"- Natural flow: {need['natural']} ", f"- Target pwf {need['target_pwf']} psia, target rate {need['target_rate']} bpd",
                  "", "## Ranking (AHP + TOPSIS, Monte Carlo)", f"- Decision: **{mc.get('decision')}**", f"- {mc.get('rank_stability')}", "",
                  "| Method | P50 incr. oil (bopd) | P10/P50/P90 NPV ($) | P(NPV>hurdle) | Rank-1 share |", "|---|---|---|---|---|"]
        for m in mc.get("ranking", []):
            r = mc["methods"][m]
            lines.append(f"| {r['label']} | {r['incremental_oil']['p50']} | {r['npv']['p10']:,.0f} / {r['npv']['p50']:,.0f} / {r['npv']['p90']:,.0f} | {r['p_npv_gt_hurdle']:.0%} | {r['rank1_share']:.0%} |")
        lines += ["", "Excluded: " + "; ".join(f"{k}: {', '.join(v)[:120]}" for k, v in mc.get("excluded", {}).items())]
        if mc.get("ranking"):
            dz = design_lift(well, mc["ranking"][0]); rids.append(dz["receipt"])
            lines += ["", f"## Design: {mc['ranking'][0]}", "```json", json.dumps(dz.get("design"), indent=1), "```"]
    else:
        d = diagnose_well(well); rids.append(d["receipt"])
        lines += ["## Current KPIs", "```json", json.dumps(d["kpis"], indent=1, default=str), "```", "", "## Alerts"]
        for a in d["alerts"]:
            lines.append(f"- **{a['mechanism']}** ({a['level']}, score {a['score']}): {a['action']} Evidence: `{json.dumps(a['evidence'], default=str)}`")
        if not d["alerts"]:
            lines.append("- none above watch level")
        if d.get("ml"):
            lines += ["", f"ML: top fault {d['ml'].get('top_fault', d['ml'].get('class'))}; P(fail 72h) {d['ml'].get('p_fail_72h')}"]
    lines += ["", f"Receipts: {', '.join(rids)}", "", "_Advisory only. Synthetic data unless stated otherwise._"]
    out_dir = ROOT / "reports"
    out_dir.mkdir(exist_ok=True)
    path = out_dir / f"{rec['name']}_{kind}.md"
    path.write_text("\n".join(lines))
    return _wrap("make_report", {"well": well, "kind": kind}, {"path": str(path.relative_to(ROOT)), "receipts_used": rids})
