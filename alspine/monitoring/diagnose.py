"""Module 2: per-lift diagnostics. QC -> physics expected -> residuals -> rules + ML -> fused alerts.

Alert score = severity x confidence x data coverage (IFPR 6.4). Repeated alerts
for the same well/mechanism are de-duplicated in the audit database.
"""
from __future__ import annotations

import sqlite3
import time

import numpy as np
import pandas as pd

from .. import receipts
from ..analysis import data
from ..analysis.qc import qc_frame
from ..analysis.trend import trend
from ..physics import esp, gaslift, lifts, srp
from . import esp_physics

ALERT_THRESHOLD = 0.30

ACTIONS = {
    "pump_wear": "Plan pump replacement; meanwhile raise VSD frequency in small steps if motor load and ROR allow.",
    "gas_lock": "Lower frequency / raise intake pressure (fluid over pump); run VSD gas-lock routine; consider gas separator or handler.",
    "overheating": "Check choke/flowline restriction (WHP rise) and flow past motor; reduce frequency to cut load; verify trip setpoints.",
    "broken_shaft": "Vibration trend indicates bearing/shaft wear: plan pull and inspect before catastrophic failure.",
    "trip": "Pump not running: investigate trip cause (megger insulation, phase balance) before restart.",
    "out_of_ror_low": "Operating left of ROR (downthrust): increase frequency or resize pump.",
    "out_of_ror_high": "Operating right of ROR (upthrust): reduce frequency or resize pump.",
    "underload": "Motor underload: check for gas, pumped-off condition or broken shaft.",
    "fluid_pound": "Reduce SPM or stroke, or enable pump-off control; pump capacity exceeds inflow.",
    "gas_interference": "Improve downhole gas separation (gas anchor, set pump below perforations), vent casing gas.",
    "travelling_valve_leak": "Pump repair: travelling valve/plunger leaking; schedule pump change.",
    "standing_valve_leak": "Pump repair: standing valve leaking; schedule pump change.",
    "gas_lock_srp": "Space pump to minimise dead volume, improve gas separation; consider gas-lock-breaker valve.",
    "rod_part": "Shut in and pull rods: rod string parted (loads near buoyant rod weight).",
    "pump_tagging": "Re-space the pump: plunger tagging the bottom on downstroke.",
    "heading": "Stabilise injection: increase/steady gas supply, fit orifice/smaller port at operating valve, or add surface choke control.",
    "under_injection": "Raise injection toward the economic optimum if compressor capacity allows.",
    "over_injection": "Cut injection toward the economic optimum; reallocate gas to other wells.",
    "elastomer_wear": "Volumetric efficiency falling at constant speed: stator/elastomer wear; plan pump change, avoid speed increase.",
    "over_torque": "Torque near rod limit: reduce speed, check for sand/solids.",
    "dry_running": "Low intake pressure: reduce speed to keep fluid over the pump.",
    "natural_flow_decline": "Natural flow declining toward loss: run Module 1 lift selection now.",
}
COMPONENT = {"pump_wear": "pump", "gas_lock": "intake", "overheating": "motor", "broken_shaft": "pump", "trip": "motor",
             "underload": "motor", "out_of_ror_low": "pump", "out_of_ror_high": "pump", "fluid_pound": "pump",
             "gas_interference": "pump", "travelling_valve_leak": "pump", "standing_valve_leak": "pump",
             "gas_lock_srp": "pump", "rod_part": "rods", "pump_tagging": "pump", "heading": "gas_lift_valve",
             "under_injection": "gas_lift_valve", "over_injection": "gas_lift_valve", "elastomer_wear": "pump",
             "over_torque": "rods", "dry_running": "pump", "natural_flow_decline": "tubing"}


def _alert(well, mech, severity, confidence, coverage, evidence, source):
    score = round(float(severity * confidence * coverage), 3)
    return {"well": well, "mechanism": mech, "severity": round(float(severity), 3), "confidence": round(float(confidence), 3),
            "coverage": round(float(coverage), 3), "score": score, "evidence": evidence, "action": ACTIONS.get(mech, ""),
            "component": COMPONENT.get(mech, "well"), "source": source,
            "level": "high" if score >= 0.6 else "medium" if score >= ALERT_THRESHOLD else "watch"}


def _store_alerts(alerts):
    with receipts._conn() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS alerts (well TEXT, mechanism TEXT, first_seen REAL, last_seen REAL,
                     count INTEGER, score REAL, receipt TEXT, PRIMARY KEY (well, mechanism))""")
        for a in alerts:
            if a["score"] < ALERT_THRESHOLD:
                continue
            r = c.execute("SELECT count FROM alerts WHERE well=? AND mechanism=?", (a["well"], a["mechanism"])).fetchone()
            now = time.time()
            if r:
                c.execute("UPDATE alerts SET last_seen=?, count=count+1, score=?, receipt=? WHERE well=? AND mechanism=?",
                          (now, a["score"], a.get("receipt"), a["well"], a["mechanism"]))
                a["repeat_count"] = r[0] + 1
            else:
                c.execute("INSERT INTO alerts VALUES (?,?,?,?,?,?,?)", (a["well"], a["mechanism"], now, now, 1, a["score"], a.get("receipt")))
                a["repeat_count"] = 1


def stored_alerts():
    try:
        with receipts._conn() as c:
            rows = c.execute("SELECT well, mechanism, first_seen, last_seen, count, score, receipt FROM alerts ORDER BY score DESC").fetchall()
    except sqlite3.OperationalError:
        return []
    return [{"well": r[0], "mechanism": r[1], "first_seen": time.strftime("%Y-%m-%d %H:%M", time.localtime(r[2])),
             "last_seen": time.strftime("%Y-%m-%d %H:%M", time.localtime(r[3])), "count": r[4], "score": r[5], "receipt": r[6]}
            for r in rows]


def _window(df, hours, end=None):
    if end is not None:
        df = df[df.timestamp <= pd.Timestamp(end)]
    if hours:
        df = df[df.timestamp > df.timestamp.max() - pd.Timedelta(hours=hours)]
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- ESP

def diagnose_esp(name, hours=24 * 7, end=None):
    rec = data.well_record(name)
    w = data.get_well(name)
    raw = data.hf(name)
    df = _window(raw, hours, end)
    clean, qrep = qc_frame(df)
    exp = esp_physics.expected(clean, w, rec["design"])
    cov = qrep["data_quality_score"]
    last24 = clean.timestamp > clean.timestamp.max() - pd.Timedelta(hours=24)
    e24, d24 = exp[last24], clean[last24]
    alerts = []
    running_frac = float(e24["running"].mean())
    from ..ml import esp_models
    F = esp_models.window_features(clean, exp, win=12, step=3)
    age = (clean.timestamp.max() - pd.Timestamp(rec["install_date"])).days
    ml = esp_models.predict(F, age) if len(F) else None
    p = (ml or {}).get("fault_proba", {})
    if running_frac < 0.5:
        alerts.append(_alert(name, "trip", 1.0, 0.99, 1.0, {"running_fraction_24h": round(running_frac, 2),
                             "amps_last": round(float(d24["amps"].iloc[-1]), 1)}, "rules"))
    else:
        run = e24[e24["running"]]
        q_res = float(run["q_resid"].median())
        daily = exp[exp["running"]].set_index(clean.timestamp[exp["running"]])["q_resid"].resample("1D").median()
        tr = trend(daily, np.arange(len(daily), dtype=float)) if len(daily) >= 8 else {}
        sev = np.clip((-q_res - 0.04) / 0.15, 0, 1)
        if sev > 0 or p.get("pump_wear", 0) > 0.5:
            conf = 1 - (1 - (0.7 if tr.get("trend") == "decreasing" else 0.4)) * (1 - p.get("pump_wear", 0))
            alerts.append(_alert(name, "pump_wear", max(sev, 0.3 * p.get("pump_wear", 0)), conf, cov,
                                 {"q_resid_median_24h": round(q_res, 3), "q_resid_trend": tr.get("trend"),
                                  "q_measured": round(float(run["q_curve"].median() * (1 + q_res)), 1),
                                  "q_expected_from_curve": round(float(run["q_curve"].median()), 1),
                                  "ml_p_pump_wear": p.get("pump_wear")}, "rules+ml"))
        cv = float(e24["amps_cv"].max())
        pin_pb = float(e24["pin_over_pb"].min())
        sev = np.clip((cv - 0.05) / 0.15, 0, 1) * (1.0 if pin_pb < 1.0 else 0.6)
        if sev > 0 or p.get("gas_lock", 0) > 0.5:
            alerts.append(_alert(name, "gas_lock", max(sev, 0.4 * p.get("gas_lock", 0)), 1 - (1 - 0.6) * (1 - p.get("gas_lock", 0)), cov,
                                 {"amps_cv_max_24h": round(cv, 3), "intake_over_pb_min": round(pin_pb, 3),
                                  "q_cv_max_24h": round(float(e24["q_cv"].max()), 3), "ml_p_gas_lock": p.get("gas_lock")}, "rules+ml"))
        dt = float(run["t_motor_resid"].median())
        tm = float(run["t_motor"].median()) if "t_motor" in run else float(d24["t_motor"].median())
        sev = np.clip((dt - 8) / 25, 0, 1)
        if sev > 0 or p.get("overheating", 0) > 0.5:
            alerts.append(_alert(name, "overheating", max(sev, 0.4 * p.get("overheating", 0)), 1 - (1 - 0.6) * (1 - p.get("overheating", 0)), cov,
                                 {"t_motor_minus_expected_F": round(dt, 1), "t_motor_F": round(float(d24["t_motor"].median()), 1),
                                  "whp_change_7d": round(float(clean["whp"].iloc[-24:].median() - clean["whp"].iloc[:24].median()), 1),
                                  "ml_p_overheating": p.get("overheating")}, "rules+ml"))
        vr = float(run["vib_resid"].median())
        vt = trend(clean["vibration"], np.arange(len(clean)) / 24)
        sev = np.clip((vr - 0.08) / 0.3, 0, 1)
        if sev > 0 or p.get("broken_shaft", 0) > 0.5:
            alerts.append(_alert(name, "broken_shaft", max(sev, 0.4 * p.get("broken_shaft", 0)), 1 - (1 - 0.5) * (1 - p.get("broken_shaft", 0)), cov,
                                 {"vibration_minus_expected": round(vr, 3), "vibration_trend": vt.get("trend"),
                                  "ml_p_broken_shaft": p.get("broken_shaft")}, "rules+ml"))
        fb = float(run["frac_bep"].median())
        if fb < esp.ROR[0]:
            alerts.append(_alert(name, "out_of_ror_low", np.clip((esp.ROR[0] - fb) / 0.3, 0.2, 1), 0.9, cov, {"q_over_bep": round(fb, 2)}, "rules"))
        if fb > esp.ROR[1]:
            alerts.append(_alert(name, "out_of_ror_high", np.clip((fb - esp.ROR[1]) / 0.3, 0.2, 1), 0.9, cov, {"q_over_bep": round(fb, 2)}, "rules"))
        ml_load = float(run["motor_load"].median())
        if ml_load < 0.35:
            alerts.append(_alert(name, "underload", np.clip((0.35 - ml_load) / 0.2, 0.2, 1), 0.7, cov, {"motor_current_over_nameplate": round(ml_load, 2)}, "rules"))
    last = d24.iloc[-1]
    kpis = {"q_liquid": round(float(d24["q_liquid"].median()), 1), "p_intake": round(float(d24["p_intake"].median()), 1),
            "p_discharge": round(float(d24["p_discharge"].median()), 1), "t_motor": round(float(d24["t_motor"].median()), 1),
            "amps": round(float(d24["amps"].median()), 1), "freq": float(last["freq"]), "vibration": round(float(d24["vibration"].median()), 3),
            "q_over_bep": round(float(e24["frac_bep"].median()), 2), "ror_bpd": [round(float(e24["ror_low"].median())), round(float(e24["ror_high"].median()))],
            "virtual_flow_from_curve": round(float(e24["q_curve"].median()), 1), "days_since_install": int(age)}
    return _finish(name, "esp", alerts, kpis, qrep, ml, clean.timestamp.max())


# --------------------------------------------------------------------------- SRP

def _srp_rules(feat, extra):
    f, (lmax, lmin, lrng) = feat, extra
    out = {}
    if lmax < 0.15:
        out["rod_part"] = 0.9
    if f["area_ratio"] < 0.25 and lrng > 0.2:
        out["gas_lock_srp"] = 0.7
    if f["fillage_est"] < 0.85 and f["area_ratio"] >= 0.25:
        out["fluid_pound" if f["downstroke_mean"] > 0.3 else "gas_interference"] = 0.5
    if f["upstroke_mean"] < 0.82 and f["fillage_est"] > 0.85:
        out["travelling_valve_leak"] = 0.6
    if f["downstroke_mean"] > 0.28 and f["fillage_est"] > 0.8:
        out["standing_valve_leak"] = 0.5
    if lmin < -0.12:
        out["pump_tagging"] = 0.6
    return out


def diagnose_srp(name, n_cards=14, end=None):
    from ..ml import card_models
    rec = data.well_record(name)
    d = rec["design"]
    cards = data.cards(name)
    if end:
        cards = [c for c in cards if c["date"] <= str(end)[:10]]
    cards = cards[-n_cards:]
    hist = []
    for c in cards:
        cl, dh = card_models.classify(c["t"], c["position_in"], c["load_lbf"], d["pump_md"], d["rod_in"])
        feat = srp.card_features(dh["position_in"], dh["load_lbf"])
        hist.append({"date": c["date"], "class": cl["class"], "confidence": cl["confidence"], "fillage": feat["fillage_est"],
                     "pprl": max(c["load_lbf"]), "mprl": min(c["load_lbf"]), "spm": c["spm"], "fluid_level_ft": c["fluid_level_ft"]})
    c = cards[-1]
    cl, dh = card_models.classify(c["t"], c["position_in"], c["load_lbf"], d["pump_md"], d["rod_in"])
    feat = srp.card_features(dh["position_in"], dh["load_lbf"])
    ar, wr = srp.RODS[d["rod_in"]]
    w_rf = wr * d["pump_md"] * (1 - 0.128)
    fo_ref = np.percentile([h["pprl"] - h["mprl"] for h in hist], 90)
    l = np.asarray(dh["load_lbf"])
    rules = _srp_rules(feat, (l.max() / max(fo_ref, 1), l.min() / max(fo_ref, 1), np.ptp(l) / max(fo_ref, 1)))
    alerts = []
    mech_ml = {"fluid_pound": "fluid_pound", "gas_interference": "gas_interference", "travelling_valve_leak": "travelling_valve_leak",
               "standing_valve_leak": "standing_valve_leak", "gas_lock": "gas_lock_srp", "rod_part": "rod_part", "pump_tagging": "pump_tagging"}
    ml_mech = mech_ml.get(cl["class"])
    # Fluid level disambiguates incomplete fillage: liquid well above the pump means gas, not pump-off
    w = data.get_well(name)
    pump_tvd = float(w.comp.tvd_at(d["pump_md"]))
    submergence = pump_tvd - c["fluid_level_ft"] if c.get("fluid_level_ft") is not None else None
    note = None
    if submergence is not None:
        if ml_mech == "fluid_pound" and submergence > 300:
            ml_mech, note = "gas_interference", f"ML shape says fluid pound, but fluid level is {submergence:.0f} ft above pump -> gas interference"
            rules.pop("fluid_pound", None)
        elif ml_mech == "gas_interference" and submergence < 100:
            ml_mech, note = "fluid_pound", f"fluid level only {submergence:.0f} ft above pump -> pumped off (fluid pound)"
            rules.pop("gas_interference", None)
        if "fluid_pound" in rules and submergence > 300:
            rules["gas_interference"] = rules.pop("fluid_pound")
    mechs = set(rules) | ({ml_mech} if ml_mech else set())
    persistence = np.mean([h["class"] == cl["class"] for h in hist[-5:]])
    for m in mechs:
        p_ml = cl["confidence"] if m == ml_mech else 0.0
        conf = 1 - (1 - rules.get(m, 0.0)) * (1 - p_ml)
        sev = {"rod_part": 1.0, "travelling_valve_leak": 0.7, "standing_valve_leak": 0.7, "gas_lock_srp": 0.8,
               "pump_tagging": 0.6}.get(m, float(np.clip((1 - feat["fillage_est"]) / 0.4, 0.2, 1)))
        sev *= 0.6 + 0.4 * persistence
        alerts.append(_alert(name, m, sev, conf, 1.0, {"card_class_ml": cl["class"], "ml_confidence": cl["confidence"],
                             "rule_hit": m in rules, "fillage": feat["fillage_est"], "card_area_ratio": feat["area_ratio"],
                             "same_class_last5_cards": round(float(persistence), 2),
                             "pump_submergence_ft": None if submergence is None else round(submergence),
                             "fusion_note": note}, "rules+ml+fluid level"))
    torque = (max(c["load_lbf"]) - min(c["load_lbf"])) * d["stroke_in"] / 4 / 1000
    kpis = {"card_date": c["date"], "card_class": cl["class"], "class_confidence": cl["confidence"], "fillage": feat["fillage_est"],
            "pprl_lbf": round(max(c["load_lbf"])), "mprl_lbf": round(min(c["load_lbf"])), "spm": c["spm"],
            "gearbox_torque_kinlb_est": round(torque, 1), "torque_rating": d["torque_rating"],
            "torque_utilisation": round(torque / d["torque_rating"], 2),
            "pump_displacement_bpd": round(0.1166 * d["stroke_in"] * c["spm"] * d["plunger_in"] ** 2, 1),
            "est_rate_bpd": round(0.1166 * d["stroke_in"] * c["spm"] * d["plunger_in"] ** 2 * feat["fillage_est"] * 0.9, 1),
            "fluid_level_ft": c["fluid_level_ft"], "pump_submergence_ft": None if submergence is None else round(submergence),
            "buoyant_rod_weight_lbf": round(w_rf)}
    out = _finish(name, "srp", alerts, kpis, {"data_quality_score": 1.0}, cl, c["date"])
    out["card_history"] = hist
    out["latest_card"] = {"surface": {"position_in": c["position_in"], "load_lbf": c["load_lbf"]},
                          "downhole": {"position_in": dh["position_in"], "load_lbf": dh["load_lbf"]}, "method": dh["method"]}
    return out


# --------------------------------------------------------------------------- Gas lift

def diagnose_gaslift(name, hours=72, end=None):
    rec = data.well_record(name)
    w = data.get_well(name)
    df = _window(data.hf(name), hours, end)
    clean, qrep = qc_frame(df)
    pc = clean["p_casing"].interpolate().bfill()
    x = (pc - pc.rolling(24, min_periods=4, center=True).mean()).fillna(0).to_numpy()
    dt_h = (clean.timestamp.diff().dt.total_seconds().median()) / 3600
    spec = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(len(x), d=dt_h)
    k = int(np.argmax(spec[1:]) + 1)
    period_h = 1 / freqs[k] if freqs[k] > 0 else None
    power_frac = float(spec[k] / spec[1:].sum())
    amp = float(np.std(pc) / pc.mean())
    alerts = []
    sev = np.clip((amp - 0.02) / 0.08, 0, 1)
    if sev > 0:
        alerts.append(_alert(name, "heading", sev, float(np.clip(0.4 + power_frac * 3, 0, 0.97)), qrep["data_quality_score"],
                             {"casing_pressure_cv": round(amp, 4), "dominant_period_h": round(period_h, 2) if period_h else None,
                              "spectral_peak_fraction": round(power_frac, 3), "q_liquid_cv": round(float(clean["q_liquid"].std() / clean["q_liquid"].mean()), 3)},
                             "rules (spectral)"))
    qi = float(clean["q_inj_mscf"].median())
    q_opt = rec["design"]["q_inj_mscf"]
    ratio = qi / max(q_opt, 1)
    if ratio < 0.8:
        alerts.append(_alert(name, "under_injection", np.clip((0.8 - ratio) / 0.4, 0.2, 1), 0.85, qrep["data_quality_score"],
                             {"q_inj_mscf": round(qi), "optimum_mscf": q_opt}, "rules"))
    if ratio > 1.3:
        alerts.append(_alert(name, "over_injection", np.clip((ratio - 1.3) / 0.5, 0.2, 1), 0.85, qrep["data_quality_score"],
                             {"q_inj_mscf": round(qi), "optimum_mscf": q_opt}, "rules"))
    p_c_depth = gaslift.casing_pressure(w, float(pc.median()), rec["design"]["injection_md"])
    kpis = {"q_inj_mscf": round(qi), "q_liquid": round(float(clean["q_liquid"].median()), 1), "p_casing": round(float(pc.median()), 1),
            "p_tubing_head": round(float(clean["p_tubing_head"].median()), 1), "casing_pressure_at_valve": round(p_c_depth, 1),
            "injection_md": rec["design"]["injection_md"], "optimum_q_inj": q_opt,
            "lift_gas_efficiency_bbl_per_mscf": round(float(clean["q_liquid"].median()) * (1 - w.fluid.wc) / max(qi, 1), 3)}
    return _finish(name, "gas_lift", alerts, kpis, qrep, None, clean.timestamp.max())


# --------------------------------------------------------------------------- PCP

def diagnose_pcp(name, hours=24 * 14, end=None):
    rec = data.well_record(name)
    d = rec["design"]
    raw = data.hf(name)
    full, _ = qc_frame(raw)
    df = _window(full, hours, end)
    disp, rating = lifts.PCP_MODELS[d["model"]]
    eta = df["q_liquid"] / (disp * df["rpm"])
    eta_daily = eta.groupby(df.timestamp.dt.date).median()
    tr = trend(pd.Series(eta_daily.values), np.arange(len(eta_daily), dtype=float))
    eta_now = float(eta.tail(24).median())
    eta_design = d["vol_eff"]
    drop = (eta_design - eta_now) / eta_design
    alerts = []
    if drop > 0.06:
        alerts.append(_alert(name, "elastomer_wear", np.clip(drop / 0.3, 0.2, 1), 0.85 if tr.get("trend") == "decreasing" else 0.5, 1.0,
                             {"vol_eff_now": round(eta_now, 3), "vol_eff_design": eta_design, "vol_eff_trend": tr.get("trend"),
                              "slope_per_day": tr.get("theil_sen_slope_per_unit")}, "rules (physics residual)"))
    tq = float(df["torque_ftlb"].tail(24).median())
    lim = lifts.ROD_TORQUE.get(d["rod_in"], 1600)
    if tq > 0.85 * lim:
        alerts.append(_alert(name, "over_torque", np.clip((tq / lim - 0.85) / 0.15, 0.2, 1), 0.9, 1.0, {"torque": tq, "limit": lim}, "rules"))
    pin = float(df["p_intake"].tail(24).median())
    if pin < 100:
        alerts.append(_alert(name, "dry_running", np.clip((100 - pin) / 80, 0.2, 1), 0.8, 1.0, {"p_intake": pin}, "rules"))
    kpis = {"rpm": float(df["rpm"].iloc[-1]), "q_liquid": round(float(df["q_liquid"].tail(24).median()), 1), "vol_eff": round(eta_now, 3),
            "torque_ftlb": round(tq), "rod_torque_limit": lim, "p_intake": round(pin, 1), "elastomer": d["elastomer"]}
    return _finish(name, "pcp", alerts, kpis, {"data_quality_score": 1.0}, None, df.timestamp.max())


# --------------------------------------------------------------------------- natural flow

def diagnose_natural(name, **_):
    from ..analysis.trend import decline
    p = data.production()
    p = p[p.well == data.well_record(name)["name"]]
    q = (p["q_oil"] / p["uptime"].clip(lower=1e-3)).where(p["uptime"] > 0.5)
    dec = decline(np.arange(len(p)), q.to_numpy(), forecast_days=365, n_boot=100)
    tr = trend(q.tail(120), np.arange(120, dtype=float))
    alerts = []
    cur = float(q.tail(30).median())
    if dec.get("di_per_year", 0) > 0.3 or cur < 150:
        alerts.append(_alert(name, "natural_flow_decline", float(np.clip(dec.get("di_per_year", 0) / 1.0 + (150 - cur) / 300, 0.2, 1)), 0.8, 1.0,
                             {"oil_rate_30d": round(cur, 1), "arps_di_per_year": dec.get("di_per_year"), "trend": tr.get("trend")}, "trend"))
    kpis = {"q_oil_30d": round(cur, 1), "wc": round(float(p["wc"].iloc[-1]), 3), "decline": {k: dec.get(k) for k in ("qi", "di_per_year", "b", "r2")}}
    return _finish(name, "none", alerts, kpis, {"data_quality_score": 1.0}, None, p.date.max())


def _finish(name, lift, alerts, kpis, qrep, ml, asof):
    alerts.sort(key=lambda a: -a["score"])
    out = {"well": name, "lift": lift, "as_of": str(asof), "kpis": kpis, "alerts": alerts,
           "active_alerts": [a for a in alerts if a["score"] >= ALERT_THRESHOLD],
           "data_quality": qrep.get("data_quality_score"), "ml": ml,
           "hazards": hazard_watch(name),
           "method": "QC -> physics expected -> residuals -> rules + ML -> score = severity x confidence x coverage"}
    rid = receipts.issue("diagnose", {"well": name, "lift": lift}, {"kpis": kpis, "alerts": alerts, "ml": ml}, out["method"])
    for a in alerts:
        a["receipt"] = rid
    out["receipt"] = rid
    _store_alerts(alerts)
    return out


def hazard_watch(name):
    rec = data.well_record(name)
    h = []
    if rec["res"].get("h2s_pct", 0) > 0:
        h.append({"hazard": "H2S", "status": "present", "value_pct": rec["res"]["h2s_pct"]})
    else:
        h.append({"hazard": "H2S", "status": "none recorded"})
    if rec["lift"] == "srp":
        h.append({"hazard": "rod part", "status": "monitored via card loads"})
    if rec["lift"] == "pcp":
        h.append({"hazard": "PCP rod backspin on shutdown", "status": "ensure backspin brake before intervention"})
    if rec["lift"] == "esp":
        h.append({"hazard": "overpressure (closed valve against ESP)", "status": "monitor discharge vs tubing rating"})
    return h


def diagnose(name, **kw):
    lift = data.well_record(name)["lift"]
    fn = {"esp": diagnose_esp, "srp": diagnose_srp, "gas_lift": diagnose_gaslift, "pcp": diagnose_pcp}.get(lift, diagnose_natural)
    return fn(data.well_record(name)["name"], **kw)


def fleet_risk():
    rows = []
    for w in data.list_wells():
        try:
            d = diagnose(w["well"])
        except Exception as e:  # keep the fleet view alive if one well's data is bad
            rows.append({"well": w["well"], "lift": w["lift"], "error": str(e)[:200]})
            continue
        top = d["alerts"][0] if d["alerts"] else None
        k = d["kpis"]
        q = k.get("q_liquid") or k.get("est_rate_bpd") or k.get("q_oil_30d") or 0.0
        wc = data.get_well(w["well"]).fluid.wc
        q_oil = q if "q_oil_30d" in k else q * (1 - wc)
        p_fail = (d.get("ml") or {}).get("p_fail_72h")
        basis = "ML + Weibull" if p_fail is not None else None
        if top and top["mechanism"] == "trip":
            q_oil = float(data.production().query("well == @w['well']").tail(30)["q_oil"].max())
            p_fail, basis = None, "not running (tripped/failed): deferred production"
        if p_fail is None and w["lift"] in ("srp", "pcp", "gas_lift"):
            from ..ml.esp_models import weibull_prior_72h
            from ..selection.economics import LIFT_COST
            age = (data.production().date.max() - pd.Timestamp(data.well_record(w["well"]).get("install_date", "2025-01-01"))).days
            p_fail, basis = round(weibull_prior_72h(age, LIFT_COST[w["lift"]]["mttf_yr"]), 4), "Weibull prior only"
        score = top["score"] if top else 0.0
        rows.append({"well": w["well"], "lift": w["lift"], "top_mechanism": top["mechanism"] if top else None,
                     "top_score": score, "level": top["level"] if top else "ok", "q_oil_bpd": round(q_oil, 1),
                     "oil_at_risk_bpd": round(q_oil * score, 1), "p_fail_72h": p_fail, "p_fail_basis": basis,
                     "n_active_alerts": len(d["active_alerts"]), "receipt": d["receipt"]})
    rows.sort(key=lambda r: -(r.get("oil_at_risk_bpd") or 0))
    return rows
