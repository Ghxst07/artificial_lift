"""High-frequency sensor streams per lift with physically injected, labelled faults.

ESP: hourly operating point re-solved every step (pump curve x IPR x tubing VLP);
faults change the physics (head wear, free gas, choke/whp), sensors derive from it.
SRP: one surface dynamometer card per day from the Gibbs wave-equation model.
Gas lift: casing/tubing pressure from an annulus mass-balance ODE with an
injection-pressure-operated valve (hysteresis) -> casing heading when supply is short.
PCP: displacement/slip/torque model with elastomer wear.
"""
from __future__ import annotations

import copy
import math

import numpy as np
import pandas as pd

from ..physics import esp, gaslift, ipr, lifts, pvt, srp, vlp
from ..physics.well import Well

HF_DAYS = 90


def _interp_daily(daily: pd.DataFrame, t_days, col):
    d = np.arange(len(daily))
    return np.interp(t_days, d, daily[col].to_numpy())


def _sensor_noise(df, cols, rng, rel=0.005, spike_p=0.001, gap_p=0.002, freeze_p=0.001):
    """Gauge noise, spikes, gaps and frozen segments (for QC to find)."""
    n = len(df)
    for c in cols:
        x = df[c].to_numpy(dtype=float).copy()
        x += rng.normal(0, rel, n) * np.maximum(np.abs(np.nanmedian(x)), 1.0)
        sp = rng.random(n) < spike_p
        x[sp] *= rng.choice([0.5, 1.6, 2.5], sp.sum())
        for start in np.where(rng.random(n) < gap_p)[0]:
            x[start:start + rng.integers(2, 8)] = np.nan
        for start in np.where(rng.random(n) < freeze_p)[0]:
            x[start:start + rng.integers(6, 18)] = x[start]
        df[c] = x
    return df


# --------------------------------------------------------------------------- ESP

def esp_stream(well: Well, design: dict, daily: pd.DataFrame, scenario: str, rng, days=HF_DAYS, step_h=1.0,
               onset_frac=None, start_day=None):
    d0 = esp.ESPDesign(**design)
    cache = vlp.VLPCache(well, md_bot=d0.setting_md, q_max=esp.PUMPS[d0.model]["q_max"] * 1.3,
                         wc_grid=[0.0, 0.3, 0.6, 0.85, 0.98])
    n = int(days * 24 / step_h)
    start_day = len(daily) - days if start_day is None else start_day
    t_days = start_day + np.arange(n) * step_h / 24
    pr = _interp_daily(daily, t_days, "pr_true")
    wc = _interp_daily(daily, t_days, "wc")
    gor = _interp_daily(daily, t_days, "gor")
    onset = (onset_frac if onset_frac is not None else {"normal": 2.0, "pump_wear": 0.45, "gas_lock": 0.60,
                                                         "overheating": 0.70, "broken_shaft": 0.85}.get(scenario, 2.0))
    i_on = int(onset * n)
    i_np = d0.motor_hp * 746 / (math.sqrt(3) * d0.motor_volts * esp.PF * esp.MOTOR_EFF)
    rows = []
    lock_state, lock_timer = False, 0
    w = copy.deepcopy(well)
    trip_at = int(0.975 * n) if scenario in ("overheating", "broken_shaft") else None
    for i in range(n):
        ramp = max(0.0, (i - i_on) / max(n - i_on, 1)) if i >= i_on else 0.0
        d = copy.copy(d0)
        foul = 1.0
        whp = well.comp.whp
        gor_eff = gor[i]
        vib_extra = 0.0
        label = "normal"
        if scenario == "pump_wear" and ramp > 0:
            d.wear = 1.0 - 0.28 * ramp ** 1.3
            vib_extra = 0.35 * ramp
            label = "pump_wear" if d.wear < 0.97 else "normal"      # label once physically detectable
        if scenario == "gas_lock" and ramp > 0:
            gor_eff = gor[i] * (1 + 2.2 * ramp)
            label = "gas_lock" if ramp > 0.15 else "normal"
        if scenario == "overheating" and ramp > 0:
            whp = well.comp.whp + 600 * ramp ** 1.2     # restricted flowline / choke -> less coolant flow
            foul = 1 + 2.8 * ramp ** 1.5                  # scale on motor housing -> poorer heat transfer
            label = "overheating" if ramp > 0.25 else "normal"
        if scenario == "broken_shaft" and ramp > 0:
            vib_extra = 0.6 * ramp ** 2
            label = "broken_shaft" if ramp > 0.3 else "normal"
        w.fluid.gor = gor_eff
        if trip_at is not None and i >= trip_at:
            # tripped / failed: no rotation, column settles toward static
            pin = pr[i] - vlp.static_gradient(well, wc[i]) * (well.comp.tvd - float(well.comp.tvd_at(d.setting_md))) - 400 * math.exp(-(i - trip_at) / 6)
            rows.append(dict(p_intake=pin, p_discharge=whp + vlp.static_gradient(well, wc[i]) * float(well.comp.tvd_at(d.setting_md)),
                             t_motor=float(well.temperature(d.setting_md)) + 60 * math.exp(-(i - trip_at) / 4),
                             t_intake=float(well.temperature(d.setting_md)), amps=0.0, volts=0.0, freq=0.0, vibration=0.02,
                             q_liquid=0.0, whp=well.comp.whp * 0.6, run_status=0, label="failed"))
            continue
        op = esp.operating_point(w, d, pr=pr[i], wc=wc[i], whp=whp, cache=cache)
        q = op.get("q", 0.0)
        gvf = op.get("gvf_intake", 0.0)
        amps_scale = 1.0
        if scenario == "gas_lock" and ramp > 0:
            # head degradation from free gas; intermittent locking when gvf passes ~ 0.3
            p_lock = max(gvf - 0.25, 0) * 0.6
            if not lock_state and rng.random() < p_lock:
                lock_state, lock_timer = True, int(rng.integers(2, 6))
            if lock_state:
                q *= 0.08
                amps_scale = 0.55 + 0.1 * rng.random()
                lock_timer -= 1
                if lock_timer <= 0:
                    lock_state = False
            else:
                amps_scale = 1.0 + 0.12 * math.sin(i * 1.7) * min(gvf * 2, 1)
        load = op.get("motor_load", 0.3)
        amps = (0.30 * i_np + 0.70 * i_np * load) * amps_scale
        ann = math.pi / 4 * ((well.comp.casing_id / 12) ** 2 - (esp.PUMPS[d.model]["od"] / 12) ** 2)
        v_cool = max(q, 1) * 5.615 / 86400 / ann
        t_int = op.get("t_intake", float(well.temperature(d.setting_md)))
        t_motor = t_int + foul * 0.9 * op.get("bhp", 10) * (1 - esp.MOTOR_EFF) / (0.05 + v_cool) ** 0.6
        bep = op.get("q_bep", 1)
        vib = 0.12 + 0.25 * abs(q / max(bep, 1) - 1) + vib_extra + (0.25 * gvf if scenario == "gas_lock" else 0)
        rows.append(dict(p_intake=op.get("p_intake", np.nan), p_discharge=op.get("p_discharge", np.nan), t_motor=t_motor,
                         t_intake=t_int, amps=amps, volts=d.motor_volts, freq=d.freq, vibration=vib, q_liquid=q,
                         whp=whp, run_status=1, label=label))
    df = pd.DataFrame(rows)
    df.insert(0, "timestamp", (pd.Timestamp("2025-01-01") + pd.to_timedelta(t_days, "D")).round("min"))
    df.insert(1, "well", well.name)
    lab = df.pop("label")
    df = _sensor_noise(df, ["p_intake", "p_discharge", "t_motor", "amps", "vibration", "q_liquid", "whp"], rng)
    df["vibration"] = df["vibration"].abs()
    for c in ["p_intake", "p_discharge", "t_motor", "t_intake", "amps", "volts", "vibration", "q_liquid", "whp"]:
        df[c] = df[c].round(3 if c == "vibration" else 1)
    return df, lab


# --------------------------------------------------------------------------- SRP

def srp_cards(well: Well, design: dict, daily: pd.DataFrame, scenario: str, rng, days=60):
    """One surface card per day; condition severity evolves physically over the window."""
    out = []
    start = len(daily) - days
    pump_tvd = float(well.comp.tvd_at(design["pump_md"]))
    for k in range(days):
        r = daily.iloc[start + k]
        frac = k / days
        grad = vlp.static_gradient(well, r["wc"])
        pb = well.fluid.bubble_point()
        cap = 0.1166 * design["stroke_in"] * design["spm"] * design["plunger_in"] ** 2 * 0.85
        inflow_max = float(ipr.composite_rate(60 + grad * (well.comp.tvd - pump_tvd), r["pr_true"], well.res.j, min(pb, r["pr_true"])))
        fill_phys = min(inflow_max / cap, 1.0)
        cond, sev, fill, gvf = "full_pump", 0.0, 1.0, 0.03
        if scenario == "fluid_pound":
            fill = min(fill_phys, 1.0 - 0.55 * max(frac - 0.2, 0) / 0.8)
            cond, sev = ("fluid_pound", (1 - fill) / 0.5) if fill < 0.92 else ("full_pump", 0.0)
        elif scenario == "travelling_valve_leak" and frac > 0.4:
            cond, sev = "travelling_valve_leak", min((frac - 0.4) / 0.6 * 1.2, 1.0)
        elif scenario == "gas_interference":
            cond, sev = "gas_interference", 0.3 + 0.4 * frac + rng.normal(0, 0.05)
        pwf = float(ipr.composite_pwf(min(cap * fill, inflow_max), r["pr_true"], well.res.j, min(pb, r["pr_true"])))
        p_int = max(pwf - grad * (well.comp.tvd - pump_tvd), 40.0)
        if scenario == "gas_interference":
            p_int = max(p_int, 280.0 + 60 * math.sin(k / 5))   # liquid above pump; gas anchor inefficient
        if cond == "fluid_pound":
            p_int = min(p_int, 60.0)                            # pumped off: fluid level at the pump
        p_dis = well.comp.whp + grad * pump_tvd
        sim = srp.simulate_card(design["pump_md"], design["rod_in"], design["plunger_in"], design["stroke_in"],
                                design["spm"] * (1 + rng.normal(0, 0.01)), p_int, p_dis, fillage=fill, gvf=gvf,
                                condition=cond, severity=float(np.clip(sev, 0, 1)), n_out=100,
                                seed=int(rng.integers(1e9)))
        fl = pump_tvd - (p_int - 15) / grad
        out.append({"date": str(r["date"].date()), "well": well.name, "spm": round(sim["meta"]["spm"], 2),
                    "stroke_in": design["stroke_in"], "t": sim["t"], "position_in": sim["surface"]["position_in"],
                    "load_lbf": sim["surface"]["load_lbf"], "fluid_level_ft": round(fl + rng.normal(0, 50)),
                    "motor_kw": round(abs(np.trapezoid(sim["surface"]["load_lbf"], sim["surface"]["position_in"])) / 12 * design["spm"] / 44254 * 1.3, 2),
                    "label": cond})
    return out


# --------------------------------------------------------------------------- Gas lift

def gaslift_stream(well: Well, design: dict, daily: pd.DataFrame, scenario: str, rng, days=HF_DAYS, dt_min=1.0,
                   out_every_min=15):
    inj_md = design["injection_md"]
    port = design["port_in"]
    qi_design = design["q_inj_mscf"]
    tvd_inj = float(well.comp.tvd_at(inj_md))
    t_avg = (well.fluid.t_surf + float(well.temperature(inj_md))) / 2 + 459.67
    ann_ft3 = math.pi / 4 * ((well.comp.casing_id / 12) ** 2 - (3.5 / 12) ** 2) * inj_md
    cap = ann_ft3 * 520 / (14.7 * t_avg * 0.9) / 1000      # Mscf per psi of annulus pressure
    # tubing pressure at the injection point vs gas rate (table from the multiphase traverse)
    qg_grid = np.array([0, 150, 400, 800, 1200, 1800, 2500.0])
    q_liq_grid = np.array([max(gaslift.rate_at_injection(well, g, inj_md), 1) for g in qg_grid])
    pt_grid = np.array([gaslift.pwf_with_injection(well, max(ql, 5), g, inj_md)[1] for g, ql in zip(qg_grid, q_liq_grid)])
    n = int(days * 24 * 60 / dt_min)
    p_open_surface = design["p_inj_surface"] * 0.97
    p_close_surface = design["p_inj_surface"] * 0.88
    pc = design["p_inj_surface"]
    pt = float(np.interp(qi_design, qg_grid, pt_grid))
    valve_open = True
    tau_t = 25.0     # min, tubing response
    rows = []
    onset = int(0.45 * n) if scenario == "heading" else n + 1
    acc = []
    gas_factor = 1.0
    pc_depth = gaslift.casing_pressure(well, pc, inj_md)
    for k in range(n):
        if k >= onset:
            gas_factor = 0.45 + 0.05 * math.sin(k / 900)     # compressor problem: supply short
        q_sup = qi_design * gas_factor * (1 + 0.01 * rng.normal())
        if k % 30 == 0:
            pc_depth = gaslift.casing_pressure(well, pc, inj_md)
        if scenario == "heading" and k >= onset:
            if valve_open and pc <= p_close_surface:
                valve_open = False
            elif not valve_open and pc >= p_open_surface:
                valve_open = True
        qv = gaslift.thornhill_craver(pc_depth, pt, port, well.fluid.gas_sg, float(well.temperature(inj_md))) if (valve_open and pc_depth > pt) else 0.0
        if scenario != "heading" or k < onset:
            qv = min(qv, q_sup * 1.02)  # orifice valve in balance with supply
        pc += (q_sup - qv) / 1440.0 * dt_min / cap
        pt_eq = float(np.interp(qv, qg_grid, pt_grid))
        pt += (pt_eq - pt) * dt_min / tau_t
        q_liq = float(np.interp(qv, qg_grid, q_liq_grid))
        acc.append((pc, pt, q_sup, qv, q_liq))
        if (k + 1) % int(out_every_min / dt_min) == 0:
            a = np.array(acc)
            acc = [acc[-1]]
            day = len(daily) - days + k * dt_min / 1440
            ptub = well.comp.whp + 0.25 * (a[:, 4].mean() / max(q_liq_grid.max(), 1)) * 120 + rng.normal(0, 2)
            rows.append(dict(timestamp=(pd.Timestamp("2025-01-01") + pd.to_timedelta(day, "D")).round("min"), well=well.name,
                             p_casing=a[:, 0].mean(), p_tubing_head=ptub, q_inj_mscf=a[:, 2].mean(),
                             q_valve_mscf=a[:, 3].mean(), q_liquid=a[:, 4].mean(),
                             label="heading" if (scenario == "heading" and k >= onset + 600) else "normal"))
    df = pd.DataFrame(rows)
    lab = df.pop("label")
    df = df.drop(columns=["q_valve_mscf"])
    df = _sensor_noise(df, ["p_casing", "p_tubing_head", "q_inj_mscf", "q_liquid"], rng, rel=0.004)
    for c in ["p_casing", "p_tubing_head", "q_inj_mscf", "q_liquid"]:
        df[c] = df[c].round(1)
    return df, lab


# --------------------------------------------------------------------------- PCP

def pcp_stream(well: Well, design: dict, daily: pd.DataFrame, scenario: str, rng, days=HF_DAYS):
    n = days * 24
    t_days = len(daily) - days + np.arange(n) / 24
    pr = _interp_daily(daily, t_days, "pr_true")
    wc = _interp_daily(daily, t_days, "wc")
    disp, rating = lifts.PCP_MODELS[design["model"]]
    rpm = design["rpm"]
    pb = well.fluid.bubble_point()
    rows, labels = [], []
    for i in range(n):
        frac = i / n
        wear = max(frac - 0.4, 0) / 0.6 if scenario == "elastomer_wear" else 0.0
        eta = design["vol_eff"] * (1 - 0.45 * wear ** 1.2)
        grad = vlp.static_gradient(well, wc[i])
        # coupled: rate from pump, intake from IPR
        q = disp * rpm * eta
        qmax_in = float(ipr.composite_rate(80 + grad * 150, pr[i], well.res.j, min(pb, pr[i])))
        q = min(q, qmax_in)
        pwf = float(ipr.composite_pwf(q, pr[i], well.res.j, min(pb, pr[i])))
        pin = pwf - grad * 150
        dp = well.comp.whp + grad * (well.comp.tvd - 150) - pin
        torque = lifts.pcp_torque(disp, dp, rpm) * (1 + 0.25 * wear)  # swollen/worn elastomer friction
        if rng.random() < 0.002:
            torque *= 1.6  # sand slug
        amps = 20 + torque * rpm / 5252 * 0.7457 * 1000 / (1.732 * 480 * 0.85)
        rows.append(dict(timestamp=(pd.Timestamp("2025-01-01") + pd.to_timedelta(t_days[i], "D")).round("min"), well=well.name,
                         rpm=rpm, torque_ftlb=torque, amps=amps, p_intake=pin, q_liquid=q))
        labels.append("elastomer_wear" if wear > 0.1 else "normal")
    df = pd.DataFrame(rows)
    df = _sensor_noise(df, ["torque_ftlb", "amps", "p_intake", "q_liquid"], rng)
    for c in ["torque_ftlb", "amps", "p_intake", "q_liquid"]:
        df[c] = df[c].round(1)
    return df, pd.Series(labels)
