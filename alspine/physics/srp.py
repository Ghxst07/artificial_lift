"""Sucker rod pump: Gibbs damped wave equation (forward FD and inverse Fourier),
a physical pump-chamber model for card synthesis, and an API RP 11L-style designer.

Wave equation along the rod (x down, u = upward displacement, ft):
    d2u/dt2 = a^2 d2u/dx2 - c du/dt
Rod tension T = -E A du/dx. Surface load = buoyant rod weight + T(0).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import numpy as np

from . import ipr, vlp
from .well import Well

E_STEEL = 30.5e6            # psi
A_SOUND = 16300.0           # ft/s, steel rods with couplings
RODS = {                     # diameter (in): area in2, weight lb/ft (with couplings)
    0.75: (0.442, 1.63),
    0.875: (0.601, 2.22),
    1.0: (0.785, 2.90),
}
PLUNGERS = [1.25, 1.5, 1.75, 2.0, 2.25, 2.75]
UNITS = [  # API designation: torque (kin-lb), structure (100 lb), max stroke (in)
    ("C-114-143-64", 114, 143, 64), ("C-228-213-86", 228, 213, 86), ("C-320-256-100", 320, 256, 100),
    ("C-456-305-120", 456, 305, 120), ("C-640-365-144", 640, 365, 144), ("C-912-427-168", 912, 427, 168),
]
TENSILE_D = 115_000.0        # psi, grade D rods
CARD_CLASSES = ["full_pump", "fluid_pound", "gas_interference", "travelling_valve_leak",
                "standing_valve_leak", "gas_lock", "rod_part", "pump_tagging"]


@dataclass
class SRPDesign:
    unit: str = "C-320-256-100"
    stroke_in: float = 100.0
    spm: float = 8.0
    plunger_in: float = 1.75
    rod_in: float = 0.875
    pump_md: float = 6000.0
    torque_rating: float = 320.0
    structure_rating: float = 256.0

    def to_dict(self):
        return asdict(self)


def damping_coeff(length_ft, nu=0.08):
    """Gibbs damping coefficient (1/s) from a dimensionless damping factor."""
    return math.pi * A_SOUND * nu / (2 * length_ft)


# --------------------------------------------------------------------------- forward simulation

def simulate_card(length_ft=5000.0, rod_in=0.875, plunger_in=1.75, stroke_in=100.0, spm=8.0,
                  p_intake=200.0, p_discharge=2200.0, fillage=1.0, gvf=0.0, condition="full_pump",
                  severity=0.5, n_cycles=4, n_out=200, nu=0.08, seed=None):
    """Synthesise surface and downhole dynamometer cards from physics.

    The pump chamber is modelled with standing/travelling valve logic, isothermal
    free-gas compression and liquid inflow limited by fillage. Faults are
    imposed as physical changes (leak conductance, gas fraction, rod parted,
    spacing), not by drawing shapes.
    """
    rng = np.random.default_rng(seed)
    ar, wr = RODS[rod_in]
    ap = math.pi / 4 * plunger_in ** 2
    ea = E_STEEL * ar
    L = length_ft
    sg_fluid = (p_discharge - 14.7) / max(0.433 * L, 1)  # only for buoyancy approx
    w_rf = wr * L * (1 - 0.128 * min(max(sg_fluid, 0.8), 1.2))
    if condition == "rod_part":
        part = 0.35 + 0.5 * severity            # parted at fraction of length from surface
        L = length_ft * part
        w_rf = wr * L * (1 - 0.128)
    c = damping_coeff(L, nu)
    nseg = 40
    dx = L / nseg
    dt = 0.9 * dx / A_SOUND
    period = 60.0 / spm
    steps_per = int(math.ceil(period / dt))
    dt = period / steps_per
    r2 = (A_SOUND * dt / dx) ** 2
    S = stroke_in / 12.0
    w = 2 * math.pi / period

    def surf(t):  # slight asymmetry of a conventional unit
        return S / 2 * (1 - math.cos(w * t)) + 0.03 * S * math.sin(2 * w * t)

    u_prev = np.zeros(nseg + 1)
    u = np.zeros(nseg + 1)
    l_dead = 0.6 if condition != "gas_lock" else 1.2
    if condition == "gas_lock":
        gvf, fillage = 0.995, 0.0
        p_intake = min(p_intake, 80.0)
    if condition == "gas_interference":
        gvf = max(gvf, 0.35 + 0.4 * severity)
        fillage = 1.0
    if condition == "fluid_pound":
        fillage = min(fillage, 0.85 - 0.5 * severity)
        p_intake = min(p_intake, 60.0)
    k_tv = k_sv = None
    dp_nom = max(p_discharge - p_intake, 1.0)
    if condition == "travelling_valve_leak":
        k_tv = (0.15 + 0.45 * severity) * S * w / math.sqrt(dp_nom)
    if condition == "standing_valve_leak":
        k_sv = (0.15 + 0.45 * severity) * S * w / math.sqrt(dp_nom)
    tag_gap = None
    if condition == "pump_tagging":
        tag_gap = 0.25 - 0.2 * severity    # ft of plunger travel below the normal bottom before contact
    K_EFF = 40_000.0                        # psi: liquid + tubing/barrel compliance

    def chamber_p(l_ch, l_l, n_g, p0):
        """Solve l_ch = l_l (1 - (p - p_intake)/K) + n_g/p for p (Newton)."""
        p = max(p0, 1.0)
        for _ in range(30):
            g = l_l * (1 - (p - p_intake) / K_EFF) + n_g / p - l_ch
            dg = -l_l / K_EFF - n_g / p ** 2
            step = g / dg
            p_new = p - step
            if p_new <= 0:
                p_new = p / 2
            if abs(p_new - p) < 0.01:
                return p_new
            p = p_new
        return p

    x_ref = 0.0
    l_liq, n_gas = l_dead, 0.0      # liquid length in chamber (ft), gas content p*l (psi*ft)
    p_ch = p_discharge
    liq_budget = 0.0
    hist_t, hist_us, hist_ts, hist_up, hist_fp = [], [], [], [], []
    xp_min_cycle = 0.0
    xp_prev = 0.0
    F = 0.0
    total = steps_per * n_cycles
    for n in range(1, total + 1):
        t = n * dt
        u_new = np.empty_like(u)
        u_new[0] = surf(t)
        lap = u[2:] - 2 * u[1:-1] + u[:-2]
        u_new[1:-1] = 2 * u[1:-1] - u_prev[1:-1] + r2 * lap - c * dt * (u[1:-1] - u_prev[1:-1])
        ghost = u[-2] - 2 * dx * F / ea
        u_new[-1] = 2 * u[-1] - u_prev[-1] + r2 * (ghost - 2 * u[-1] + u[-2]) - c * dt * (u[-1] - u_prev[-1])
        u_prev, u = u, u_new
        xp = u[-1]
        v = (xp - xp_prev) / dt
        xp_prev = xp
        if n % steps_per == 1:      # bottom of stroke: new cycle, refresh inflow budget
            if n > steps_per:
                x_ref = xp_min_cycle
            liq_budget = fillage * S * 1.05
            xp_min_cycle = xp
        xp_min_cycle = min(xp_min_cycle, xp)

        if condition == "rod_part":
            F = 0.0
        else:
            l_ch = max(l_dead + xp - x_ref, 0.02)
            if k_tv is not None:       # tubing liquid leaks into the chamber through the plunger
                l_liq += k_tv * math.sqrt(max(p_discharge - p_ch, 0.0)) * dt
            if k_sv is not None:       # chamber liquid leaks back to the casing
                l_liq -= k_sv * math.sqrt(max(p_ch - p_intake, 0.0)) * dt
            l_liq = max(l_liq, 1e-3)
            p_ch = chamber_p(l_ch, l_liq, n_gas, p_ch)
            if p_ch < p_intake:                  # standing valve opens: fill at intake pressure
                p_ch = p_intake
                room = l_ch - (l_liq + n_gas / p_intake)
                if room > 0:
                    dliq = min(room * (1 - gvf), max(liq_budget, 0.0))
                    liq_budget -= dliq
                    l_liq += dliq
                    n_gas += p_intake * (room - dliq)
            elif p_ch > p_discharge:             # travelling valve opens: expel gas first, then liquid
                p_ch = p_discharge
                excess = l_liq * (1 - (p_ch - p_intake) / K_EFF) + n_gas / p_ch - l_ch
                if excess > 0:
                    g_out = min(excess, n_gas / p_ch)
                    n_gas -= g_out * p_ch
                    l_liq -= (excess - g_out) / (1 - (p_ch - p_intake) / K_EFF)
            F_new = (p_discharge - p_ch) * ap + 150.0 * math.tanh(v / 0.2)
            if tag_gap is not None and n > steps_per and xp < x_ref + tag_gap:
                F_new -= 3.0e4 * (x_ref + tag_gap - xp)   # compressive impact when the plunger tags
            F = F + 0.35 * (F_new - F)   # relaxation: keeps the stiff pump/rod coupling stable
        if n > steps_per * (n_cycles - 1):
            hist_t.append(t)
            hist_us.append(u[0])
            hist_ts.append(-ea * (u[1] - u[0]) / dx)
            hist_up.append(xp)
            hist_fp.append(F)

    t_arr = np.array(hist_t) - hist_t[0]
    idx = np.linspace(0, len(t_arr) - 1, n_out).astype(int)
    pos_s = np.array(hist_us)[idx] * 12
    load_s = np.array(hist_ts)[idx] + w_rf
    pos_d = (np.array(hist_up)[idx] - np.min(hist_up)) * 12
    load_d = np.array(hist_fp)[idx]
    noise = rng.normal(0, 0.006 * (np.ptp(load_s) + 1000), n_out) if seed is not None else 0
    return {
        "t": t_arr[idx].round(4).tolist(),
        "surface": {"position_in": pos_s.round(2).tolist(), "load_lbf": (load_s + noise).round(1).tolist()},
        "downhole": {"position_in": pos_d.round(2).tolist(), "load_lbf": load_d.round(1).tolist()},
        "meta": {"condition": condition, "severity": severity, "spm": spm, "stroke_in": stroke_in,
                 "plunger_in": plunger_in, "rod_in": rod_in, "length_ft": length_ft,
                 "p_intake": p_intake, "p_discharge": p_discharge, "fillage_input": fillage,
                 "gvf": gvf, "w_rf": round(w_rf, 1), "fo_lbf": round((p_discharge - p_intake) * ap, 1),
                 "damping_c": round(c, 4)},
    }


# --------------------------------------------------------------------------- inverse (diagnostic)

def downhole_from_surface(t, pos_in, load_lbf, length_ft, rod_in=0.875, nu=0.08, n_harm=15, w_rf=None,
                          sg=1.0):
    """Gibbs Fourier method: compute the downhole card from a surface card.

    Each harmonic U_n(x) obeys U'' = lam^2 U with lam^2 = (-w^2 + i c w)/a^2,
    U(0) from polished-rod position, U'(0) = -T(0)/EA from dynamic load.
    """
    ar, wr = RODS[rod_in]
    ea = E_STEEL * ar
    w_rf = wr * length_ft * (1 - 0.128 * sg) if w_rf is None else w_rf
    c = damping_coeff(length_ft, nu)
    t = np.asarray(t, float)
    period = (t[-1] - t[0]) * len(t) / (len(t) - 1)
    u0 = np.asarray(pos_in, float) / 12.0
    d0 = np.asarray(load_lbf, float) - w_rf
    N = len(t)
    U0 = np.fft.rfft(u0)
    T0 = np.fft.rfft(d0)
    UL = np.zeros_like(U0)
    TL = np.zeros_like(T0)
    for k in range(min(n_harm + 1, len(U0))):
        om = 2 * math.pi * k / period
        dU0 = -T0[k] / ea
        if k == 0:
            UL[k] = U0[k] + dU0 * length_ft
            TL[k] = T0[k]
            continue
        lam = np.sqrt((-om ** 2 + 1j * c * om) / A_SOUND ** 2)
        ch, sh = np.cosh(lam * length_ft), np.sinh(lam * length_ft)
        UL[k] = U0[k] * ch + dU0 * sh / lam
        TL[k] = -ea * (U0[k] * lam * sh + dU0 * ch)
    pos_d = np.fft.irfft(UL, n=N) * 12
    load_d = np.fft.irfft(TL, n=N)
    pos_d -= pos_d.min()
    return {"position_in": pos_d.round(2).tolist(), "load_lbf": load_d.round(1).tolist(),
            "method": f"Gibbs Fourier inverse, {n_harm} harmonics, damping c={c:.3f} 1/s"}


def card_features(pos, load):
    """Shape metrics used by both rules and ML (normalised to the card's box)."""
    pos = np.asarray(pos, float)
    load = np.asarray(load, float)
    pn = (pos - pos.min()) / max(np.ptp(pos), 1e-6)
    ln = (load - load.min()) / max(np.ptp(load), 1e-6)
    area = 0.5 * abs(np.dot(pn, np.roll(ln, 1)) - np.dot(ln, np.roll(pn, 1)))
    top = int(np.argmax(pn))
    up_l, dn_l = ln[:top + 1], ln[top:]
    up_p, dn_p = pn[:top + 1], pn[top:]
    # Fillage: on the downstroke, where the load drops below mid-load (from the top of stroke)
    below = np.where(dn_l < 0.5)[0]
    fill = float(dn_p[below[0]]) if len(below) else 0.0
    rise = np.where(up_l > 0.5)[0]
    rise_pos = float(up_p[rise[0]]) if len(rise) else 1.0
    return {
        "area_ratio": round(float(area), 4),
        "fillage_est": round(fill, 3),
        "load_rise_pos": round(rise_pos, 3),
        "upstroke_mean": round(float(up_l.mean()), 3),
        "downstroke_mean": round(float(dn_l.mean()), 3),
        "load_range_lbf": round(float(np.ptp(load)), 1),
        "min_load_lbf": round(float(load.min()), 1),
        "max_load_lbf": round(float(load.max()), 1),
        "net_stroke_in": round(float(np.ptp(pos)), 2),
    }


# --------------------------------------------------------------------------- design

def design(well: Well, target_q=None, target_pwf=None, vol_eff=0.80, service_factor=0.9):
    """Enumerate unit x stroke x SPM x plunger x rod; screen on displacement, Goodman,
    gearbox torque, structure; minimise energy/bbl with a rod-stress penalty."""
    pb = well.fluid.bubble_point()
    if target_q is None:
        target_q = ipr.target_rate(well, target_pwf)
    pwf = float(ipr.composite_pwf(target_q, well.res.pr, well.res.j, pb))
    pump_md = max(well.comp.md - 200.0, 500.0)
    pump_tvd = float(well.comp.tvd_at(pump_md))
    grad = vlp.static_gradient(well)
    p_int = max(pwf - grad * (well.comp.tvd - pump_tvd), 25.0)
    p_dis = well.comp.whp + grad * pump_tvd   # gas vented up the casing
    L = pump_md
    sg = grad / 0.433
    cands = []
    for unit, trq, struct, smax in UNITS:
        for stroke in sorted({smax, round(smax * 0.8)}):
            for spm in [4, 5, 6, 7, 8, 9, 10, 11, 12]:
                for d in PLUNGERS:
                    for rod in RODS:
                        ar, wr = RODS[rod]
                        ap = math.pi / 4 * d ** 2
                        fo = (p_dis - p_int) * ap
                        wr_tot = wr * L
                        w_rf = wr_tot * (1 - 0.128 * sg)
                        alpha = stroke * spm ** 2 / 70500.0       # Mills impulse factor
                        stretch = fo * L * 12 / (E_STEEL * ar)
                        overtravel = stroke * alpha * 0.6
                        sp = max(stroke - stretch + overtravel, 0.0)
                        pd = 0.1166 * sp * spm * d ** 2
                        q_cap = pd * vol_eff
                        if q_cap < target_q:
                            continue
                        pprl = w_rf + fo + wr_tot * alpha
                        mprl = max(w_rf - wr_tot * alpha, 0.0)
                        smax_psi, smin_psi = pprl / ar, mprl / ar
                        s_allow = service_factor * (TENSILE_D / 4 + 0.5625 * smin_psi)
                        goodman = smax_psi / s_allow
                        torque = (pprl - mprl) * stroke / 4 / 1000.0   # kin-lb
                        reasons = []
                        if goodman > 1.0:
                            reasons.append(f"rod stress {goodman:.0%} of Goodman allowable")
                        if torque > trq:
                            reasons.append(f"torque {torque:.0f} > {trq} kin-lb")
                        if pprl / 100 > struct:
                            reasons.append(f"PPRL {pprl:.0f} lb > structure {struct*100} lb")
                        if rod == 0.75 and d >= 2.25:
                            reasons.append("small rods with large plunger")
                        prhp = fo * sp * spm / (12 * 33000) / 0.75
                        q_act = min(q_cap, float(ipr.composite_rate(max(p_int, 0), well.res.pr, well.res.j, pb)))
                        kwh_bbl = prhp / 0.6 * 0.7457 * 24 / max(q_act, 1)
                        score = kwh_bbl * (1 + max(goodman - 0.75, 0) * 2) + 0.002 * spm
                        cands.append(dict(unit=unit, stroke_in=stroke, spm=spm, plunger_in=d, rod_in=rod,
                                          pd_bpd=round(pd, 1), q_capacity=round(q_cap, 1),
                                          pprl_lbf=round(pprl), mprl_lbf=round(mprl), goodman=round(goodman, 3),
                                          torque_kinlb=round(torque, 1), torque_rating=trq, structure_rating=struct,
                                          prhp=round(prhp, 1), kwh_per_bbl=round(kwh_bbl, 3), fo_lbf=round(fo),
                                          feasible=not reasons, reasons=reasons, score=round(score, 4)))
    feas = sorted([c for c in cands if c["feasible"]], key=lambda c: c["score"])
    best = feas[0] if feas else None
    out = {"target_q": round(target_q, 1), "target_pwf": round(pwf, 1), "pump_md": round(pump_md),
           "p_intake": round(p_int, 1), "p_discharge": round(p_dis, 1), "n_candidates": len(cands),
           "n_feasible": len(feas), "top5": feas[:5], "feasible": best is not None,
           "method": "API RP 11L-style first pass (Mills impulse factor, Modified Goodman), then Gibbs wave-equation check"}
    if best:
        d = SRPDesign(unit=best["unit"], stroke_in=best["stroke_in"], spm=best["spm"], plunger_in=best["plunger_in"],
                      rod_in=best["rod_in"], pump_md=round(pump_md), torque_rating=best["torque_rating"],
                      structure_rating=best["structure_rating"])
        sim = simulate_card(L, best["rod_in"], best["plunger_in"], best["stroke_in"], best["spm"], p_int, p_dis,
                            n_out=120)
        out["design"] = d.to_dict()
        out["wave_check"] = {"pprl_lbf": round(max(sim["surface"]["load_lbf"])),
                             "mprl_lbf": round(min(sim["surface"]["load_lbf"])),
                             "net_plunger_stroke_in": round(max(sim["downhole"]["position_in"]), 1)}
        out["predicted_cards"] = {"surface": sim["surface"], "downhole": sim["downhole"]}
    else:
        out["design"] = None
        infeasible = [c for c in cands if not c["feasible"]]
        out["nearest_infeasible"] = sorted(infeasible, key=lambda c: c["goodman"])[:3]
        if not cands:
            out["reason"] = "no catalogue combination reaches the target rate"
    return out
