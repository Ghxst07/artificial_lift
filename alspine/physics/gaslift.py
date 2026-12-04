"""Continuous gas lift: injection depth, unloading valves, lift performance curve,
economic optimum and multi-well allocation (SLSQP), Thornhill-Craver valve flow."""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq, minimize

from . import ipr, pvt, vlp
from .well import Well

KILL_GRAD = 0.45   # psi/ft, kill / load fluid
DP_VALVE = 100.0   # psi casing-tubing differential at the operating valve


def casing_pressure(well: Well, p_surface, md):
    """Static gas column pressure in the annulus."""
    tvd = float(well.comp.tvd_at(md))
    t_avg = (well.fluid.t_surf + float(well.temperature(md))) / 2 + 459.67
    z = float(pvt.z_hall_yarborough(p_surface, t_avg - 459.67, well.fluid.gas_sg))
    return p_surface * math.exp(0.01875 * well.fluid.gas_sg * tvd / (z * t_avg))


def pwf_with_injection(well: Well, q, q_inj_mscf, inj_md, wc=None):
    """Flowing BHP: traverse with formation+injected GLR above the injection point,
    formation GLR below it."""
    wc = well.fluid.wc if wc is None else wc
    glr_f = well.fluid.gor * (1 - wc)
    glr_t = glr_f + q_inj_mscf * 1000.0 / max(q, 1.0)
    p_inj = vlp.traverse(well, q, well.comp.whp, md_bot=inj_md, glr=glr_t, wc=wc, step=200.0)
    return vlp.traverse(well, q, p_inj, md_top=inj_md, md_bot=well.comp.md, glr=glr_f, wc=wc, step=200.0), p_inj


def rate_at_injection(well: Well, q_inj_mscf, inj_md, wc=None):
    pb = well.fluid.bubble_point()
    pr, j = well.res.pr, well.res.j
    qm = ipr.qmax(pr, j, pb)

    def f(q):
        return float(ipr.composite_pwf(q, pr, j, pb)) - pwf_with_injection(well, q, q_inj_mscf, inj_md, wc)[0]

    grid = np.linspace(qm * 0.03, qm * 0.97, 8)
    vals = [f(q) for q in grid]
    idx = [i for i in range(len(grid) - 1) if vals[i] > 0 >= vals[i + 1]]
    if not idx:
        return 0.0
    i = idx[-1]
    return float(brentq(f, grid[i], grid[i + 1], xtol=1.0))


def injection_depth(well: Well, p_inj_surface, q_design, q_inj_mscf):
    """Deepest point where casing pressure - dP_valve still exceeds flowing tubing pressure."""
    mds = np.linspace(500, well.comp.md - 100, 30)
    glr_t = well.fluid.gor * (1 - well.fluid.wc) + q_inj_mscf * 1000 / max(q_design, 1)
    best = mds[0]
    p_t_prev = well.comp.whp
    md_prev = 0.0
    for md in mds:
        p_t = vlp.traverse(well, q_design, p_t_prev, md_top=md_prev, md_bot=md, glr=glr_t, step=200.0)
        p_t_prev, md_prev = p_t, md
        if casing_pressure(well, p_inj_surface, md) - DP_VALVE >= p_t:
            best = md
        else:
            break
    return float(best)


def unloading_valves(well: Well, p_kick, p_inj_surface, inj_md, max_valves=8):
    """API-style spacing with a kill-fluid gradient and a 20 psi drop per valve."""
    depths = []
    d = (p_kick - well.comp.whp) / KILL_GRAD
    pso = p_inj_surface
    while d < inj_md - 150 and len(depths) < max_valves:
        depths.append(round(d))
        pso -= 20.0
        p_c = casing_pressure(well, pso, d)
        p_t = well.comp.whp + 0.15 * float(well.comp.tvd_at(d))   # design unloading tubing gradient
        d = d + max((p_c - p_t) / KILL_GRAD, 250.0)
    depths.append(round(inj_md))
    return depths


def thornhill_craver(p_up, p_down, port_in, gas_sg=0.7, t_f=150.0, cd=0.865, k=1.27):
    """Gas passage through a valve port, Mscf/d."""
    area = math.pi / 4 * port_in ** 2
    r = max(min(p_down / p_up, 1.0), (2 / (k + 1)) ** (k / (k - 1)))
    term = (2 * 32.17 * k / (k - 1)) * (r ** (2 / k) - r ** ((k + 1) / k))
    return 155.5 * cd * area * p_up * math.sqrt(max(term, 0) / (gas_sg * (t_f + 459.67)))


def performance_curve(well: Well, inj_md, q_inj_grid=None):
    q_inj_grid = np.array([0, 100, 250, 400, 600, 850, 1150, 1500, 2000]) if q_inj_grid is None else np.asarray(q_inj_grid)
    q = np.array([rate_at_injection(well, qi, inj_md) for qi in q_inj_grid])
    return q_inj_grid, q


def design(well: Well, p_inj_surface=1200.0, gas_cost_per_mscf=2.5, max_gas=2500.0):
    pb = well.fluid.bubble_point()
    q_guess = 0.6 * ipr.qmax(well.res.pr, well.res.j, pb)
    inj_md = injection_depth(well, p_inj_surface, q_guess, 600.0)
    qi, ql = performance_curve(well, inj_md)
    qo = ql * (1 - well.fluid.wc)
    value = qo * well.econ.oil_price * (1 - well.econ.royalty) - qi * gas_cost_per_mscf
    # Economic optimum: marginal oil value equals marginal gas cost (on a smooth fit)
    fine = np.linspace(qi[0], min(qi[-1], max_gas), 200)
    fit = np.interp(fine, qi, value)
    k = int(np.argmax(fit))
    q_opt = float(fine[k])
    q_liq_opt = float(np.interp(q_opt, qi, ql))
    port = next((p for p in [0.125, 0.1875, 0.25, 0.3125, 0.375, 0.5]
                 if thornhill_craver(casing_pressure(well, p_inj_surface, inj_md),
                                     casing_pressure(well, p_inj_surface, inj_md) - DP_VALVE, p, well.fluid.gas_sg) >= q_opt * 1.1), 0.5)
    valves = unloading_valves(well, p_kick=p_inj_surface + 100, p_inj_surface=p_inj_surface, inj_md=inj_md)
    mode = "intermittent" if well.res.j < 0.3 or q_liq_opt < 100 else "continuous"
    return {
        "injection_md": round(inj_md), "valve_depths_md": valves, "orifice_port_in": port,
        "performance_curve": {"q_inj_mscf": qi.round(0).tolist(), "q_liq": ql.round(1).tolist(), "q_oil": qo.round(1).tolist()},
        "optimum_q_inj_mscf": round(q_opt), "q_liq_at_optimum": round(q_liq_opt, 1),
        "q_oil_at_optimum": round(q_liq_opt * (1 - well.fluid.wc), 1), "mode": mode,
        "feasible": q_liq_opt > 0,
        "design": {"injection_md": round(inj_md), "q_inj_mscf": round(q_opt), "p_inj_surface": p_inj_surface,
                   "port_in": port, "valves": len(valves)},
        "method": "nodal with injected GLR above point of balance; optimum where d(q_oil)/d(q_gas) x P_oil = c_gas",
    }


def allocate(curves: dict, total_gas: float, oil_price=75.0, gas_cost=2.5):
    """Allocate limited compressor gas across wells to maximise total value (SLSQP).

    curves: {well: (q_inj_grid, q_oil)}.
    """
    names = list(curves)
    fs = [lambda x, c=curves[n]: float(np.interp(x, c[0], c[1])) for n in names]
    hi = [float(curves[n][0][-1]) for n in names]

    def neg(x):
        return -sum(oil_price * f(xi) - gas_cost * xi for f, xi in zip(fs, x))

    x0 = np.full(len(names), total_gas / len(names))
    res = minimize(neg, np.minimum(x0, hi), method="SLSQP", bounds=[(0, h) for h in hi],
                   constraints=[{"type": "ineq", "fun": lambda x: total_gas - x.sum()}])
    alloc = {n: round(float(x), 1) for n, x in zip(names, res.x)}
    oil = {n: round(fs[i](res.x[i]), 1) for i, n in enumerate(names)}
    return {"allocation_mscf": alloc, "q_oil": oil, "total_oil": round(sum(oil.values()), 1),
            "gas_used": round(float(res.x.sum()), 1), "converged": bool(res.success),
            "method": "SLSQP, total gas <= capacity (equal-slope condition at optimum)"}
