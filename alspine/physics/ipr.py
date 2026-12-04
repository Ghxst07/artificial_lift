"""Inflow performance: composite PI / Vogel (oil) and backpressure (gas)."""
from __future__ import annotations

import numpy as np


def composite_rate(pwf, pr, j, pb):
    """Liquid rate (STB/d) for undersaturated oil: PI above pb, Vogel below."""
    pwf = np.asarray(pwf, float)
    pb = min(pb, pr)
    qb = j * (pr - pb)
    vogel = qb + (j * pb / 1.8) * (1 - 0.2 * (pwf / pb) - 0.8 * (pwf / pb) ** 2) if pb > 0 else qb
    q = np.where(pwf >= pb, j * (pr - pwf), vogel)
    return np.maximum(q, 0.0)


def qmax(pr, j, pb):
    return float(composite_rate(0.0, pr, j, pb))


def composite_pwf(q, pr, j, pb):
    """Inverse IPR: flowing BHP for a liquid rate (analytic)."""
    q = np.asarray(q, float)
    pb = min(pb, pr)
    qb = j * (pr - pb)
    above = pr - q / j
    # Vogel inverse: 0.8 x^2 + 0.2 x - (1 - (q-qb)/(J pb/1.8)) = 0
    qv = j * pb / 1.8
    rhs = 1.0 - (q - qb) / max(qv, 1e-9)
    disc = np.maximum(0.04 + 3.2 * rhs, 0.0)
    x = (-0.2 + np.sqrt(disc)) / 1.6
    below = np.clip(x, 0.0, 1.0) * pb
    out = np.where(q <= qb, above, below)
    return np.where(q >= qmax(pr, j, pb), 0.0, out)


def j_from_test(q_test, pwf_test, pr, pb):
    """Back-calculate PI from one well test (used when PI is missing)."""
    if pwf_test >= pb:
        return q_test / max(pr - pwf_test, 1e-6)
    x = pwf_test / pb
    return q_test / ((pr - pb) + pb / 1.8 * (1 - 0.2 * x - 0.8 * x ** 2))


def darcy_j(k_md, h_ft, mu_cp, bo, re_ft=1000.0, rw_ft=0.354, skin=0.0):
    """Radial Darcy PI (STB/d/psi) from k-h; low-confidence fallback."""
    return 0.00708 * k_md * h_ft / (mu_cp * bo * (np.log(re_ft / rw_ft) - 0.75 + skin))


def gas_backpressure(pwf, pr, c, n):
    return c * np.maximum(pr ** 2 - np.asarray(pwf, float) ** 2, 0.0) ** n


def target_pwf(well, override=None):
    """Default design drawdown: keep pwf at 35 % of Pr (>= 250 psi) to limit free gas,
    sand and coning. Overridable per study."""
    if override is not None:
        return float(override)
    return max(0.35 * well.res.pr, 250.0)


def target_rate(well, pwf=None):
    pb = well.fluid.bubble_point()
    return float(composite_rate(target_pwf(well, pwf), well.res.pr, well.res.j, pb))
