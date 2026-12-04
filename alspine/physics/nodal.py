"""Nodal analysis: IPR vs VLP intersection with Brent's method."""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from . import ipr, vlp
from .well import Well


def ipr_curve(well: Well, n=25):
    pb = well.fluid.bubble_point()
    qm = ipr.qmax(well.res.pr, well.res.j, pb)
    pwf = np.linspace(well.res.pr, 0, n)
    return ipr.composite_rate(pwf, well.res.pr, well.res.j, pb), pwf, qm


def solve(well: Well, glr=None, wc=None, whp=None, n_grid=14):
    """Natural-flow operating point.

    Returns dict with q, pwf, flowing (bool), and both curves for plotting.
    """
    pb = well.fluid.bubble_point()
    qm = ipr.qmax(well.res.pr, well.res.j, pb)
    rates = np.linspace(qm * 0.02, qm * 0.98, n_grid)
    p_vlp = vlp.vlp_curve(well, rates, glr=glr, wc=wc, whp=whp)
    p_ipr = ipr.composite_pwf(rates, well.res.pr, well.res.j, pb)
    diff = p_ipr - p_vlp
    out = {
        "ipr": {"q": rates.round(1).tolist(), "pwf": np.round(p_ipr, 1).tolist()},
        "vlp": {"q": rates.round(1).tolist(), "pwf": np.round(p_vlp, 1).tolist()},
        "qmax": round(qm, 1), "pb": round(pb, 1), "correlation": "Beggs-Brill (RK2, 50-100 ft steps)",
    }
    # Stable intersection: the highest-rate sign change from + (IPR above VLP) to -.
    idx = [i for i in range(len(diff) - 1) if diff[i] > 0 >= diff[i + 1]]
    if not idx:
        out.update(flowing=False, q=0.0, pwf=None,
                   reason="IPR and VLP do not intersect: well cannot flow naturally; lift is technically required")
        return out
    i = idx[-1]

    def f(q):
        return float(ipr.composite_pwf(q, well.res.pr, well.res.j, pb)) - vlp.traverse(well, q, well.comp.whp if whp is None else whp, glr=glr, wc=wc)

    q = brentq(f, rates[i], rates[i + 1], xtol=0.5)
    out.update(flowing=True, q=round(q, 1), pwf=round(float(ipr.composite_pwf(q, well.res.pr, well.res.j, pb)), 1),
               q_oil=round(q * (1 - (well.fluid.wc if wc is None else wc)), 1))
    return out
