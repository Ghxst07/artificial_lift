"""Vertical lift performance: Beggs-Brill pressure traverse (all inclinations).

The traverse integrates dp/dL = elevation + friction along the deviation survey
in ~50 ft segments (RK2). Acceleration is neglected (< 2-3 % in oil wells).
"""
from __future__ import annotations

import numpy as np

from . import pvt
from .well import Well

G = 32.174


def _swamee_jain(re, rel_rough):
    re = max(re, 1.0)
    if re < 2100:
        return 64.0 / re
    return 0.25 / np.log10(rel_rough / 3.7 + 5.74 / re ** 0.9) ** 2


def beggs_brill_gradient(p, t, q_liq, wc, glr, d_in, inc_deg_from_vertical, fluid, rough_in=0.0006):
    """Pressure gradient (psi/ft along hole) and holdup, flow pattern."""
    pr = pvt.properties(fluid, p, t)
    rs, bo, bg = float(pr["rs"]), float(pr["bo"]), float(pr["bg"])
    qo = q_liq * (1 - wc)
    qw = q_liq * wc
    d_ft = d_in / 12.0
    area = np.pi / 4 * d_ft ** 2
    vo = qo * bo * 5.615 / 86400 / area
    vw = qw * float(pr["bw"]) * 5.615 / 86400 / area
    free_gas = max(q_liq * glr - qo * rs, 0.0)
    vsg = free_gas * bg / 86400 / area
    vsl = vo + vw
    vm = max(vsl + vsg, 1e-6)
    lam = np.clip(vsl / vm, 1e-6, 1.0)
    fo = vo / max(vsl, 1e-12)
    rho_l = float(pr["rho_o"]) * fo + float(pr["rho_w"]) * (1 - fo)
    mu_l = float(pr["mu_o"]) * fo + float(pr["mu_w"]) * (1 - fo)
    sig_l = 30.0 * fo + 70.0 * (1 - fo)
    rho_g, mu_g = float(pr["rho_g"]), float(pr["mu_g"])
    theta = np.radians(90.0 - inc_deg_from_vertical)  # angle from horizontal

    if lam > 0.999:
        hl, pattern = 1.0, "liquid"
    else:
        nfr = vm ** 2 / (G * d_ft)
        l1 = 316 * lam ** 0.302
        l2 = 0.0009252 * lam ** -2.4684
        l3 = 0.10 * lam ** -1.4516
        l4 = 0.5 * lam ** -6.738
        if (lam < 0.01 and nfr < l1) or (lam >= 0.01 and nfr < l2):
            pattern = "segregated"
        elif lam >= 0.01 and l2 <= nfr <= l3:
            pattern = "transition"
        elif (0.01 <= lam < 0.4 and l3 < nfr <= l1) or (lam >= 0.4 and l3 < nfr <= l4):
            pattern = "intermittent"
        else:
            pattern = "distributed"
        nlv = 1.938 * vsl * (rho_l / sig_l) ** 0.25

        def holdup(pat):
            a, b, c = {"segregated": (0.98, 0.4846, 0.0868),
                       "intermittent": (0.845, 0.5351, 0.0173),
                       "distributed": (1.065, 0.5824, 0.0609)}[pat]
            h0 = max(a * lam ** b / nfr ** c, lam)
            if pat == "distributed":
                cc = 0.0
            else:
                dd, e, f, g = {"segregated": (0.011, -3.768, 3.539, -1.614),
                               "intermittent": (2.96, 0.305, -0.4473, 0.0978)}[pat]
                arg = dd * lam ** e * nlv ** f * nfr ** g
                cc = max((1 - lam) * np.log(arg), 0.0) if arg > 0 else 0.0
            psi = 1 + cc * (np.sin(1.8 * theta) - 0.333 * np.sin(1.8 * theta) ** 3)
            return float(np.clip(h0 * psi, lam, 1.0))

        if pattern == "transition":
            aa = (l3 - nfr) / (l3 - l2)
            hl = aa * holdup("segregated") + (1 - aa) * holdup("intermittent")
        else:
            hl = holdup(pattern)

    rho_s = rho_l * hl + rho_g * (1 - hl)
    rho_n = rho_l * lam + rho_g * (1 - lam)
    mu_n = mu_l * lam + mu_g * (1 - lam)
    re = 1488.0 * rho_n * vm * d_ft / max(mu_n, 1e-4)
    fn = _swamee_jain(re, rough_in / d_in)
    if hl < 1.0:
        y = lam / hl ** 2
        if 1.0 < y < 1.2:
            s = np.log(2.2 * y - 1.2)
        else:
            ly = np.log(max(y, 1e-9))
            s = ly / (-0.0523 + 3.182 * ly - 0.8725 * ly ** 2 + 0.01853 * ly ** 4)
        ftp = fn * np.exp(s)
    else:
        ftp = fn
    elev = rho_s * np.sin(theta)
    fric = ftp * rho_n * vm ** 2 / (2 * G * d_ft)
    return (elev + fric) / 144.0, hl, pattern


def traverse(well: Well, q_liq, p_top, md_top=0.0, md_bot=None, glr=None, wc=None,
             d_in=None, step=50.0, return_profile=False):
    """Integrate pressure from md_top (pressure p_top) down to md_bot."""
    md_bot = well.comp.md if md_bot is None else md_bot
    glr = well.fluid.gor * (1 - (well.fluid.wc if wc is None else wc)) if glr is None else glr
    wc = well.fluid.wc if wc is None else wc
    d_in = well.comp.tubing_id if d_in is None else d_in
    n = max(int(np.ceil((md_bot - md_top) / step)), 1)
    mds = np.linspace(md_top, md_bot, n + 1)
    p = p_top
    prof = [(md_top, p, float(well.temperature(md_top)), None)]
    for i in range(n):
        m0, m1 = mds[i], mds[i + 1]
        dm = m1 - m0
        inc0 = float(well.comp.inc_at(m0))
        t0 = float(well.temperature(m0))
        g0, _, _ = beggs_brill_gradient(p, t0, q_liq, wc, glr, d_in, inc0, well.fluid, well.comp.roughness)
        pm = p + g0 * dm
        inc1 = float(well.comp.inc_at(m1))
        t1 = float(well.temperature(m1))
        g1, hl, pat = beggs_brill_gradient(pm, t1, q_liq, wc, glr, d_in, inc1, well.fluid, well.comp.roughness)
        p = p + 0.5 * (g0 + g1) * dm
        prof.append((m1, p, t1, pat))
    if return_profile:
        return p, prof
    return p


def vlp_curve(well: Well, rates, glr=None, wc=None, whp=None):
    """Bottomhole pressure required to lift each rate to the wellhead."""
    whp = well.comp.whp if whp is None else whp
    return np.array([traverse(well, max(q, 1.0), whp, glr=glr, wc=wc, step=100.0) for q in rates])


def static_gradient(well: Well, wc=None):
    """Liquid column gradient (psi/ft), used for fluid-level and pump intake estimates."""
    wc = well.fluid.wc if wc is None else wc
    rho_o = 62.428 * well.fluid.oil_sg
    rho_w = pvt.water_density(well.fluid.water_salinity)
    return (rho_o * (1 - wc) + rho_w * wc) / 144.0


class VLPCache:
    """Pressure at depth md_bot vs (rate, water cut, GLR) on a grid, for fast reuse.

    Nodal solves inside Monte Carlo and the synthetic generator call this
    instead of a full traverse (Section 5.2: "nodal solves cached on a grid").
    """

    def __init__(self, well: Well, md_bot=None, q_max=None, whp=None,
                 nq=9, wc_grid=None, glr_grid=None):
        from scipy.interpolate import RegularGridInterpolator
        self.md_bot = well.comp.md if md_bot is None else md_bot
        q_max = q_max or 4000.0
        self.q = np.unique(np.r_[np.geomspace(20, q_max, nq)])
        self.wc = np.array([0.0, 0.3, 0.6, 0.85, 0.98]) if wc_grid is None else np.asarray(wc_grid)
        base_glr = well.fluid.gor * (1 - well.fluid.wc)
        self.glr = np.array([base_glr]) if glr_grid is None else np.asarray(glr_grid)
        whp = well.comp.whp if whp is None else whp
        vals = np.empty((len(self.q), len(self.wc), len(self.glr)))
        for i, q in enumerate(self.q):
            for k, wc in enumerate(self.wc):
                for m, g in enumerate(self.glr):
                    # Producing GLR scales with oil fraction unless an explicit GLR grid is given
                    glr = g if glr_grid is not None else well.fluid.gor * (1 - wc)
                    vals[i, k, m] = traverse(well, q, whp, md_bot=self.md_bot, glr=glr, wc=wc, step=150.0)
        self.vals = vals
        pts = (self.q, self.wc, self.glr) if len(self.glr) > 1 else (self.q, self.wc)
        self._f = RegularGridInterpolator(pts, vals if len(self.glr) > 1 else vals[:, :, 0],
                                          bounds_error=False, fill_value=None)

    def __call__(self, q, wc, glr=None):
        q = np.atleast_1d(np.asarray(q, float))
        wc = np.broadcast_to(np.asarray(wc, float), q.shape)
        if len(self.glr) > 1:
            g = np.broadcast_to(np.asarray(glr, float), q.shape)
            return self._f(np.column_stack([q, wc, g]))
        return self._f(np.column_stack([q, wc]))
