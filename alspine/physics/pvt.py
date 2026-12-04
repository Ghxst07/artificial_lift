"""Black-oil PVT correlations (field units).

Units: pressure psia, temperature degF, GOR scf/STB, Bo rb/STB, viscosity cP,
density lbm/ft3. Lab PVT, when given, overrides correlations; anything computed
here is tagged "derived" by the callers.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np


@dataclass
class Fluid:
    api: float = 32.0            # stock-tank oil gravity
    gas_sg: float = 0.75         # gas specific gravity (air = 1)
    gor: float = 450.0           # producing / solution GOR at pb, scf/STB
    wc: float = 0.3              # water cut, fraction
    water_salinity: float = 3.0  # wt% NaCl
    t_res: float = 190.0         # reservoir temperature, degF
    t_surf: float = 80.0         # surface temperature, degF
    pb: float | None = None      # bubble point (lab), psia; derived if None

    def to_dict(self):
        d = asdict(self)
        d["pb"] = self.bubble_point()
        return d

    @property
    def oil_sg(self) -> float:
        return 141.5 / (131.5 + self.api)

    def bubble_point(self, t: float | None = None) -> float:
        if self.pb is not None:
            return float(self.pb)
        return float(standing_pb(self.gor, self.gas_sg, self.api, self.t_res if t is None else t))


# --------------------------------------------------------------------------- oil

def standing_pb(rsb, gas_sg, api, t):
    """Standing (1947) bubble point pressure, psia."""
    a = 0.00091 * t - 0.0125 * api
    return 18.2 * ((rsb / gas_sg) ** 0.83 * 10.0 ** a - 1.4)


def standing_rs(p, gas_sg, api, t, rsb=None, pb=None):
    """Standing solution GOR, scf/STB. Capped at rsb above pb."""
    p = np.asarray(p, dtype=float)
    rs = gas_sg * ((p / 18.2 + 1.4) * 10.0 ** (0.0125 * api - 0.00091 * t)) ** 1.2048
    if rsb is not None:
        if pb is not None:
            rs = np.where(p >= pb, rsb, np.minimum(rs * rsb / max(_rs_at(pb, gas_sg, api, t), 1e-9), rsb))
        else:
            rs = np.minimum(rs, rsb)
    return rs


def _rs_at(p, gas_sg, api, t):
    return gas_sg * ((p / 18.2 + 1.4) * 10.0 ** (0.0125 * api - 0.00091 * t)) ** 1.2048


def standing_bo(rs, gas_sg, oil_sg, t):
    """Standing saturated oil FVF, rb/STB."""
    return 0.9759 + 0.00012 * (rs * np.sqrt(gas_sg / oil_sg) + 1.25 * t) ** 1.2


def vasquez_beggs_co(rsb, t, gas_sg, api, p):
    """Vasquez-Beggs undersaturated oil compressibility, 1/psi."""
    return (-1433.0 + 5.0 * rsb + 17.2 * t - 1180.0 * gas_sg + 12.61 * api) / (1e5 * np.maximum(p, 1.0))


def beggs_robinson_dead(api, t):
    x = t ** -1.163 * np.exp(6.9824 - 0.04658 * api)
    return 10.0 ** x - 1.0


def beggs_robinson_live(mu_od, rs):
    a = 10.715 * (rs + 100.0) ** -0.515
    b = 5.44 * (rs + 150.0) ** -0.338
    return a * mu_od ** b


# --------------------------------------------------------------------------- gas

def sutton_pseudocritical(gas_sg):
    tpc = 169.2 + 349.5 * gas_sg - 74.0 * gas_sg ** 2      # degR
    ppc = 756.8 - 131.0 * gas_sg - 3.6 * gas_sg ** 2       # psia
    return tpc, ppc


def z_hall_yarborough(p, t, gas_sg):
    """Hall-Yarborough Z-factor via Newton iteration (vectorised)."""
    tpc, ppc = sutton_pseudocritical(gas_sg)
    tpr = (np.asarray(t, float) + 459.67) / tpc
    ppr = np.asarray(p, float) / ppc
    tr = 1.0 / tpr
    a = 0.06125 * tr * np.exp(-1.2 * (1 - tr) ** 2)
    b = 14.76 * tr - 9.76 * tr ** 2 + 4.58 * tr ** 3
    c = 90.7 * tr - 242.2 * tr ** 2 + 42.4 * tr ** 3
    d = 2.18 + 2.82 * tr
    y = np.full(np.broadcast(ppr, tr).shape, 0.01)
    for _ in range(60):
        f = -a * ppr + (y + y ** 2 + y ** 3 - y ** 4) / (1 - y) ** 3 - b * y ** 2 + c * y ** d
        df = (1 + 4 * y + 4 * y ** 2 - 4 * y ** 3 + y ** 4) / (1 - y) ** 4 - 2 * b * y + c * d * y ** (d - 1)
        y_new = np.clip(y - f / df, 1e-6, 0.95)
        if np.all(np.abs(y_new - y) < 1e-10):
            y = y_new
            break
        y = y_new
    return np.where(ppr < 1e-6, 1.0, a * ppr / y)


def gas_fvf(p, t, z):
    """Bg in ft3/scf."""
    return 0.02827 * z * (t + 459.67) / np.maximum(p, 1.0)


def gas_density(p, t, gas_sg, z):
    return 2.7 * gas_sg * p / (z * (t + 459.67))


def lee_gas_viscosity(p, t, gas_sg, z):
    tr = t + 459.67
    mw = 28.97 * gas_sg
    rho = gas_density(p, t, gas_sg, z) / 62.428  # g/cc
    k = (9.4 + 0.02 * mw) * tr ** 1.5 / (209 + 19 * mw + tr)
    x = 3.5 + 986.0 / tr + 0.01 * mw
    y = 2.4 - 0.2 * x
    return 1e-4 * k * np.exp(x * rho ** y)


# --------------------------------------------------------------------------- water (McCain)

def water_density(salinity_wt):
    return 62.368 + 0.438603 * salinity_wt + 1.60074e-3 * salinity_wt ** 2


def water_viscosity(t, salinity_wt):
    s = salinity_wt
    a = 109.574 - 8.40564 * s + 0.313314 * s ** 2 + 8.72213e-3 * s ** 3
    b = -1.12166 + 2.63951e-2 * s - 6.79461e-4 * s ** 2 - 5.47119e-5 * s ** 3 + 1.55586e-6 * s ** 4
    return a * np.maximum(t, 40.0) ** b


# --------------------------------------------------------------------------- bundle

def properties(fluid: Fluid, p, t):
    """All black-oil properties at (p, t). Arrays broadcast."""
    p = np.maximum(np.asarray(p, float), 14.7)
    t = np.asarray(t, float)
    pb = fluid.bubble_point()
    rsb = fluid.gor
    rs = np.where(p >= pb, rsb, np.minimum(_rs_at(p, fluid.gas_sg, fluid.api, t) * rsb / max(_rs_at(pb, fluid.gas_sg, fluid.api, fluid.t_res), 1e-9), rsb))
    bob = standing_bo(rsb, fluid.gas_sg, fluid.oil_sg, t)
    bo_sat = standing_bo(rs, fluid.gas_sg, fluid.oil_sg, t)
    co = vasquez_beggs_co(rsb, t, fluid.gas_sg, fluid.api, p)
    bo = np.where(p >= pb, bob * np.exp(co * (pb - p)), bo_sat)
    z = z_hall_yarborough(p, t, fluid.gas_sg)
    bg = gas_fvf(p, t, z)
    mu_od = beggs_robinson_dead(fluid.api, t)
    mu_o = beggs_robinson_live(mu_od, rs)
    rho_o = (62.428 * fluid.oil_sg + 0.0136 * rs * fluid.gas_sg) / bo
    return {
        "pb": pb, "rs": rs, "bo": bo, "z": z, "bg": bg,
        "mu_o": mu_o, "mu_od": mu_od, "mu_g": lee_gas_viscosity(p, t, fluid.gas_sg, z),
        "rho_o": rho_o, "rho_g": gas_density(p, t, fluid.gas_sg, z),
        "rho_w": water_density(fluid.water_salinity) * np.ones_like(p),
        "mu_w": water_viscosity(t, fluid.water_salinity) * np.ones_like(p),
        "bw": 1.0 + 1.2e-4 * (t - 60) + 1.0e-6 * (t - 60) ** 2 - 3.33e-6 * p * 0 + 0 * p,
    }


def free_gas_fraction(fluid: Fluid, p, t, glr_total=None):
    """In-situ volumetric free-gas fraction at pump intake (no separation)."""
    pr = properties(fluid, p, t)
    gor = fluid.gor if glr_total is None else glr_total
    qo = 1.0 - fluid.wc
    qw = fluid.wc
    free_gas_scf = np.maximum(gor - pr["rs"], 0.0) * qo
    vg = free_gas_scf * pr["bg"] / 5.615  # rb per STB liquid
    vl = qo * pr["bo"] + qw * pr["bw"]
    return vg / (vg + vl)
