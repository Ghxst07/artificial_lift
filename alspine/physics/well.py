"""Well, reservoir and completion description shared by all engine modules."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np

from .pvt import Fluid


@dataclass
class Reservoir:
    pr: float = 2800.0      # reservoir pressure, psia
    j: float = 1.6          # productivity index above pb, STB/d/psi
    k_md: float = 60.0
    h_ft: float = 40.0
    drive: str = "solution_gas"
    sand_ppm: float = 20.0
    h2s_pct: float = 0.0
    co2_pct: float = 1.0


@dataclass
class Completion:
    md: float = 7000.0          # measured depth to mid-perforation, ft
    tvd: float = 6800.0         # true vertical depth to mid-perforation, ft
    kickoff_md: float = 2500.0  # J-profile kick-off, ft (md == tvd if no deviation)
    tubing_id: float = 2.441    # in (2-7/8")
    casing_id: float = 6.094    # in (7")
    roughness: float = 0.0006   # in
    whp: float = 150.0          # flowing wellhead pressure, psia
    max_dls: float = 3.0        # deg/100 ft, used for SRP/PCP screening
    offshore: bool = False

    @property
    def max_inclination(self) -> float:
        """Tangent inclination (deg from vertical) implied by a J profile."""
        if self.md <= self.tvd + 1:
            return 0.0
        build = self.md - self.kickoff_md
        vert = self.tvd - self.kickoff_md
        if build <= 0 or vert <= 0:
            return 0.0
        return float(np.degrees(np.arccos(np.clip(vert / build, -1, 1))))

    def survey(self, n: int = 200):
        """(md, inclination_deg_from_vertical, tvd) arrays, J profile."""
        md = np.linspace(0, self.md, n)
        inc_max = self.max_inclination
        inc = np.where(md <= self.kickoff_md, 0.0, inc_max)
        dmd = np.diff(md, prepend=0)
        tvd = np.cumsum(dmd * np.cos(np.radians(inc)))
        tvd *= self.tvd / max(tvd[-1], 1)
        return md, inc, tvd

    def tvd_at(self, md):
        m, _, t = self.survey()
        return np.interp(md, m, t)

    def inc_at(self, md):
        m, i, _ = self.survey()
        return np.interp(md, m, i)


@dataclass
class Economics:
    oil_price: float = 75.0        # $/bbl
    royalty: float = 0.20          # fraction of revenue (Indian royalty + cess, simplified)
    opex_var: float = 9.0          # $/bbl oil lifting cost
    water_cost: float = 1.2        # $/bbl water handled
    power_cost: float = 0.10       # $/kWh
    discount: float = 0.10         # annual
    hurdle_npv: float = 0.0        # $; "success" = NPV > hurdle
    years: int = 5
    rig_cost: float = 150_000.0    # $ per workover
    decline: float = 0.18          # annual exponential decline of incremental rate


@dataclass
class Well:
    name: str = "W01"
    fluid: Fluid = field(default_factory=Fluid)
    res: Reservoir = field(default_factory=Reservoir)
    comp: Completion = field(default_factory=Completion)
    econ: Economics = field(default_factory=Economics)
    lift: str = "none"              # installed lift type
    x: float = 0.0                  # surface location, m (for offset analysis)
    y: float = 0.0
    derived: dict = field(default_factory=dict)  # input -> {"method":..., "confidence":...}

    def to_dict(self):
        d = asdict(self)
        d["fluid"]["pb"] = self.fluid.bubble_point()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Well":
        d = dict(d)
        return cls(
            name=d.get("name", "W"),
            fluid=Fluid(**d.get("fluid", {})),
            res=Reservoir(**d.get("res", {})),
            comp=Completion(**d.get("comp", {})),
            econ=Economics(**d.get("econ", {})),
            lift=d.get("lift", "none"),
            x=d.get("x", 0.0), y=d.get("y", 0.0),
            derived=d.get("derived", {}),
        )

    def temperature(self, md):
        """Linear geothermal gradient between surface and reservoir (TVD based)."""
        tvd = self.comp.tvd_at(md)
        return self.fluid.t_surf + (self.fluid.t_res - self.fluid.t_surf) * tvd / self.comp.tvd
