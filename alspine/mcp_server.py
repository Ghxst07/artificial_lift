"""AL-Spine MCP server (stdio). Exposes the physics engine, analytics and ML as tools.

Run:  python -m alspine.mcp_server
Used by the headless Claude Code agent (alspine/agent.py) via .mcp.json.
"""
from __future__ import annotations

import functools
import json
import traceback

try:  # MCP Python SDK 2.x
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:  # SDK 1.x
    from mcp.server.fastmcp import FastMCP as _Server

from . import tools as T

INSTRUCTIONS = """AL-Spine engineering engine for artificial lift (selection, design, monitoring).
Every numeric result comes with a receipt ID (R-xxxxxx). Quote numbers only from tool
outputs and cite their receipt IDs. Data is synthetic (physics-generated with noise) unless stated."""

mcp = _Server("alspine", instructions=INSTRUCTIONS)


def tool(fn):
    """Register an engine function as an MCP tool; convert exceptions to an error payload."""
    @functools.wraps(fn)
    def wrapper(*a, **kw):
        try:
            return json.loads(json.dumps(fn(*a, **kw), default=str))
        except Exception as e:  # report, don't crash the server
            return {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-800:]}
    return mcp.tool()(wrapper)


# ---------------------------------------------------------------- data and context
@tool
def list_wells() -> dict:
    """List wells in the field with lift type, location (m), depth and which inputs are derived."""
    return T.list_wells()


@tool
def get_well(well: str) -> dict:
    """Static data for a well: reservoir, PVT, completion, installed lift design, derived-input tags."""
    return T.get_well(well)


@tool
def data_quality(well: str) -> dict:
    """QC report for a well's sensor data: spikes, frozen values, gaps, range violations, coverage and a quality score."""
    return T.data_quality(well)


@tool
def derive_missing(well: str) -> dict:
    """List inputs that are measured vs derived (with derivation method and confidence): pb, Pr, PI, WC, GOR, survey, temperature."""
    return T.derive_missing(well)


@tool
def pvt(well: str, pressure_psia: float, temperature_f: float | None = None) -> dict:
    """Black-oil PVT at a pressure/temperature: Rs, Bo, Z, Bg, viscosities, densities, free-gas fraction."""
    return T.pvt_at(well, pressure_psia, temperature_f)


# ---------------------------------------------------------------- Module 1: selection and design
@tool
def run_nodal(well: str, whp: float | None = None, wc: float | None = None, pr: float | None = None, j: float | None = None) -> dict:
    """Natural-flow nodal analysis (composite Vogel IPR vs Beggs-Brill VLP, Brent root). Optional what-if overrides."""
    return T.run_nodal(well, whp, wc, pr, j)


@tool
def lift_need(well: str) -> dict:
    """Does the well need lift? Natural operating point, target pwf/rate and incremental potential."""
    return T.lift_need(well)


@tool
def screen_lifts(well: str, gas_available: bool = True) -> dict:
    """Screen the six lift methods (SRP, gas lift, PCP, plunger, ESP, hydraulic) on hard limits and designer feasibility."""
    return T.screen_lifts(well, gas_available)


@tool
def design_lift(well: str, method: str, target_rate: float | None = None, target_pwf: float | None = None) -> dict:
    """Optimised design for one method: esp | srp | gas_lift | pcp | plunger | hydraulic. Returns design sheet and checks."""
    return T.design_lift(well, method, target_rate, target_pwf)


@tool
def run_montecarlo(well: str, n: int = 5000, preset: str = "onshore", seed: int = 42) -> dict:
    """Monte Carlo (LHS) economics for all feasible lifts: P10/P50/P90 rate and NPV, P(NPV>hurdle), rank stability, decision."""
    return T.run_montecarlo(well, n, preset, seed)


@tool
def rank_lifts(well: str, preset: str = "onshore", weights: dict | None = None) -> dict:
    """AHP + TOPSIS ranking. preset: onshore|offshore. Optional criteria weights override
    (p50_rate, p50_npv, p_success, energy_kwh_bbl, run_life_yr, operability, service)."""
    return T.rank_lifts(well, preset, weights)


@tool
def sensitivity(well: str, method: str | None = None) -> dict:
    """Tornado (P10/P90 one-at-a-time) and Sobol indices (S1, ST) of NPV for a lift method (default: top-ranked)."""
    return T.sensitivity(well, method)


@tool
def decision_flip(well: str) -> dict:
    """Smallest single-input change that would change the recommended lift."""
    return T.decision_flip(well)


@tool
def compare_lifts(well: str, method_a: str, method_b: str, wc: float | None = None, oil_price: float | None = None,
                  pr: float | None = None) -> dict:
    """Compare two lift methods under optional what-if conditions, e.g. compare(gas_lift, esp, wc=0.6)."""
    return T.compare_lifts(well, method_a, method_b, wc, oil_price, pr)


@tool
def what_if_esp(well: str, frequency: float | None = None, stages: int | None = None, wear: float | None = None,
                whp: float | None = None, pr: float | None = None, wc: float | None = None, setting_md: float | None = None) -> dict:
    """ESP what-if (set_frequency, move_pump, change stages, wear, WHP, Pr, WC). Refuses constraint violations
    and returns the nearest feasible alternative. Advisory only."""
    return T.what_if_esp(well, frequency, stages, wear, whp, pr, wc, setting_md)


@tool
def what_if_srp(well: str, spm: float | None = None, stroke_in: float | None = None, plunger_in: float | None = None) -> dict:
    """SRP what-if: new SPM/stroke/plunger -> fillage, rate, loads, Goodman ratio, torque, predicted card."""
    return T.what_if_srp(well, spm, stroke_in, plunger_in)


@tool
def gas_lift_allocation(total_gas_mscf: float, wells: list[str] | None = None) -> dict:
    """Allocate limited compressor gas across gas-lift wells to maximise oil (SLSQP, equal-slope)."""
    return T.gas_lift_allocation(total_gas_mscf, wells)


# ---------------------------------------------------------------- Module 2: risk and performance
@tool
def diagnose(well: str, hours: int | None = None, end: str | None = None) -> dict:
    """Diagnose the installed lift: QC, physics residuals, rules + ML, fused alerts with evidence and actions, KPIs, hazards."""
    return T.diagnose_well(well, hours, end)


@tool
def classify_card(well: str, date: str | None = None) -> dict:
    """SRP dynamometer card: downhole card from the surface card (Gibbs inverse), ML class + rule hits, shape features."""
    return T.classify_card(well, date)


@tool
def trend_analysis(well: str, tag: str, days: int = 60) -> dict:
    """Trend of a tag (sensor e.g. q_liquid, amps, t_motor, p_intake, vibration, p_casing, torque_ftlb; or daily q_oil, wc, gor):
    Theil-Sen slope, Mann-Kendall significance, change point, EWMA."""
    return T.trend_analysis(well, tag, days)


@tool
def decline_forecast(well: str, days: int = 365) -> dict:
    """Arps hyperbolic decline fit of oil rate with a bootstrap P10/P50/P90 forecast."""
    return T.decline_forecast(well, days)


@tool
def offset_analysis(well: str, k: int = 4, same_lift: bool = False) -> dict:
    """Benchmark a well against its k nearest offset wells (PI per ft, decline, WC rise, uptime, GOR) and flag outliers."""
    return T.offset_analysis(well, k, same_lift)


@tool
def failure_risk(well: str) -> dict:
    """Probability of failure within 72 h (Weibull prior fused with ML) with an uncertainty interval."""
    return T.failure_risk(well)


@tool
def fleet_risk() -> dict:
    """Diagnose every well; rank by oil at risk (oil rate x top alert score), with P(fail 72h) where available."""
    return T.fleet_risk()


@tool
def get_alerts() -> dict:
    """Active, de-duplicated alerts stored by previous diagnoses."""
    return T.get_alerts()


@tool
def get_receipt(receipt_id: str) -> dict:
    """Look up a receipt: tool, inputs, method and outputs behind a number."""
    return T.get_receipt(receipt_id)


@tool
def make_report(well: str, kind: str = "auto") -> dict:
    """Write a design (Module 1) or failure (Module 2) markdown report under reports/. kind: auto|design|failure."""
    return T.make_report(well, kind)


def main():
    mcp.run()


if __name__ == "__main__":
    main()
