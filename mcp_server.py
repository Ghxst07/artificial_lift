import sys
from pathlib import Path
from fastmcp import FastMCP

# Ensure the repo root is in Python's import path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from alspine import tools

mcp = FastMCP("ArtificialLiftServer")

# List of all high-level engineering tools in alspine/tools.py
EXPOSED_TOOLS = [
    tools.list_wells,
    tools.get_well,
    tools.data_quality,
    tools.derive_missing,
    tools.pvt_at,
    tools.run_nodal,
    tools.lift_need,
    tools.screen_lifts,
    tools.design_lift,
    tools.run_montecarlo,
    tools.rank_lifts,
    tools.sensitivity,
    tools.decision_flip,
    tools.compare_lifts,
    tools.what_if_esp,
    tools.what_if_srp,
    tools.gas_lift_allocation,
    tools.diagnose_well,
    tools.classify_card,
    tools.trend_analysis,
    tools.decline_forecast,
    tools.offset_analysis,
    tools.failure_risk,
    tools.fleet_risk,
    tools.get_alerts,
    tools.get_receipt,
    tools.make_report,
]

for fn in EXPOSED_TOOLS:
    mcp.tool()(fn)

if __name__ == "__main__":
    mcp.run()
