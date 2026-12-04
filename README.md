# AL-Spine prototype

A working prototype of the **AL-Spine** artificial-lift platform described in the Initial Feasibility Project Report:

- **Module 1, Selection & Design.** Does the well need lift? Which of the six methods (SRP, gas lift, PCP, plunger, ESP, hydraulic jet/piston) fits best? What is the design, and how sure are we?
- **Module 2, Risk & Performance.** What is wrong with an installed lift, how risky is it, and what should be done?

It has three parts:

1. A physics, analytics and ML **engine** in Python (`alspine/`).
2. The engine exposed as an **MCP server** with 27 tools (`alspine/mcp_server.py`).
3. A **headless Claude Code agent** that answers engineering questions by calling those tools (`alspine/agent.py`).

A local web UI (`alspine/webapp.py` + `web/index.html`) puts it all on one screen.

All field data is **synthetic**. It is generated from differential equations and correlations, then has realistic sensor noise added. Ground truth is kept in `data/truth/` and is never exposed to the tools or the agent.

```
           ┌──────────────── web UI (FastAPI + vanilla JS/SVG) ────────────────┐
 question ─►  /api/agent ──► claude -p (headless) ──stdio MCP──► alspine.mcp_server
           │  /api/m1, /api/m2, /api/fleet ───────────────┐            │
           └──────────────────────────────────────────────▼────────────▼──────┘
                                                 alspine.tools  (every result → receipt R-xxxxxx)
             physics ── selection ── analysis ── monitoring ── ml ── receipts (SQLite)
                 ▲
     synthetic generator (ODEs + correlations + noise) → data/
```

## Screenshots

| Module 1 (W13 candidate) | Module 2 (W10 gas lift) | Module 2 (W06 rod pump) |
|---|---|---|
| ![](docs/m1.png) | ![](docs/m2gl.png) | ![](docs/m2srp.png) |

## Quick start

```bash
pip install -r requirements.txt

# 1. data + models (already committed; regenerate any time, ~3-5 min)
python -m alspine.synthetic.generate          # --quick for smaller training sets
python -m alspine.ml.card_models              # dyno-card classifier
python -m alspine.ml.esp_models               # ESP fault / anomaly / 72 h risk models

# 2. tests
pytest -q tests/test_engine.py                # 13 validation tests
python tests/mcp_smoke.py                     # starts the MCP server over stdio and calls tools

# 3. agent (needs the `claude` CLI logged in)
python -m alspine.agent "Does W13 need artificial lift, and which method do you recommend?"
python -m alspine.agent --model sonnet "What is wrong with W04 and what should we do?"
python -m alspine.agent --resume <session_id> "and at 60% water cut?"
python -m alspine.agent --show-command "..."  # print the exact claude command line

# 4. web UI
uvicorn alspine.webapp:app --port 8000        # http://localhost:8000
```

The MCP server can also be used from any MCP client, including interactive Claude Code in this folder, through `.mcp.json`:
`{"mcpServers": {"alspine": {"command": "python", "args": ["-m", "alspine.mcp_server"]}}}`.

## Agent

`alspine/agent.py` runs Claude Code headless with this command line:

```
claude -p <prompt> --mcp-config .mcp.json --strict-mcp-config --allowedTools mcp__alspine --tools "" \
       --append-system-prompt <agent/system_prompt.md> --output-format stream-json --verbose [--resume id] [--model m]
```

Built-in tools are switched off, so the agent can only reach the AL-Spine tools. It returns the answer, the tool calls it made, the receipts it cited, the session id (so follow-up questions keep context) and the cost.

The rules in `agent/system_prompt.md` say:
- every number must come from a tool output, with its receipt ID;
- derived inputs must be listed;
- answers are advisory only, and setpoints are never changed;
- infeasible what-ifs are refused, and the nearest feasible option is offered.

> If the CLI's default model reports *out of usage credits*, pass `--model sonnet` or `--model haiku`. You can also choose the model from the dropdown in the web UI.

## MCP tools (27)

| Group | Tools |
|---|---|
| Data & context | `list_wells`, `get_well`, `data_quality`, `derive_missing`, `pvt` |
| Module 1 | `run_nodal`, `lift_need`, `screen_lifts`, `design_lift`, `run_montecarlo`, `rank_lifts`, `sensitivity`, `decision_flip`, `compare_lifts` |
| What-if | `what_if_esp`, `what_if_srp`, `gas_lift_allocation` |
| Module 2 | `diagnose`, `classify_card`, `trend_analysis`, `decline_forecast`, `offset_analysis`, `failure_risk`, `fleet_risk`, `get_alerts` |
| Audit | `get_receipt`, `make_report` |

Every result is logged to `data/audit.sqlite` as a receipt holding the tool, inputs, method and outputs, so any number can be traced back with `get_receipt`.

## What is inside

**Physics** (`alspine/physics/`)
- Black-oil PVT: Standing for pb, Rs and Bo; Vasquez-Beggs; Beggs-Robinson; Hall-Yarborough Z; McCain water.
- Composite PI/Vogel IPR.
- Beggs-Brill VLP using an RK2 traverse, plus a VLP interpolation cache.
- Nodal solution with a Brent root.
- ESP:
  - catalogue with affinity laws, recommended operating range (ROR) and gas limits;
  - stage, motor and frequency optimiser;
  - operating point coupled to the IPR.
- SRP:
  - damped wave-equation (Gibbs) forward simulator with a compressible pump-chamber and valve model;
  - eight card conditions;
  - Gibbs Fourier inverse to get the downhole card;
  - API RP 11L-style designer with a Modified Goodman check.
- Gas lift:
  - injection depth and unloading valve spacing;
  - Thornhill-Craver valve flow;
  - performance curve, economic optimum and SLSQP gas allocation.
- PCP, plunger (Foss & Gaul), and hydraulic jet (Cunningham) and piston designers.

**Selection** (`alspine/selection/`)
- Hard-limit screening plus designer feasibility.
- Vectorised NPV.
- AHP weights (with a consistency check) and TOPSIS.
- Latin-hypercube Monte Carlo with Iman-Conover correlation; derived inputs get wider distributions.
- P(NPV > hurdle), rank stability, tornado, Sobol (S1/ST) and a decision-flip search.

**Synthetic data** (`alspine/synthetic/`), 12 producing wells plus 1 candidate over 700 days
- Tank material balance ODE (`solve_ivp`) with aquifer support.
- Water-cut S-curve and GOR rise below pb.
- Hourly ESP streams with physically injected faults: pump wear, gas lock, overheating/trip, broken shaft.
- Daily SRP dyno cards from the wave-equation simulator.
- Gas-lift annulus ODE with valve hysteresis, which produces heading.
- PCP elastomer wear.
- Noise: Gaussian noise, spikes, gaps and frozen sensors.

**Analysis** (`alspine/analysis/`)
- QC: Hampel spikes, frozen sensors, range checks, Kalman gap fill.
- Trend: Theil-Sen slope, Mann-Kendall, CUSUM change point, EWMA.
- Arps decline with a bootstrap forecast.
- Offset (nearest-well) benchmarking with IDW estimates.
- Missing-input derivation with confidence tags.

**Monitoring & ML** (`alspine/monitoring/`, `alspine/ml/`)
- ESP:
  - physics residuals (expected vs measured flow, amps and motor temperature);
  - IsolationForest anomaly score;
  - gradient-boosting fault classifier;
  - 72 h failure risk fused with a Weibull prior, with a Monte Carlo interval.
- SRP: card classifier on downhole-card shape and Fourier features, fused with rules and a fluid-level check.
- Gas lift: spectral heading detection and under/over-injection checks.
- PCP: wear detection.
- Alerts: score = severity × confidence × data coverage. Alerts are de-duplicated and ranked fleet-wide by oil at risk.

## Validation (on the synthetic field)

| Check | Result |
|---|---|
| Textbook PVT, Z-factor, Vogel round trip, VLP/nodal sanity | pass (`tests/test_engine.py`) |
| ESP design vs simulated operating point | within 5 %, in ROR |
| Gibbs inverse vs simulated downhole card | median load error < 8 % of Fo |
| Monte Carlo repeatability (P50 NPV across seeds) | < 2 % |
| Dyno-card classifier, 8 classes, macro F1 | **0.946** (target ≥ 0.90) |
| ESP fault classifier, held-out wells, macro F1 | **0.882** |
| Injected faults detected on field wells | W02 pump wear, W03 gas lock, W04 overheating→trip, W06 fluid pound, W07 TV leak, W08 gas interference, W10 heading, W11 elastomer wear; healthy W01/W05/W09 clear |
| Candidate W13 (Module 1) | does not flow naturally → ESP, ranked first in ~90 % of Monte Carlo samples |

## Limitations

- All data is synthetic and the equipment catalogues are generic, so this demonstrates the method, not field-calibrated numbers.
- Correlations are standard textbook forms, without tuning to lab PVT or well tests beyond the synthetic ones.
- The ML models are trained on simulator output. Real deployment needs retraining on labelled field data.
- The web UI is a local stand-in for the planned desktop shell. The agent is advisory only and never writes setpoints.
