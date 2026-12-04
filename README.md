# AL-Spine prototype

A working prototype of the **AL-Spine** artificial-lift platform described in the Initial Feasibility Project Report:

- **Module 1, Selection & Design.** Does the well need lift? Which of the six methods (SRP, gas lift, PCP, plunger, ESP, hydraulic jet/piston) fits best? What is the design, and how sure are we?
- **Module 2, Risk & Performance.** What is wrong with an installed lift, how risky is it, and what should be done?

It has three parts:

1. A physics, analytics and ML **engine** in Python (`alspine/`).
2. The engine exposed as an **MCP server** with 27 tools (`alspine/mcp_server.py`).
3. A **headless agent** that answers engineering questions by calling those tools (`alspine/agent.py`). It can run on Claude Code, the Gemini CLI or the Antigravity CLI.

A local web UI (`alspine/webapp.py` + `web/index.html`) puts it all on one screen.

All field data is **synthetic**. It is generated from differential equations and correlations, then has realistic sensor noise added. Ground truth is kept in `data/truth/` and is never exposed to the tools or the agent.

```
           ┌──────────────── web UI (FastAPI + vanilla JS/SVG) ────────────────┐
 question ─►  /api/agent ──► claude | gemini | agy -p ──stdio MCP──► alspine.mcp_server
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

# 3. agent (needs the chosen CLI installed and signed in; see Agent backends)
python -m alspine.agent "Does W13 need artificial lift, and which method do you recommend?"
python -m alspine.agent --model sonnet "What is wrong with W04 and what should we do?"
python -m alspine.agent --resume <session_id> "and at 60% water cut?"
python -m alspine.agent --show-command "..."  # print the exact claude command line

# 4. web UI
uvicorn alspine.webapp:app --port 8000        # http://localhost:8000
```

The MCP server can also be used from any MCP client, including interactive Claude Code in this folder, through `.mcp.json`:
`{"mcpServers": {"alspine": {"command": "python", "args": ["-m", "alspine.mcp_server"]}}}`.

## Agent backends: Claude Code, Gemini CLI, Antigravity CLI

`alspine/agent.py` drives any of three headless coding-agent CLIs against the **same MCP server and the same rules** (`agent/system_prompt.md`). Every backend returns the same result: answer, tool calls, session id, usage or cost, receipts cited, and error. The web UI has a backend picker.

```bash
python -m alspine.agent "Does W13 need artificial lift?"                          # Claude Code (default)
python -m alspine.agent --backend gemini "What is wrong with W04?"                 # Gemini CLI
python -m alspine.agent --backend antigravity --model <id> "Rank the fleet by risk" # Antigravity CLI (agy)
python -m alspine.agent --backend gemini --resume <session_id> "and at 70% WC?"
python -m alspine.agent --backend gemini --show-command "..."                       # print the exact command
ALSPINE_AGENT=gemini python -m alspine.agent "..."                                  # default backend via env
```

| | Claude Code | Gemini CLI | Antigravity CLI |
|---|---|---|---|
| Install | `npm i -g @anthropic-ai/claude-code` | `npm i -g @google/gemini-cli` | Antigravity CLI (`agy`), see Google's docs |
| Sign-in | `claude` login | `GEMINI_API_KEY` or `gemini` login | run `agy` once interactively |
| MCP config | `.mcp.json` via `--mcp-config --strict-mcp-config` | `.gemini/settings.json` + `--allowed-mcp-server-names alspine` | `.agents/mcp_config.json` (or `agy mcp add`) |
| Built-in tools | off (`--tools ""`, `--allowedTools mcp__alspine`) | off (`"tools": {"core": []}`) | cannot be switched off: shell runs `--sandbox`, and the rules restrict it to AL-Spine tools |
| Approvals | only AL-Spine tools allowed | `--approval-mode yolo` (only AL-Spine tools exist) | `--dangerously-skip-permissions` |
| Rules | `--append-system-prompt` | prepended to the first turn | prepended to the first turn |
| Output | `--output-format stream-json` | `-o stream-json` (`init`, `message`, `tool_use`, `result`) | `--output-format stream-json` (`step_update`, `result`) |
| Follow-up | `--resume <session_id>` | `--resume <session_id>` | `--conversation <conversation_id>` |
| Binary override | `CLAUDE_BIN` | `GEMINI_BIN` | `AGY_BIN` |

Older `agy` builds print nothing when stdout is not a terminal. The runner detects an empty run and retries under a pseudo-terminal.

`tests/test_agent_backends.py` checks the command lines and stream parsing for all three backends, using stand-in CLIs in `tests/fake_cli/` that emit each tool's stream-json events.

The rules say:
- every number must come from a tool output, with its receipt ID;
- derived inputs must be listed;
- answers are advisory only, and setpoints are never changed;
- infeasible what-ifs are refused, and the nearest feasible option is offered.

> If Claude Code's default model reports *out of usage credits*, pass `--model sonnet` or `--model haiku`.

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
