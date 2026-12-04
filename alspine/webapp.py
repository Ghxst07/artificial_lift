"""Local web UI + JSON API (stand-in for the Tauri shell in the prototype).

    uvicorn alspine.webapp:app --port 8000      ->  http://localhost:8000
"""
from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import tools as T
from .analysis import data
from .monitoring import diagnose as diag

ROOT = Path(__file__).resolve().parents[1]
app = FastAPI(title="AL-Spine")
app.mount("/static", StaticFiles(directory=ROOT / "web"), name="static")

PUBLIC_TOOLS = {n: f for n, f in inspect.getmembers(T, inspect.isfunction)
                if f.__module__ == T.__name__ and not n.startswith("_")}


@app.get("/")
def index():
    return FileResponse(ROOT / "web" / "index.html")


@app.get("/api/wells")
def wells():
    return T.list_wells()


@app.get("/api/m1/{well}")
def module1(well: str):
    need = T.lift_need(well)
    scr = T.screen_lifts(well)
    mc = T.run_montecarlo(well, n=3000)
    out = {"well": T.get_well(well), "need": need, "screen": scr, "mc": mc, "derived": T.derive_missing(well)}
    if mc.get("ranking"):
        out["sens"] = T.sensitivity(well, mc["ranking"][0])
        out["design"] = T.design_lift(well, mc["ranking"][0])
    return out


@app.get("/api/m2/{well}")
def module2(well: str):
    rec = data.well_record(well)
    d = diag.diagnose(rec["name"])
    d = T._wrap("diagnose", {"well": well}, d)
    series = {}
    hf = data.hf(rec["name"])
    if hf is not None:
        tail = hf[hf.timestamp > hf.timestamp.max() - np.timedelta64(30, "D")]
        tags = {"esp": ["q_liquid", "amps", "t_motor", "p_intake", "vibration"], "gas_lift": ["p_casing", "q_liquid", "q_inj_mscf"],
                "pcp": ["q_liquid", "torque_ftlb", "p_intake"]}.get(rec["lift"], [])
        g = tail.set_index("timestamp")[tags].resample("4h").median()
        series = {"t": [str(t)[:16] for t in g.index], **{c: [None if np.isnan(v) else round(float(v), 3) for v in g[c]] for c in tags}}
    else:
        p = data.production()
        p = p[p.well == rec["name"]].tail(180)
        series = {"t": [str(t)[:10] for t in p.date], "q_oil": p.q_oil.round(1).tolist(), "wc": p.wc.round(3).tolist()}
    return {"well": T.get_well(well), "diag": d, "series": series}


_FLEET: dict = {}


@app.get("/api/fleet")
def fleet(refresh: bool = False):
    import time
    if refresh or not _FLEET or time.time() - _FLEET["at"] > 300:   # diagnosing every well takes ~20 s
        _FLEET.update(at=time.time(), data=T.fleet_risk())
    return _FLEET["data"]


@app.post("/api/tool/{name}")
def call_tool(name: str, args: dict = Body(default={})):
    f = PUBLIC_TOOLS.get(name)
    if not f:
        raise HTTPException(404, f"unknown tool {name}")
    return f(**args)


@app.get("/api/agent/backends")
def agent_backends():
    from . import agent as A
    return A.backends_info()


@app.post("/api/agent")
def agent(payload: dict = Body(...)):
    from . import agent as A
    return A.ask(payload["prompt"], resume=payload.get("session_id"), model=payload.get("model"),
                 backend=payload.get("backend") or "claude")
