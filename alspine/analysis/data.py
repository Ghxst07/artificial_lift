"""Data access layer: one place that reads the project data (synthetic or field)."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import pandas as pd

from ..physics.well import Well

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"


@lru_cache(maxsize=1)
def wells_raw() -> tuple:
    return tuple(json.loads((DATA / "wells.json").read_text()))


def well_record(name: str) -> dict:
    for r in wells_raw():
        if r["name"].upper() == name.upper():
            return json.loads(json.dumps(r))
    raise KeyError(f"unknown well {name!r}; known: {[r['name'] for r in wells_raw()]}")


def get_well(name: str, overrides: dict | None = None) -> Well:
    rec = well_record(name)
    for sec in ("fluid", "res", "comp", "econ"):
        rec[sec] = {k: v for k, v in rec.get(sec, {}).items() if k in _FIELDS[sec]}
    if overrides:
        for k, v in overrides.items():
            sec, _, key = k.partition(".")
            if key:
                rec[sec][key] = v
            else:
                rec[k] = v
    return Well.from_dict(rec)


def _fields():
    from dataclasses import fields
    from ..physics.pvt import Fluid
    from ..physics.well import Completion, Economics, Reservoir
    return {"fluid": {f.name for f in fields(Fluid)}, "res": {f.name for f in fields(Reservoir)},
            "comp": {f.name for f in fields(Completion)}, "econ": {f.name for f in fields(Economics)}}


_FIELDS = _fields()


def list_wells():
    return [{"well": r["name"], "lift": r["lift"], "x": r["x"], "y": r["y"], "tvd": round(r["comp"]["tvd"]),
             "derived_inputs": list(r.get("derived", {}))} for r in wells_raw()]


@lru_cache(maxsize=1)
def production() -> pd.DataFrame:
    return pd.read_csv(DATA / "production_daily.csv", parse_dates=["date"])


@lru_cache(maxsize=1)
def tests() -> pd.DataFrame:
    return pd.read_csv(DATA / "well_tests.csv", parse_dates=["date"])


@lru_cache(maxsize=16)
def hf(name: str) -> pd.DataFrame | None:
    lift = well_record(name)["lift"]
    prefix = {"esp": "esp", "gas_lift": "gl", "pcp": "pcp"}.get(lift)
    if not prefix:
        return None
    p = DATA / "hf" / f"{prefix}_{well_record(name)['name']}.csv"
    return pd.read_csv(p, parse_dates=["timestamp"]) if p.exists() else None


@lru_cache(maxsize=16)
def cards(name: str) -> list | None:
    p = DATA / "cards" / f"{well_record(name)['name']}.json"
    return json.loads(p.read_text()) if p.exists() else None


def clear_cache():
    for f in (wells_raw, production, tests, hf, cards):
        f.cache_clear()
