"""Build the synthetic demo dataset and ML training sets.

    python -m alspine.synthetic.generate            # everything (~3-4 min)
    python -m alspine.synthetic.generate --quick    # smaller training sets

Outputs under data/ (tools read these; data/truth/ holds labels for validation
only and is never exposed through the MCP tools).
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..physics import srp
from ..physics.well import Well
from . import field, streams

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"


def build_field(seed=7):
    rng = np.random.default_rng(seed)
    (DATA / "hf").mkdir(parents=True, exist_ok=True)
    (DATA / "cards").mkdir(parents=True, exist_ok=True)
    (DATA / "truth").mkdir(parents=True, exist_ok=True)
    wells_out, prods, tests, truth = [], [], [], {}
    for e in field.make_wells(seed):
        w: Well = e["well"]
        scen = e["scenario"]
        t0 = time.time()
        design = field.install_lift(w) if w.lift not in ("none",) else None
        daily = field.simulate_history(w, design, rng)
        tst = field.well_tests(daily, w, rng)
        prods.append(daily.drop(columns=["pr_true"]))
        tests.append(tst)
        truth[w.name] = {"scenario": scen, "pr_true_end": float(daily["pr_true"].iloc[-1])}
        rec = w.to_dict()
        rec["design"] = design
        rec["install_date"] = str(field.START.date())
        if w.name == "W13":
            rec["fluid"]["pb"] = None            # no lab PVT: engine derives it
        else:
            rec["fluid"]["pb"] = round(w.fluid.bubble_point(), 1)
        # current-state static data (what an engineer would have): last survey, last test
        last_static = tst[tst.test_type == "static_survey"].tail(1)
        if len(last_static):
            rec["res"]["pr"] = float(last_static["p_static"].iloc[0])
            rec["res"]["pr_date"] = str(last_static["date"].iloc[0].date())
        last_rate = tst[tst.test_type == "rate"].tail(1)
        if len(last_rate):
            rec["fluid"]["wc"] = float(last_rate["wc"].iloc[0])
        wells_out.append(rec)
        if w.lift == "esp":
            hf, lab = streams.esp_stream(w, design, daily, scen, rng)
            hf.to_csv(DATA / "hf" / f"esp_{w.name}.csv", index=False)
            pd.DataFrame({"timestamp": hf.timestamp, "label": lab}).to_csv(DATA / "truth" / f"esp_{w.name}.csv", index=False)
        elif w.lift == "srp":
            cards = streams.srp_cards(w, design, daily, scen, rng)
            (DATA / "truth" / f"cards_{w.name}.json").write_text(json.dumps([{"date": c["date"], "label": c.pop("label")} for c in cards]))
            (DATA / "cards" / f"{w.name}.json").write_text(json.dumps(cards))
        elif w.lift == "gas_lift":
            hf, lab = streams.gaslift_stream(w, design, daily, scen, rng)
            hf.to_csv(DATA / "hf" / f"gl_{w.name}.csv", index=False)
            pd.DataFrame({"timestamp": hf.timestamp, "label": lab}).to_csv(DATA / "truth" / f"gl_{w.name}.csv", index=False)
        elif w.lift == "pcp":
            hf, lab = streams.pcp_stream(w, design, daily, scen, rng)
            hf.to_csv(DATA / "hf" / f"pcp_{w.name}.csv", index=False)
            pd.DataFrame({"timestamp": hf.timestamp, "label": lab}).to_csv(DATA / "truth" / f"pcp_{w.name}.csv", index=False)
        print(f"  {w.name:4s} {w.lift:9s} {scen:22s} {time.time() - t0:5.1f}s", flush=True)
    (DATA / "wells.json").write_text(json.dumps(wells_out, indent=1, default=float))
    pd.concat(prods).to_csv(DATA / "production_daily.csv", index=False)
    pd.concat(tests).to_csv(DATA / "well_tests.csv", index=False)
    (DATA / "truth" / "scenarios.json").write_text(json.dumps(truth, indent=1))


def build_card_training(n_per_class=120, seed=11):
    rng = np.random.default_rng(seed)
    X_t, X_pos, X_load, meta, y = [], [], [], [], []
    for cls in srp.CARD_CLASSES:
        for _ in range(n_per_class):
            L = rng.uniform(3000, 8000)
            rod = 0.75 if L < 4000 else (0.875 if L < 6000 else 1.0)
            plunger = float(rng.choice([1.25, 1.5, 1.75, 2.0, 2.25]))
            stroke = float(rng.choice([64, 86, 100, 120, 144, 168]))
            spm = rng.uniform(5, 11)
            p_dis = 150 + 0.40 * L
            p_int = rng.uniform(80, 0.35 * p_dis)
            sev = rng.uniform(0.15, 1.0)
            gvf = rng.uniform(0, 0.06) if cls == "full_pump" else rng.uniform(0, 0.05)
            sim = srp.simulate_card(L, rod, plunger, stroke, spm, p_int, p_dis, gvf=gvf, condition=cls,
                                    severity=sev, n_out=100, seed=int(rng.integers(1e9)))
            X_t.append(sim["t"])
            X_pos.append(sim["surface"]["position_in"])
            X_load.append(sim["surface"]["load_lbf"])
            meta.append([L, rod, plunger, stroke, spm])
            y.append(cls)
    out = DATA / "train"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "cards.npz", t=np.array(X_t), pos=np.array(X_pos), load=np.array(X_load),
                        meta=np.array(meta), y=np.array(y))


def build_esp_training(n_wells=30, days=45, seed=21):
    rng = np.random.default_rng(seed)
    base = [e for e in field.make_wells(seed=7) if e["well"].lift == "esp"]
    scens = ["normal", "pump_wear", "gas_lock", "overheating", "broken_shaft"]
    frames, metas = [], []
    for i in range(n_wells):
        w = copy.deepcopy(base[i % len(base)]["well"])
        w.name = f"T{i:02d}"
        w.res.pr *= rng.uniform(0.9, 1.1)
        w.res.j *= rng.uniform(0.8, 1.2)
        w.fluid.gor *= rng.uniform(0.8, 1.4)
        w.fluid.wc = float(np.clip(w.fluid.wc + rng.normal(0, 0.1), 0.05, 0.8))
        design = field.install_lift(w)
        daily = field.simulate_history(w, design, rng, n_days=days + 5)
        scen = scens[i % len(scens)]
        hf, lab = streams.esp_stream(w, design, daily, scen, rng, days=days, step_h=2.0,
                                     onset_frac=rng.uniform(0.3, 0.7) if scen != "normal" else None)
        hf["label"] = lab.values
        frames.append(hf)
        metas.append({"well": w.to_dict(), "design": design, "scenario": scen})
        print(f"  ESP train {w.name} {scen}", flush=True)
    out = DATA / "train"
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(frames).to_csv(out / "esp_series.csv", index=False)
    (out / "esp_meta.json").write_text(json.dumps(metas, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", choices=["field", "cards", "esp"], default=None)
    a = ap.parse_args()
    t = time.time()
    if a.only in (None, "field"):
        print("field + production + streams ...")
        build_field()
    if a.only in (None, "cards"):
        print("card training set ...")
        build_card_training(n_per_class=40 if a.quick else 120)
    if a.only in (None, "esp"):
        print("ESP training series ...")
        build_esp_training(n_wells=10 if a.quick else 30)
    print(f"done in {time.time() - t:.0f}s -> {DATA}")


if __name__ == "__main__":
    main()
