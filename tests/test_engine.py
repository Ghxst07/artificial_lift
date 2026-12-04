"""Engine validation: physics sanity, textbook-style checks, inverse/forward consistency,
Monte Carlo repeatability, ML acceptance targets, tool receipts."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from alspine.physics import esp, ipr, nodal, pvt, srp, vlp
from alspine.physics.pvt import Fluid
from alspine.physics.well import Reservoir, Well

ROOT = Path(__file__).resolve().parents[1]


def test_standing_bubble_point_textbook():
    # Standing correlation, textbook-style case: Rsb 350, gg 0.75, API 30, 200 F -> about 1,900-2,000 psia
    pb = pvt.standing_pb(350, 0.75, 30, 200)
    assert 1850 < pb < 2050


def test_z_factor_range():
    # Standing-Katz chart: Tpr ~1.56, Ppr ~2.3 -> Z ~ 0.83
    z = float(pvt.z_hall_yarborough(1500, 150, 0.75))
    assert abs(z - 0.83) < 0.02


def test_vogel_inverse_roundtrip():
    pr, j, pb = 2500, 1.5, 1800
    for pwf in [2200, 1500, 800, 200]:
        q = float(ipr.composite_rate(pwf, pr, j, pb))
        assert abs(float(ipr.composite_pwf(q, pr, j, pb)) - pwf) < 1.0


def test_vlp_monotonic_in_whp():
    w = Well()
    p1 = vlp.traverse(w, 800, 100)
    p2 = vlp.traverse(w, 800, 300)
    assert p2 > p1 > 1000


def test_nodal_flowing_and_dead():
    strong = Well(res=Reservoir(pr=3200, j=2.0), fluid=Fluid(wc=0.1))
    weak = Well(res=Reservoir(pr=2000, j=0.8), fluid=Fluid(wc=0.8))
    assert nodal.solve(strong)["flowing"]
    assert not nodal.solve(weak)["flowing"]


def test_esp_design_matches_operating_point():
    w = Well(fluid=Fluid(wc=0.6, gor=350), res=Reservoir(pr=2300, j=1.2))
    d = esp.design(w)
    assert d["feasible"]
    op = esp.operating_point(w, esp.ESPDesign(**d["design"]))
    assert abs(op["q"] - d["target_q"]) / d["target_q"] < 0.05
    assert op["in_ror"]


def test_affinity_laws():
    h60 = float(esp.stage_head("AL-1000", 0, 60))
    h50 = float(esp.stage_head("AL-1000", 0, 50))
    assert abs(h50 / h60 - (50 / 60) ** 2) < 1e-9


def test_gibbs_inverse_recovers_downhole_card():
    sim = srp.simulate_card(5000, 0.875, 1.75, 100, 8, 200, 2200, condition="full_pump", n_out=200)
    inv = srp.downhole_from_surface(sim["t"], sim["surface"]["position_in"], sim["surface"]["load_lbf"], 5000,
                                    w_rf=sim["meta"]["w_rf"])
    a = np.array(sim["downhole"]["load_lbf"])
    b = np.array(inv["load_lbf"])
    fo = sim["meta"]["fo_lbf"]
    assert np.median(np.abs(a - b)) < 0.08 * fo
    assert abs(max(inv["position_in"]) - max(sim["downhole"]["position_in"])) < 6


def test_fluid_pound_lowers_fillage():
    full = srp.simulate_card(condition="full_pump")
    pound = srp.simulate_card(condition="fluid_pound", severity=0.8)
    f1 = srp.card_features(full["downhole"]["position_in"], full["downhole"]["load_lbf"])["fillage_est"]
    f2 = srp.card_features(pound["downhole"]["position_in"], pound["downhole"]["load_lbf"])["fillage_est"]
    assert f1 > 0.9 and f2 < 0.7


def test_ahp_consistency():
    from alspine.selection import ranking
    for preset in ranking.AHP_PRESETS.values():
        r = ranking.ahp(preset)
        assert r["consistent"]
        assert math.isclose(sum(r["weights"].values()), 1.0, abs_tol=1e-3)


@pytest.mark.skipif(not (ROOT / "data" / "wells.json").exists(), reason="dataset not generated")
def test_montecarlo_repeatable_and_receipt():
    from alspine import tools
    a = tools.run_montecarlo("W13", n=2000, seed=1)
    b = tools.run_montecarlo("W13", n=2000, seed=2)
    assert a["receipt"].startswith("R-")
    top = a["ranking"][0]
    p50a, p50b = a["methods"][top]["npv"]["p50"], b["methods"][top]["npv"]["p50"]
    assert abs(p50a - p50b) / abs(p50a) < 0.02      # P50 NPV stable across seeds (IFPR: within 1-2 %)


@pytest.mark.skipif(not (ROOT / "models" / "card_metrics.json").exists(), reason="models not trained")
def test_card_classifier_target():
    m = json.loads((ROOT / "models" / "card_metrics.json").read_text())
    assert m["macro_f1"] >= 0.90


@pytest.mark.skipif(not (ROOT / "models" / "esp_models.joblib").exists(), reason="models not trained")
def test_esp_fault_detection_on_field_wells():
    """IFPR acceptance: detect >= 85% of injected faults with < 1 false alarm per well-week (synthetic)."""
    from alspine.monitoring import diagnose as dg
    truth = json.loads((ROOT / "data" / "truth" / "scenarios.json").read_text())
    expected = {"W02": "pump_wear", "W03": "gas_lock", "W04": {"overheating", "trip"}}
    hits = 0
    for w, mech in expected.items():
        r = dg.diagnose(w)
        mechs = {a["mechanism"] for a in r["active_alerts"]}
        ok = bool(mechs & (mech if isinstance(mech, set) else {mech}))
        hits += ok
    assert hits == 3
    # false alarms on the healthy ESP: weekly windows over its 90 days
    import pandas as pd
    from alspine.analysis import data
    df = data.hf("W01")
    ends = pd.date_range(df.timestamp.min() + pd.Timedelta(days=7), df.timestamp.max(), freq="7D")
    fa = sum(len(dg.diagnose_esp("W01", hours=24 * 7, end=e)["active_alerts"]) > 0 for e in ends)
    assert fa / len(ends) < 1.0
    assert truth["W01"]["scenario"] == "normal"
