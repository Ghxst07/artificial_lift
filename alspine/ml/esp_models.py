"""ESP ML: window features over physics residuals; IsolationForest anomaly,
gradient-boosted fault classifier and 72 h failure-risk model (fused with a Weibull prior)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.metrics import classification_report, f1_score

from ..analysis.qc import qc_frame
from ..monitoring.esp_physics import expected
from ..physics.well import Well

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models"
FAULTS = ["normal", "pump_wear", "gas_lock", "overheating", "broken_shaft"]
FEATS = ["q_resid_mean", "q_resid_slope", "amps_resid_mean", "amps_cv_mean", "amps_cv_max", "q_cv_max",
         "t_motor_resid_mean", "t_motor_resid_slope", "vib_resid_mean", "vib_slope", "pin_over_pb_min",
         "frac_bep_mean", "motor_load_mean", "run_frac"]


def window_features(df: pd.DataFrame, exp: pd.DataFrame, win=12, step=3):
    """Rolling windows of `win` samples (hourly: 12 h; 2-hourly training: 24 h)."""
    rows, idx = [], []
    x = np.arange(win)
    for end in range(win, len(df) + 1, step):
        e = exp.iloc[end - win:end]
        d = df.iloc[end - win:end]
        run = e["running"].astype(float)
        f = {
            "q_resid_mean": e["q_resid"].mean(), "q_resid_slope": np.polyfit(x, e["q_resid"].fillna(e["q_resid"].mean()).fillna(0), 1)[0],
            "amps_resid_mean": e["amps_resid"].mean(), "amps_cv_mean": e["amps_cv"].mean(), "amps_cv_max": e["amps_cv"].max(),
            "q_cv_max": e["q_cv"].max(), "t_motor_resid_mean": e["t_motor_resid"].mean(),
            "t_motor_resid_slope": np.polyfit(x, e["t_motor_resid"].fillna(e["t_motor_resid"].mean()).fillna(0), 1)[0],
            "vib_resid_mean": e["vib_resid"].mean(), "vib_slope": np.polyfit(x, d["vibration"].fillna(d["vibration"].mean()).fillna(0), 1)[0],
            "pin_over_pb_min": e["pin_over_pb"].min(), "frac_bep_mean": e["frac_bep"].mean(),
            "motor_load_mean": e["motor_load"].mean(), "run_frac": run.mean(),
        }
        rows.append(f)
        idx.append(end - 1)
    return pd.DataFrame(rows, index=df.index[idx]).astype(float)


def _prep(df, well, design):
    clean, rep = qc_frame(df)
    return clean, expected(clean, well, design), rep


def build_training(win=12, step=2):
    meta = json.loads((ROOT / "data" / "train" / "esp_meta.json").read_text())
    ser = pd.read_csv(ROOT / "data" / "train" / "esp_series.csv", parse_dates=["timestamp"])
    X, y, ttf, groups = [], [], [], []
    for m in meta:
        w = Well.from_dict(m["well"])
        df = ser[ser.well == w.name].reset_index(drop=True)
        lab = df.pop("label")
        clean, exp, _ = _prep(df, w, m["design"])
        F = window_features(clean, exp, win, step)
        L = lab.loc[F.index]
        fail_idx = np.where(lab.to_numpy() == "failed")[0]
        t_fail = fail_idx[0] if len(fail_idx) else None
        hrs = 2.0
        ttf_h = np.array([(t_fail - i) * hrs if t_fail is not None and i <= t_fail else np.inf for i in F.index])
        keep = L.to_numpy() != "failed"
        X.append(F[keep])
        y.append(L[keep].to_numpy())
        ttf.append(ttf_h[keep])
        groups += [w.name] * int(keep.sum())
    return pd.concat(X), np.concatenate(y), np.concatenate(ttf), np.array(groups)


def train(verbose=True):
    X, y, ttf, g = build_training()
    Xf = X[FEATS].fillna(X[FEATS].median())
    wells = np.unique(g)
    test_w = wells[::6]   # hold out every 6th well (covers each scenario once)
    te = np.isin(g, test_w)
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, class_weight="balanced", random_state=0)
    clf.fit(Xf[~te], y[~te])
    pred = clf.predict(Xf[te])
    report = classification_report(y[te], pred, output_dict=True, zero_division=0)
    iso = IsolationForest(n_estimators=300, contamination=0.02, random_state=0).fit(Xf[(y == "normal") & ~te])
    risk_y = (ttf <= 72).astype(int)
    risk = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, class_weight="balanced", random_state=0)
    risk.fit(Xf[~te], risk_y[~te])
    risk_auc = None
    if risk_y[te].sum() > 0:
        from sklearn.metrics import roc_auc_score
        risk_auc = float(roc_auc_score(risk_y[te], risk.predict_proba(Xf[te])[:, 1]))
    MODELS.mkdir(exist_ok=True)
    joblib.dump({"clf": clf, "iso": iso, "risk": risk, "feats": FEATS, "medians": X[FEATS].median().to_dict(),
                 "base_rate": float(risk_y.mean())}, MODELS / "esp_models.joblib")
    metrics = {"holdout_wells": test_w.tolist(), "macro_f1": round(f1_score(y[te], pred, average="macro"), 3),
               "per_class": {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in report.items() if k in FAULTS},
               "risk_auc_72h": None if risk_auc is None else round(risk_auc, 3), "n_windows": int(len(y))}
    (MODELS / "esp_metrics.json").write_text(json.dumps(metrics, indent=1))
    if verbose:
        print(json.dumps(metrics, indent=1))
    return metrics


_CACHE = {}


def load():
    if "m" not in _CACHE:
        _CACHE["m"] = joblib.load(MODELS / "esp_models.joblib")
    return _CACHE["m"]


def weibull_prior_72h(age_days, mttf_yr=2.2, k=1.5):
    eta = mttf_yr * 365 / math.gamma(1 + 1 / k)
    t0, t1 = age_days, age_days + 3
    return 1 - math.exp(-((t1 / eta) ** k - (t0 / eta) ** k))


def predict(F: pd.DataFrame, age_days: float, n_mc=200, seed=0):
    """Fault class probabilities, anomaly score and P(failure within 72 h) with an interval.

    Monte Carlo over sensor/feature uncertainty (+-5% relative noise on features).
    """
    m = load()
    X = F[m["feats"]].fillna(pd.Series(m["medians"]))
    last = X.iloc[[-1]]
    proba = m["clf"].predict_proba(last)[0]
    classes = list(m["clf"].classes_)
    anom = float(-m["iso"].score_samples(last)[0])
    rng = np.random.default_rng(seed)
    pert = last.to_numpy() * (1 + rng.normal(0, 0.05, (n_mc, last.shape[1])))
    p_ml = m["risk"].predict_proba(pd.DataFrame(pert, columns=m["feats"]))[:, 1]
    prior = weibull_prior_72h(age_days)
    base = min(max(m["base_rate"], 1e-3), 0.999)
    lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
    fused = 1 / (1 + np.exp(-(lg(p_ml) + lg(prior) - lg(base))))
    return {
        "fault_proba": {c: round(float(p), 3) for c, p in zip(classes, proba)},
        "top_fault": classes[int(np.argmax(proba))],
        "anomaly_score": round(anom, 3),
        "p_fail_72h": round(float(np.median(fused)), 3),
        "p_fail_72h_interval": [round(float(np.percentile(fused, 5)), 3), round(float(np.percentile(fused, 95)), 3)],
        "weibull_prior_72h": round(prior, 4),
    }


if __name__ == "__main__":
    train()
