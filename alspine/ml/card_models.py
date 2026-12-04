"""SRP dynamometer card classifier: downhole card from the surface card (Gibbs inverse),
shape descriptors + Fourier contour descriptors -> gradient boosting. Hybrid with rules
in monitoring.srp."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split

from ..physics import srp

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models"


def card_vector(t, pos, load, length_ft, rod_in):
    dh = srp.downhole_from_surface(t, pos, load, length_ft, rod_in=rod_in)
    p = np.asarray(dh["position_in"], float)
    l = np.asarray(dh["load_lbf"], float)
    ar, wr = srp.RODS[rod_in]
    w_rf = wr * length_ft * (1 - 0.128)
    pn = (p - p.min()) / max(np.ptp(p), 1e-6)
    ln = (l - l.min()) / max(np.ptp(l), 1e-6)
    idx = np.linspace(0, len(pn) - 1, 32).astype(int)
    z = pn + 1j * ln
    z = z - z.mean()
    c = np.fft.fft(z)
    fd = np.abs(c[1:11]) / max(np.abs(c[1]), 1e-9)
    f = srp.card_features(p, l)
    surf = np.asarray(load, float)
    extra = [l.min() / w_rf, l.max() / w_rf, np.ptp(l) / w_rf, surf.max() / w_rf, surf.min() / w_rf,
             np.ptp(p) / max(np.ptp(np.asarray(pos)), 1e-6)]
    scal = [f["area_ratio"], f["fillage_est"], f["load_rise_pos"], f["upstroke_mean"], f["downstroke_mean"]]
    return np.r_[ln[idx], pn[idx], fd, scal, extra], dh


def train(verbose=True):
    d = np.load(ROOT / "data" / "train" / "cards.npz")
    X = np.array([card_vector(t, p, l, m[0], float(m[1]))[0] for t, p, l, m in zip(d["t"], d["pos"], d["load"], d["meta"])])
    y = d["y"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
    clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06, random_state=0).fit(Xtr, ytr)
    pred = clf.predict(Xte)
    rep = classification_report(yte, pred, output_dict=True, zero_division=0)
    metrics = {"macro_f1": round(f1_score(yte, pred, average="macro"), 3),
               "recall": {k: round(v["recall"], 3) for k, v in rep.items() if k in srp.CARD_CLASSES},
               "n_train": int(len(ytr)), "n_test": int(len(yte)), "target_macro_f1": 0.90}
    MODELS.mkdir(exist_ok=True)
    joblib.dump(clf, MODELS / "card_clf.joblib")
    (MODELS / "card_metrics.json").write_text(json.dumps(metrics, indent=1))
    if verbose:
        print(json.dumps(metrics, indent=1))
    return metrics


_CACHE = {}


def classify(t, pos, load, length_ft, rod_in):
    if "clf" not in _CACHE:
        _CACHE["clf"] = joblib.load(MODELS / "card_clf.joblib")
    v, dh = card_vector(t, pos, load, length_ft, rod_in)
    clf = _CACHE["clf"]
    pr = clf.predict_proba(v[None, :])[0]
    order = np.argsort(pr)[::-1]
    return {"class": str(clf.classes_[order[0]]), "confidence": round(float(pr[order[0]]), 3),
            "top3": {str(clf.classes_[i]): round(float(pr[i]), 3) for i in order[:3]}}, dh


if __name__ == "__main__":
    train()
