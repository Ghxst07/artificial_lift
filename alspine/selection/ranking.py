"""AHP weights and TOPSIS ranking."""
from __future__ import annotations

import numpy as np

CRITERIA = ["p50_rate", "p50_npv", "p_success", "energy_kwh_bbl", "run_life_yr", "operability", "service"]
BENEFIT = np.array([1, 1, 1, 0, 1, 1, 1], bool)
RI = {1: 0, 2: 0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45}

# Saaty pairwise matrices (row criterion vs column criterion)
AHP_PRESETS = {
    "onshore": [
        [1,   1/2, 1/2, 3,   2,   3,   4],
        [2,   1,   1,   4,   3,   4,   5],
        [2,   1,   1,   4,   3,   4,   5],
        [1/3, 1/4, 1/4, 1,   1/2, 1,   2],
        [1/2, 1/3, 1/3, 2,   1,   2,   3],
        [1/3, 1/4, 1/4, 1,   1/2, 1,   2],
        [1/4, 1/5, 1/5, 1/2, 1/3, 1/2, 1],
    ],
    "offshore": [
        [1,   1/2, 1/2, 3,   1/2, 1,   2],
        [2,   1,   1,   4,   1,   2,   3],
        [2,   1,   1,   4,   1,   2,   3],
        [1/3, 1/4, 1/4, 1,   1/4, 1/3, 1/2],
        [2,   1,   1,   4,   1,   2,   3],
        [1,   1/2, 1/2, 3,   1/2, 1,   2],
        [1/2, 1/3, 1/3, 2,   1/3, 1/2, 1],
    ],
}


def ahp(matrix):
    a = np.asarray(matrix, float)
    vals, vecs = np.linalg.eig(a)
    k = int(np.argmax(vals.real))
    w = np.abs(vecs[:, k].real)
    w /= w.sum()
    n = len(a)
    ci = (vals[k].real - n) / (n - 1)
    cr = ci / RI[n] if RI[n] else 0.0
    return {"weights": dict(zip(CRITERIA, np.round(w, 4).tolist())), "lambda_max": round(float(vals[k].real), 4),
            "consistency_ratio": round(float(cr), 4), "consistent": bool(cr < 0.10)}


def topsis(matrix, weights, benefit=BENEFIT):
    """matrix: (..., n_alt, n_crit). Returns closeness (..., n_alt) in [0, 1]."""
    x = np.asarray(matrix, float)
    mn = x.min(axis=-2, keepdims=True)
    x = np.where(mn < 0, x - mn + 1e-6 * (np.abs(mn) + 1), x)   # shift criteria that can be negative (NPV)
    norm = np.sqrt((x ** 2).sum(axis=-2, keepdims=True))
    v = x / np.where(norm == 0, 1, norm) * np.asarray(weights)
    best = np.where(benefit, v.max(axis=-2, keepdims=True), v.min(axis=-2, keepdims=True))
    worst = np.where(benefit, v.min(axis=-2, keepdims=True), v.max(axis=-2, keepdims=True))
    dp = np.sqrt(((v - best) ** 2).sum(axis=-1))
    dn = np.sqrt(((v - worst) ** 2).sum(axis=-1))
    return dn / np.maximum(dp + dn, 1e-12)
