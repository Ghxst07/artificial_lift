"""Trend analysis: robust slope, Mann-Kendall, change points, EWMA, Arps decline + forecast cone."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import curve_fit


def trend(series: pd.Series, t_days: np.ndarray | None = None, alpha=0.05):
    x = series.dropna()
    if len(x) < 8:
        return {"n": int(len(x)), "note": "too few points"}
    t = (np.asarray(t_days)[series.notna().to_numpy()] if t_days is not None else np.arange(len(x), dtype=float))
    y = x.to_numpy(float)
    slope, icpt, lo, hi = stats.theilslopes(y, t, alpha=1 - alpha)
    tau, p = stats.kendalltau(t, y)
    mean = float(np.mean(y))
    # single change point by maximum CUSUM of mean deviations, then t-test across it
    cs = np.cumsum(y - mean)
    k = int(np.argmax(np.abs(cs)))
    cp = None
    if 5 < k < len(y) - 5:
        a, b = y[:k + 1], y[k + 1:]
        tt, pp = stats.ttest_ind(a, b, equal_var=False)
        if pp < 0.01 and abs(b.mean() - a.mean()) > 0.5 * np.std(np.diff(y)) :
            cp = {"index": k, "t": float(t[k]), "mean_before": round(float(a.mean()), 3),
                  "mean_after": round(float(b.mean()), 3), "p_value": float(f"{pp:.2e}")}
    ewma = pd.Series(y).ewm(alpha=0.1).mean().iloc[-1]
    span = t[-1] - t[0]
    return {
        "n": int(len(y)), "mean": round(mean, 3), "last": round(float(y[-1]), 3), "ewma_last": round(float(ewma), 3),
        "theil_sen_slope_per_unit": float(f"{slope:.4g}"), "slope_ci": [float(f"{lo:.4g}"), float(f"{hi:.4g}")],
        "change_over_window_pct": round(float(slope * span / max(abs(mean), 1e-9) * 100), 2),
        "mann_kendall_tau": round(float(tau), 3), "mann_kendall_p": float(f"{p:.2e}"),
        "trend": ("increasing" if slope > 0 else "decreasing") if (p < alpha and lo * hi > 0) else "no significant trend",
        "change_point": cp,
        "method": "Theil-Sen slope with CI, Mann-Kendall test, CUSUM change point + Welch t-test, EWMA(0.1)",
    }


def arps(t, qi, di, b):
    b = np.maximum(b, 1e-6)
    return qi / (1 + b * di * t) ** (1 / b)


def decline(t_days, q, forecast_days=365, n_boot=200, seed=0):
    """Fit Arps hyperbolic decline; bootstrap residuals for a P10-P90 forecast cone."""
    t = np.asarray(t_days, float)
    q = np.asarray(q, float)
    m = np.isfinite(q) & (q > 0)
    if m.sum() < 20:
        return {"note": "too few producing points"}
    t, q = t[m] - t[m][0], q[m]
    if len(q) < 20:
        return {"note": "too few points"}
    p0 = [q[:10].mean(), 0.002, 0.5]
    popt, _ = curve_fit(arps, t, q, p0=p0, bounds=([0, 1e-6, 0], [q.max() * 3, 0.1, 1.2]), maxfev=20000)
    fit = arps(t, *popt)
    resid = q / fit
    tf = np.arange(t[-1], t[-1] + forecast_days, 7.0)
    rng = np.random.default_rng(seed)
    sims = []
    for _ in range(n_boot):
        qb = fit * rng.choice(resid, len(resid))
        try:
            pb, _ = curve_fit(arps, t, qb, p0=popt, bounds=([0, 1e-6, 0], [q.max() * 3, 0.1, 1.2]), maxfev=5000)
            sims.append(arps(tf, *pb))
        except RuntimeError:
            continue
    sims = np.array(sims)
    di_annual = popt[1] * 365
    return {
        "qi": round(float(popt[0]), 1), "di_per_year": round(float(di_annual), 4), "b": round(float(popt[2]), 3),
        "r2": round(float(1 - np.sum((q - fit) ** 2) / np.sum((q - q.mean()) ** 2)), 3),
        "current_fit_rate": round(float(fit[-1]), 1),
        "forecast": {"t_days_from_start": tf.round(0).tolist(),
                     "p10": np.percentile(sims, 10, axis=0).round(1).tolist() if len(sims) else [],
                     "p50": np.percentile(sims, 50, axis=0).round(1).tolist() if len(sims) else [],
                     "p90": np.percentile(sims, 90, axis=0).round(1).tolist() if len(sims) else []},
        "cum_next_year_p50": round(float(np.percentile(sims.sum(axis=1) * 7, 50)), 0) if len(sims) else None,
        "method": "Arps hyperbolic least squares; residual bootstrap (200) for P10/P50/P90",
    }
