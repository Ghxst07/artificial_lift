"""Module 1 workflow: lift need -> Monte Carlo economics -> screening -> AHP/TOPSIS
ranking with rank stability -> sensitivity (tornado, Sobol, decision flip)."""
from __future__ import annotations

import math

import numpy as np
from scipy import stats
from scipy.stats import qmc

from ..physics import esp, gaslift, ipr, lifts, nodal, srp, vlp
from ..physics.well import Well
from . import economics, ranking, screening

INPUTS = ["pr", "j", "wc", "gor", "oil_price", "capex_mult", "opex_mult", "run_life_q"]
P_SUCCESS_THRESHOLD = 0.7


# --------------------------------------------------------------------------- base-case designs

def base_designs(well: Well):
    """Run every designer once at the common target rate; returns capacity, energy, capex adj."""
    q_t = ipr.target_rate(well)
    out = {}
    d = esp.design(well, target_q=q_t)
    if d["feasible"]:
        c = next(c for c in d["candidates"] if c["model"] == d["design"]["model"] and c["freq"] == d["design"]["freq"])
        cap = esp.PUMPS[c["model"]]["q_bep"] * 65 / 60 * esp.ROR[1]
        out["esp"] = dict(feasible=True, capacity=cap, kwh_bbl=c["kwh_per_bbl"], capex_add=c["capex"] - economics.LIFT_COST["esp"]["capex"], design=d["design"])
    else:
        out["esp"] = dict(feasible=False, reason="; ".join(sorted({r for c in d["candidates"] for r in c["reasons"]}))[:300])
    d = srp.design(well, target_q=q_t)
    if d["feasible"]:
        best = d["top5"][0]
        cap = max(c["q_capacity"] for c in d["top5"])
        out["srp"] = dict(feasible=True, capacity=cap, kwh_bbl=best["kwh_per_bbl"], capex_add=0.0, design=d["design"])
    else:
        # capacity-limited SRP: largest feasible design below target
        d2 = srp.design(well, target_q=q_t * 0.6)
        if d2["feasible"]:
            out["srp"] = dict(feasible=True, capacity=max(c["q_capacity"] for c in d2["top5"]),
                              kwh_bbl=d2["top5"][0]["kwh_per_bbl"], capex_add=0.0, design=d2["design"], note="capacity-limited at 60% of target")
        else:
            out["srp"] = dict(feasible=False, reason=d.get("reason", "rod/torque/structure limits"))
    d = gaslift.design(well)
    if d["feasible"]:
        frac = d["q_liq_at_optimum"] / max(q_t, 1)
        out["gas_lift"] = dict(feasible=True, capacity_frac=frac, capacity=d["q_liq_at_optimum"],
                               kwh_bbl=d["optimum_q_inj_mscf"] * 7.0 / max(d["q_liq_at_optimum"], 1), capex_add=0.0, design=d["design"])
    else:
        out["gas_lift"] = dict(feasible=False, reason="no lift performance at available injection pressure")
    d = lifts.pcp_design(well, target_q=q_t)
    if d["feasible"]:
        out["pcp"] = dict(feasible=True, capacity=q_t * 1.3, kwh_bbl=d["design"]["kwh_per_bbl"], capex_add=0.0, design=d["design"])
    else:
        out["pcp"] = dict(feasible=False, reason="; ".join(sorted({r for c in d["candidates"] for r in c["reasons"]}))[:300])
    d = lifts.plunger_design(well)
    out["plunger"] = dict(feasible=d["feasible"], capacity=d["q_liquid_capacity"], kwh_bbl=0.0, capex_add=0.0,
                          design=d["design"], reason="; ".join(d["reasons"]))
    d = lifts.jet_design(well, target_q=q_t)
    if d["feasible"]:
        out["hydraulic"] = dict(feasible=True, capacity=d["design"]["q_suction_bpd"],
                                kwh_bbl=d["design"]["surface_hp"] * 0.7457 * 24 / max(q_t, 1), capex_add=0.0, design=d["design"])
    else:
        out["hydraulic"] = dict(feasible=False, reason="cavitation or capacity limits for all nozzle/throat sets")
    return q_t, out


# --------------------------------------------------------------------------- distributions

def _beta_from_mean(mean, sd):
    mean = min(max(mean, 0.01), 0.99)
    var = min(sd ** 2, mean * (1 - mean) * 0.9)
    k = mean * (1 - mean) / var - 1
    return mean * k, (1 - mean) * k


def distributions(well: Well):
    der = well.derived or {}
    wide = lambda key: key in der
    pr = well.res.pr
    lo, hi = (0.80, 1.15) if wide("pr") else (0.92, 1.05)
    a, b = _beta_from_mean(well.fluid.wc, 0.10 if wide("wc") else 0.05)
    e = well.econ
    return {
        "pr": stats.triang(c=(1 - lo) / (hi - lo), loc=pr * lo, scale=pr * (hi - lo)),
        "j": stats.lognorm(s=0.5 if wide("j") else 0.25, scale=well.res.j),
        "wc": stats.beta(a, b),
        "gor": stats.triang(c=0.5, loc=well.fluid.gor * 0.8, scale=well.fluid.gor * 0.4),
        "oil_price": stats.triang(c=0.5, loc=e.oil_price * 0.7, scale=e.oil_price * 0.6),
        "capex_mult": stats.triang(c=0.15 / 0.45, loc=0.85, scale=0.45),
        "opex_mult": stats.triang(c=0.15 / 0.45, loc=0.85, scale=0.45),
        "run_life_q": stats.uniform(0, 1),
    }


def iman_conover(x, corr):
    """Impose a rank correlation matrix on columns of x (n, k)."""
    n, k = x.shape
    scores = stats.norm.ppf(np.arange(1, n + 1) / (n + 1))
    rng = np.random.default_rng(0)
    s = np.column_stack([rng.permutation(scores) for _ in range(k)])
    e = np.corrcoef(s, rowvar=False)
    p = np.linalg.cholesky(corr)
    q = np.linalg.cholesky(e)
    t = s @ np.linalg.inv(q).T @ p.T
    out = np.empty_like(x)
    for j in range(k):
        out[:, j] = np.sort(x[:, j])[stats.rankdata(t[:, j], method="ordinal").astype(int) - 1]
    return out


# --------------------------------------------------------------------------- study object

class Study:
    """Holds base designs and the cached VLP surface for one well; evaluates samples."""

    def __init__(self, well: Well):
        self.well = well
        self.q_target, self.designs = base_designs(well)
        pb = well.fluid.bubble_point()
        qmax = ipr.qmax(well.res.pr * 1.15, well.res.j * 2.5, pb)
        base_glr = well.fluid.gor
        self.vlp = vlp.VLPCache(well, q_max=max(qmax, 200), nq=8, wc_grid=[0.0, 0.4, 0.8, 0.98],
                                glr_grid=[base_glr * 0.2, base_glr * 0.6, base_glr * 1.2])
        self.dists = distributions(well)
        self.scr = screening.screen(well)
        self.cond = self.scr["conditions"]
        self.methods = [m for m in screening.METHODS
                        if self.scr["results"][m]["pass"] and self.designs[m].get("feasible")]

    def sample(self, n, seed=0, corr_wc_gor=0.4):
        u = qmc.LatinHypercube(d=len(INPUTS), seed=seed).random(n)
        x = self.to_physical(u)
        if corr_wc_gor and n > 10:
            c = np.eye(len(INPUTS))
            i, j = INPUTS.index("wc"), INPUTS.index("gor")
            c[i, j] = c[j, i] = corr_wc_gor
            x = iman_conover(x, c)
        return x

    def to_physical(self, u):
        return np.column_stack([self.dists[k].ppf(np.clip(u[:, i], 1e-6, 1 - 1e-6)) for i, k in enumerate(INPUTS)])

    def p50(self):
        return np.array([self.dists[k].median() for k in INPUTS])

    def natural_rate(self, pr, j, wc, gor):
        pb = self.well.fluid.bubble_point()
        pbv = np.minimum(pb, pr)
        qm = j * (pr - pbv) + j * pbv / 1.8
        lo = np.full_like(pr, 5.0)
        hi = qm * 0.999
        glr = gor * (1 - wc)

        def f(q):
            return _ipr_pwf(q, pr, j, pbv) - self.vlp(q, wc, glr)

        flo = f(lo)
        flowing = flo > 0
        for _ in range(28):
            mid = (lo + hi) / 2
            fm = f(mid)
            pos = fm > 0
            lo = np.where(pos, mid, lo)
            hi = np.where(pos, hi, mid)
        return np.where(flowing, (lo + hi) / 2, 0.0)

    def evaluate(self, x, methods=None):
        """x: (n, k) physical inputs. Returns {method: {rate, npv, payback, run_life}} + natural rate."""
        methods = methods or self.methods
        pr, j, wc, gor, price, cx, ox, rlq = (x[:, i] for i in range(len(INPUTS)))
        e = self.well.econ
        q_nat = self.natural_rate(pr, j, wc, gor)
        pb = self.well.fluid.bubble_point()
        pwf_t = np.maximum(0.35 * pr, 250.0)
        q_tgt = _ipr_rate(pwf_t, pr, j, np.minimum(pb, pr))
        res = {"_natural": q_nat, "_target": q_tgt}
        for m in methods:
            d = self.designs[m]
            cost = economics.LIFT_COST[m]
            if m == "gas_lift":
                q_l = q_tgt * d["capacity_frac"]
            else:
                q_l = np.minimum(q_tgt, d["capacity"])
            q_l = np.maximum(q_l, q_nat)
            dq_oil = (q_l - q_nat) * (1 - wc)
            k_w = 1.5
            scale = cost["mttf_yr"] / math.gamma(1 + 1 / k_w)
            run_life = stats.weibull_min(k_w, scale=scale).ppf(np.clip(rlq, 1e-4, 1 - 1e-4))
            mean_rl = np.full_like(pr, cost["mttf_yr"])
            v, pb_ = economics.npv(
                dq_oil, q_l, wc, price, e.royalty, e.opex_var, e.water_cost, d["kwh_bbl"], e.power_cost,
                (cost["capex"] + d.get("capex_add", 0.0)) * cx, cost["opex_fixed"] * ox, mean_rl * 0 + np.maximum(run_life, 0.1),
                cost["equip"], e.rig_cost, cost["downtime_d"], e.discount, e.decline, e.years)
            res[m] = {"rate": q_l, "dq_oil": dq_oil, "npv": v, "payback": pb_, "run_life": run_life}
        return res

    def criteria(self, res, methods=None):
        """Build the TOPSIS decision matrix per sample: (n, n_methods, n_criteria)."""
        methods = methods or self.methods
        e = self.well.econ
        cols = []
        for m in methods:
            r = res[m]
            n = len(r["npv"])
            cols.append(np.column_stack([
                r["dq_oil"], r["npv"], (r["npv"] > e.hurdle_npv).astype(float) * 0.5 + 0.5 * stats.norm.cdf(r["npv"] / 2e5),
                np.full(n, self.designs[m]["kwh_bbl"] + 1e-3), r["run_life"],
                np.full(n, screening.operability_score(m, self.cond)), np.full(n, screening.SERVICE_AVAILABILITY[m])]))
        return np.stack(cols, axis=1)


def _ipr_rate(pwf, pr, j, pb):
    qb = j * (pr - pb)
    vog = qb + j * pb / 1.8 * (1 - 0.2 * pwf / pb - 0.8 * (pwf / pb) ** 2)
    return np.maximum(np.where(pwf >= pb, j * (pr - pwf), vog), 0)


def _ipr_pwf(q, pr, j, pb):
    qb = j * (pr - pb)
    above = pr - q / j
    rhs = 1 - (q - qb) / np.maximum(j * pb / 1.8, 1e-9)
    x = (-0.2 + np.sqrt(np.maximum(0.04 + 3.2 * rhs, 0))) / 1.6
    return np.where(q <= qb, above, np.clip(x, 0, 1) * pb)


# --------------------------------------------------------------------------- public API

def _pct(a):
    a = np.asarray(a, float)
    return {"p10": round(float(np.percentile(a, 10)), 1), "p50": round(float(np.percentile(a, 50)), 1),
            "p90": round(float(np.percentile(a, 90)), 1), "mean": round(float(a.mean()), 1)}


def run_montecarlo(study: Study, n=5000, seed=42, preset="onshore", batch=1000, tol=0.01):
    """LHS Monte Carlo with batch convergence on P50 NPV; P(NPV > hurdle) and rank stability."""
    w = ranking.ahp(ranking.AHP_PRESETS[preset])
    wv = np.array(list(w["weights"].values()))
    xs, res_all = [], None
    history = []
    n_done = 0
    converged = False
    while n_done < n:
        x = study.sample(min(batch, n - n_done), seed=seed + n_done)
        r = study.evaluate(x)
        xs.append(x)
        if res_all is None:
            res_all = r
        else:
            res_all = {k: ({kk: np.r_[res_all[k][kk], r[k][kk]] for kk in r[k]} if isinstance(r[k], dict)
                           else np.r_[res_all[k], r[k]]) for k in r}
        n_done += len(x)
        if study.methods:
            p50s = {m: float(np.median(res_all[m]["npv"])) for m in study.methods}
            top = max(p50s, key=p50s.get)
            history.append(p50s[top])
            if len(history) >= 2 and abs(history[-1] - history[-2]) <= tol * max(abs(history[-2]), 1.0):
                converged = True
                if n_done >= 2000:
                    break
    x = np.vstack(xs)
    e = study.well.econ
    out = {"n_samples": int(n_done), "converged": converged, "p50_npv_history": [round(h) for h in history],
           "natural_rate": _pct(res_all["_natural"]), "p_natural_flow": round(float((res_all["_natural"] > 0).mean()), 3),
           "methods": {}, "ahp": w, "excluded": {}}
    for m in screening.METHODS:
        if m not in study.methods:
            reason = study.scr["results"][m]["reasons"] or [study.designs[m].get("reason", "design infeasible")]
            out["excluded"][m] = reason
    if not study.methods:
        out["decision"] = "no method passes screening and design"
        return out, x, res_all
    crit = study.criteria(res_all)
    close = ranking.topsis(crit, wv)
    winners = np.argmax(close, axis=1)
    for i, m in enumerate(study.methods):
        r = res_all[m]
        out["methods"][m] = {
            "label": screening.LABELS[m],
            "lifted_rate": _pct(r["rate"]), "incremental_oil": _pct(r["dq_oil"]), "npv": _pct(r["npv"]),
            "p_npv_gt_hurdle": round(float((r["npv"] > e.hurdle_npv).mean()), 3),
            "payback_yr_p50": None if np.all(np.isnan(r["payback"])) else round(float(np.nanmedian(r["payback"])), 2),
            "run_life_yr_p50": round(float(np.median(r["run_life"])), 2),
            "energy_kwh_bbl": round(study.designs[m]["kwh_bbl"], 3),
            "operability": screening.operability_score(m, study.cond),
            "topsis_mean": round(float(close[:, i].mean()), 3),
            "rank1_share": round(float((winners == i).mean()), 3),
        }
    order = sorted(study.methods, key=lambda m: -out["methods"][m]["topsis_mean"])
    out["ranking"] = order
    best = order[0]
    p_s = out["methods"][best]["p_npv_gt_hurdle"]
    out["decision"] = ("install " + best if p_s >= P_SUCCESS_THRESHOLD else
                       f"do not install; re-check at next review (P(NPV>hurdle) {p_s:.0%} < {P_SUCCESS_THRESHOLD:.0%})")
    out["rank_stability"] = f"{screening.LABELS[best]} ranks first in {out['methods'][best]['rank1_share']:.0%} of samples"
    return out, x, res_all


def tornado(study: Study, method: str, metric="npv"):
    base = study.p50()[None, :]
    v0 = float(study.evaluate(base, [method])[method][metric][0])
    bars = []
    for i, k in enumerate(INPUTS):
        lo, hi = base.copy(), base.copy()
        lo[0, i] = study.dists[k].ppf(0.1)
        hi[0, i] = study.dists[k].ppf(0.9)
        vl = float(study.evaluate(lo, [method])[method][metric][0])
        vh = float(study.evaluate(hi, [method])[method][metric][0])
        bars.append({"input": k, "p10_value": round(float(lo[0, i]), 3), "p90_value": round(float(hi[0, i]), 3),
                     "npv_at_p10": round(vl), "npv_at_p90": round(vh), "swing": round(abs(vh - vl))})
    bars.sort(key=lambda b: -b["swing"])
    return {"method": method, "base_npv": round(v0), "bars": bars, "method_note": "one-at-a-time swing P10 to P90, others at P50"}


def sobol(study: Study, method: str, n=1024, seed=1):
    """Saltelli sampling with Saltelli (2010) S1 and Jansen ST estimators."""
    k = len(INPUTS)
    base = qmc.Sobol(d=2 * k, scramble=True, seed=seed).random(n)
    A, B = base[:, :k], base[:, k:]
    f = lambda u: study.evaluate(study.to_physical(u), [method])[method]["npv"]
    fA, fB = f(A), f(B)
    var = np.var(np.r_[fA, fB])
    s1, st = {}, {}
    for i, name in enumerate(INPUTS):
        ABi = A.copy()
        ABi[:, i] = B[:, i]
        fABi = f(ABi)
        s1[name] = round(float(np.mean(fB * (fABi - fA)) / var), 4)
        st[name] = round(float(0.5 * np.mean((fA - fABi) ** 2) / var), 4)
    return {"method": method, "S1": s1, "ST": st, "n_evals": n * (k + 2),
            "dominant": max(st, key=st.get), "method_note": "Saltelli sampling (scrambled Sobol), Jansen total-effect"}


def decision_flip(study: Study, preset="onshore"):
    """Smallest one-at-a-time input change (in quantile space) that changes the top-ranked lift."""
    if len(study.methods) < 2:
        return {"flips": [], "note": "fewer than two candidate methods"}
    wv = np.array(list(ranking.ahp(ranking.AHP_PRESETS[preset])["weights"].values()))
    u0 = np.full((1, len(INPUTS)), 0.5)

    def top(u):
        r = study.evaluate(study.to_physical(u))
        return study.methods[int(np.argmax(ranking.topsis(study.criteria(r), wv)[0]))]

    t0 = top(u0)
    flips = []
    for i, k in enumerate(INPUTS):
        found = None
        for side in (np.linspace(0.5, 0.01, 25)[1:], np.linspace(0.5, 0.99, 25)[1:]):
            for q in side:
                u = u0.copy()
                u[0, i] = q
                t = top(u)
                if t != t0:
                    if found is None or abs(q - 0.5) < abs(found[1] - 0.5):
                        found = (abs(q - 0.5), q, t)
                    break
        if found:
            val = float(study.to_physical(np.where(np.arange(len(INPUTS)) == i, found[1], 0.5)[None, :])[0, i])
            flips.append({"input": k, "quantile": round(float(found[1]), 3), "value": round(val, 3),
                          "p50_value": round(float(study.p50()[i]), 3), "new_top": found[2]})
    flips.sort(key=lambda f: abs(f["quantile"] - 0.5))
    return {"base_top": t0, "flips": flips}


def lift_need(study: Study):
    w = study.well
    nod = nodal.solve(w)
    q_t = study.q_target
    out = {"natural": {k: nod[k] for k in ("flowing", "q", "pwf", "qmax", "pb") if k in nod},
           "reason": nod.get("reason"), "target_pwf": round(ipr.target_pwf(w), 1), "target_rate": round(q_t, 1),
           "incremental_potential": round(q_t - (nod.get("q") or 0.0), 1),
           "curves": {"ipr": nod["ipr"], "vlp": nod["vlp"]}}
    out["lift_technically_required"] = not nod["flowing"]
    return out
