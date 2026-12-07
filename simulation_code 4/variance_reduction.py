"""
Variance reduction for the park digital twin (Variance Reduction lecture).

Every estimator returns a dict with
    estimate, se, n_runs (simulated days), var_per_run = se^2 * n_runs
so methods are compared fairly by the variance reduction factor
    VRF = var_per_run(crude) / var_per_run(method)       (> 1 means better).

  crude                  plain Monte Carlo over independent days
  antithetic             pairs (U, 1-U) for every input stream, Z -> -Z for the SDE noise
  control_variates       controls with exactly known means: number of arrivals E[N]
                         and downtime E[sum R] = beta * T * E[R]  (regression-optimal c*)
  stratified             strata = day type (quiet/normal/busy) with known probabilities,
                         proportional or Neyman allocation
  crn_difference         FastPass vs no FastPass: common random numbers vs independent seeds
  importance_sampling    rare event P(max wait > threshold): breakdowns are made more frequent
                         and repairs longer; each day is weighted by the likelihood ratio
"""
import numpy as np

import park
import random_numbers as rn


def _pack(values, n_runs):
    values = np.asarray(values, float)
    est = values.mean()
    se = values.std(ddof=1) / np.sqrt(len(values))
    return dict(estimate=est, se=se, n_runs=n_runs, var_per_run=se**2 * n_runs)


def vrf(crude, method):
    return crude["var_per_run"] / method["var_per_run"]


# ---------------------------------------------------------------------------
def crude(p, n, seed=rn.SEED, metric="mean_wait_standby"):
    return _pack(park.run_days(p, n, seed, metric), n)


def antithetic(p, n_pairs, seed=rn.SEED, metric="mean_wait_standby"):
    pair_means, corr_x, corr_y = [], [], []
    for s in rn.replication_seeds(n_pairs, seed):
        a = park.simulate_day(p, streams=rn.make_streams(s), keep_paths=False).summary[metric]
        b = park.simulate_day(p, streams=rn.make_streams(s, antithetic=True), keep_paths=False).summary[metric]
        pair_means.append(0.5 * (a + b))
        corr_x.append(a)
        corr_y.append(b)
    out = _pack(pair_means, 2 * n_pairs)
    out["pair_correlation"] = float(np.corrcoef(corr_x, corr_y)[0, 1])
    return out


def control_means(p):
    """Exact expectations of the control variables."""
    return {"n_arrivals": park.expected_arrivals(p),
            "downtime": p.breakdown_rate * p.T_open * p.repair_mean}


def control_variates(p, n, seed=rn.SEED, metric="mean_wait_standby", controls=("n_arrivals", "downtime")):
    """Z_i = X_i - c^T (Y_i - mu_Y), c* = Cov(Y)^-1 Cov(Y, X) estimated from the same runs
    (the small bias this causes is O(1/n))."""
    S = park.run_days(p, n, seed, metric=None)
    X = np.array([s[metric] for s in S])
    Y = np.array([[s[c] for c in controls] for s in S], float)
    mu = np.array([control_means(p)[c] for c in controls])
    Yc = Y - Y.mean(0)
    c_star = np.linalg.lstsq(Yc, X - X.mean(), rcond=None)[0]
    Z = X - (Y - mu) @ c_star
    out = _pack(Z, n)
    out["c_star"] = dict(zip(controls, c_star))
    out["r2"] = 1 - np.var(Z - Z.mean()) / np.var(X)       # fraction of variance removed
    out["crude_same_runs"] = _pack(X, n)
    return out


def stratified(p, n_total, seed=rn.SEED, metric="mean_wait_standby", allocation="proportional", n_pilot=20):
    """Strata h = day type with known P(h). Estimator sum_h P(h) * mean_h,
    Var = sum_h P(h)^2 s_h^2 / n_h.
    proportional: n_h = n P(h);  neyman: n_h ∝ P(h) s_h (s_h from a pilot run, counted in n_runs)."""
    w = np.array(p.day_prob)
    seeds = rn.replication_seeds(len(w), seed)
    pilot_runs = 0
    if allocation == "neyman":
        sd = np.array([park.run_days(p, n_pilot, seeds[h] + 1, metric, daytype=h).std(ddof=1) for h in range(len(w))])
        pilot_runs = n_pilot * len(w)
        share = w * sd / np.sum(w * sd)
    else:
        share = w
    n_h = np.maximum(2, np.round(share * n_total).astype(int))
    means, var = [], 0.0
    for h in range(len(w)):
        x = park.run_days(p, n_h[h], seeds[h], metric, daytype=h)
        means.append(x.mean())
        var += w[h] ** 2 * x.var(ddof=1) / n_h[h]
    est = float(np.dot(w, means))
    n_runs = int(n_h.sum()) + pilot_runs
    return dict(estimate=est, se=np.sqrt(var), n_runs=n_runs, var_per_run=var * n_runs,
                n_per_stratum=n_h.tolist(), stratum_means=means)


def crn_difference(p_a, p_b, n, seed=rn.SEED, metric="mean_wait_standby"):
    """Estimate E[X_a - X_b] twice: with common random numbers (same seed per day for
    both scenarios -> paired differences) and with independent seeds."""
    seeds = rn.replication_seeds(n, seed)
    seeds_b = rn.replication_seeds(n, seed + 1)
    xa = np.array([park.simulate_day(p_a, s, keep_paths=False).summary[metric] for s in seeds])
    xb_crn = np.array([park.simulate_day(p_b, s, keep_paths=False).summary[metric] for s in seeds])
    xb_ind = np.array([park.simulate_day(p_b, s, keep_paths=False).summary[metric] for s in seeds_b])
    crn = _pack(xa - xb_crn, 2 * n)
    ind = _pack(xa - xb_ind, 2 * n)
    crn["correlation"] = float(np.corrcoef(xa, xb_crn)[0, 1])
    return dict(crn=crn, independent=ind, a=xa, b_crn=xb_crn, b_ind=xb_ind)


def importance_sampling(p, n, threshold=120.0, daytype=0, rate_factor=1.5, repair_factor=1.5, seed=rn.SEED):
    """P(max wait > threshold | day type). Proposal: breakdown rate x rate_factor and Gamma
    repair scale x repair_factor. Estimator mean(1{event} * f/g)."""
    s0 = p.repair_mean / p.repair_shape
    vals, w_all = [], []
    for s in rn.replication_seeds(n, seed):
        r = park.simulate_day(p, s, daytype=daytype, keep_paths=False,
                              is_breakdown_rate=p.breakdown_rate * rate_factor,
                              is_repair_scale=s0 * repair_factor)
        w = np.exp(r.log_lr)
        w_all.append(w)
        vals.append(w * (r.summary["max_wait"] > threshold))
    out = _pack(vals, n)
    w_all = np.array(w_all)
    out["mean_weight"] = float(w_all.mean())              # should be ~1 (sanity check)
    out["ess"] = float(w_all.sum() ** 2 / np.sum(w_all**2))
    out["hits"] = int(np.count_nonzero(vals))
    return out


def crude_probability(p, n, threshold=120.0, daytype=0, seed=rn.SEED):
    hits = np.array([park.simulate_day(p, s, daytype=daytype, keep_paths=False).summary["max_wait"] > threshold
                     for s in rn.replication_seeds(n, seed)], float)
    out = _pack(hits, n)
    out["hits"] = int(hits.sum())
    return out
