"""
Sensitivity analysis of the park digital twin (Sensitivity Analysis lecture) - compulsory topic.

Generic methods, for any model f(x) with k inputs:

  oat        one-at-a-time local slopes dY/dx_i (central differences) and elasticities
             E_i = (dY/dx_i) * x_i / Y  (% change in Y per % change in x_i)
  morris     elementary effects EE_i = [f(x + d e_i) - f(x)] / d on r random trajectories
             in a p-level grid -> mu, mu* (mean |EE|), sigma.  Cost r (k + 1) runs.
             The order in which factors move is a Fisher-Yates shuffle.
  sobol      first-order S_i and total S_Ti indices from Saltelli's A, B, A_B^(i) matrices:
                 V_i  = mean( f(B) (f(A_B^i) - f(A)) )          (Saltelli 2010)
                 VT_i = mean( (f(A) - f(A_B^i))^2 ) / 2           (Jansen)
             S_i = V_i / Var(Y), S_Ti = VT_i / Var(Y).  Cost N (k + 2) runs.
             Bootstrap CIs over the N rows.
  ishigami   test function with known Sobol indices, used in check_model.py.

Park-specific: FACTORS (names, baseline, ranges) and park_model(), which maps a factor
vector to the mean standby wait averaged over `n_days` days. Every evaluation uses the
SAME day seeds (common random numbers), so differences between points are due to the
factors and not to simulation noise.
"""
import numpy as np

import park
import random_numbers as rn
import variates

# factor: (baseline, low, high)
FACTORS = {
    "seats":          (24,       16,    32),        # c, seats per train
    "dispatch":       (2.0,      1.5,   2.5),       # Delta, minutes between trains
    "breakdown_rate": (1 / 150,  0.0,   1 / 60),    # beta, per minute (0 - 10 per day)
    "fp_share":       (0.20,     0.0,   0.40),      # f, FastPass share
    "lam_peak":       (14.0,     11.0,  17.0),      # peak arrival rate, riders/min
}
NAMES = list(FACTORS)
BASELINE = np.array([v[0] for v in FACTORS.values()], float)
BOUNDS = np.array([[v[1], v[2]] for v in FACTORS.values()], float)
OAT_STEPS = {"seats": 2}                           # integer factor: +-2 seats


def park_model(n_days=4, seed=rn.SEED, metric="mean_wait_standby", base=park.Params()):
    """Returns f(x): mean of `metric` over the same n_days day-seeds."""
    seeds = rn.replication_seeds(n_days, seed)

    def f(x):
        kw = dict(zip(NAMES, x))
        kw["seats"] = int(round(kw["seats"]))
        p = park.Params(**{**base.__dict__, **kw})
        return float(np.mean([park.simulate_day(p, s, keep_paths=False).summary[metric] for s in seeds]))
    return f


# ---------------------------------------------------------------------------
def oat(f, x0, names=None, rel_step=0.10, bounds=None, steps=None):
    """Central differences around x0 with step rel_step * (range or |x0|).
    steps={name: h} overrides the step (e.g. seats must move by whole seats)."""
    x0 = np.asarray(x0, float)
    y0 = f(x0)
    out = {}
    for i in range(len(x0)):
        h = rel_step * ((bounds[i, 1] - bounds[i, 0]) if bounds is not None else abs(x0[i]))
        if steps and names and names[i] in steps:
            h = steps[names[i]]
        xp, xm = x0.copy(), x0.copy()
        xp[i] += h
        xm[i] -= h
        yp, ym = f(xp), f(xm)
        slope = (yp - ym) / (2 * h)
        out[names[i] if names else i] = dict(slope=slope, elasticity=slope * x0[i] / y0 if y0 else np.nan,
                                             y_minus=ym, y_plus=yp, step=h)
    return y0, out


def oat_sweep(f, x0, i, values):
    """Y as factor i runs over `values`, others at x0 (for 'one factor' curves)."""
    ys = []
    for v in values:
        x = np.asarray(x0, float).copy()
        x[i] = v
        ys.append(f(x))
    return np.array(ys)


def morris(f, bounds, r=20, levels=4, seed=rn.SEED, names=None):
    """Morris elementary effects in the unit cube, rescaled to bounds."""
    k = len(bounds)
    s = rn.Stream(seed)
    delta = levels / (2 * (levels - 1))
    grid = np.arange(levels) / (levels - 1)
    start_levels = grid[grid <= 1 - delta + 1e-12]
    lo, span = bounds[:, 0], bounds[:, 1] - bounds[:, 0]
    EE = np.zeros((r, k))
    for t in range(r):
        x = start_levels[(s.uniform(k) * len(start_levels)).astype(int)]
        y = f(lo + span * x)
        for i in variates.shuffle(s, range(k)):           # random factor order
            x_new = x.copy()
            x_new[i] = x[i] + delta
            y_new = f(lo + span * x_new)
            EE[t, i] = (y_new - y) / delta                # effect per unit of the scaled range
            x, y = x_new, y_new
    names = names or list(range(k))
    return {names[i]: dict(mu=EE[:, i].mean(), mu_star=np.abs(EE[:, i]).mean(), sigma=EE[:, i].std(ddof=1))
            for i in range(k)}, EE


def sobol(f, bounds, N=128, seed=rn.SEED, names=None, n_boot=500):
    """Saltelli sampling. Returns ({name: S1, ST, CIs}, raw outputs). N (k + 2) model runs."""
    k = len(bounds)
    s = rn.Stream(seed)
    lo, span = bounds[:, 0], bounds[:, 1] - bounds[:, 0]
    A = lo + span * s.uniform((N, k))
    B = lo + span * s.uniform((N, k))
    fA = np.array([f(x) for x in A])
    fB = np.array([f(x) for x in B])
    fAB = np.empty((k, N))
    for i in range(k):
        ABi = A.copy()
        ABi[:, i] = B[:, i]
        fAB[i] = [f(x) for x in ABi]

    def indices(rows):
        a, b, ab = fA[rows], fB[rows], fAB[:, rows]
        var = np.var(np.concatenate([a, b]), ddof=1)
        S1 = np.mean(b * (ab - a), axis=1) / var
        ST = 0.5 * np.mean((a - ab) ** 2, axis=1) / var
        return S1, ST

    S1, ST = indices(np.arange(N))
    rng = np.random.default_rng(seed + 1)
    boot = [indices(rng.integers(0, N, N)) for _ in range(n_boot)]
    b1 = np.array([b[0] for b in boot])
    bT = np.array([b[1] for b in boot])
    names = names or list(range(k))
    res = {names[i]: dict(S1=S1[i], S1_lo=np.quantile(b1[:, i], 0.025), S1_hi=np.quantile(b1[:, i], 0.975),
                          ST=ST[i], ST_lo=np.quantile(bT[:, i], 0.025), ST_hi=np.quantile(bT[:, i], 0.975))
           for i in range(k)}
    return res, dict(A=A, B=B, fA=fA, fB=fB, fAB=fAB, n_runs=N * (k + 2))


# ---------------------------------------------------------------------------
def ishigami(x, a=7.0, b=0.1):
    return np.sin(x[0]) + a * np.sin(x[1]) ** 2 + b * x[2] ** 4 * np.sin(x[0])


def ishigami_indices(a=7.0, b=0.1):
    """Analytic first-order and total indices of the Ishigami function on [-pi, pi]^3."""
    V1 = 0.5 * (1 + b * np.pi**4 / 5) ** 2
    V2 = a**2 / 8
    V13 = b**2 * np.pi**8 * (1 / 18 - 1 / 50)
    V = V1 + V2 + V13
    return np.array([V1, V2, 0.0]) / V, np.array([V1 + V13, V2, V13]) / V
