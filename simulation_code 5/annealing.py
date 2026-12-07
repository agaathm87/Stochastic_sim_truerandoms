"""
Simulated annealing (Simulated Annealing lecture): choose the best ride setting.

Decision  x = (c, f): seats per train c in {16, ..., 40} and FastPass share
          f in {0, 0.02, ..., 0.50}  (a finite grid of 25 x 26 = 650 settings).
Cost      h(c, f) = W_sb(c, f) + w_late * W_fp(c, f) + w_seat * c - w_fp * f
            W_sb, W_fp : mean standby / FastPass wait (min), averaged over the SAME
                         n_days days (common random numbers, so h is a fixed function of x)
            w_late     : FastPass waits count extra (a broken promise means refunds)
            w_seat     : running cost of one seat, in 'minutes of waiting'
            w_fp       : FastPass revenue per unit share, in 'minutes of waiting'
          More seats cut waiting but cost money; more FastPass earns money but makes
          standby wait longer, and once FastPass riders exceed their seat cap kappa*c
          their own wait explodes. The landscape is bumpy, so a greedy search can
          stop early; annealing can climb out.

Algorithm (Metropolis with a temperature, lecture):
    propose a neighbour x' (c +- 1 or f +- 0.02, symmetric proposal)
    accept with probability  min(1, exp(-(h(x') - h(x)) / T_n))
    cool with the logarithmic schedule  T_n = a / log(n + b)
Downhill moves are always accepted, uphill moves with probability e^{-dh/T}:
often while hot (explore), almost never when cold (exploit).

Model evaluations are cached, so h is simulated at most once per grid point.
"""
import math

import numpy as np

import park
import random_numbers as rn

SEATS = np.arange(16, 41)                       # c
SHARES = np.round(np.arange(0, 0.501, 0.02), 2) # f
W_SEAT = 1.0                                    # minutes of waiting per extra seat
W_FP = 40.0                                     # minutes of waiting per unit FastPass share
W_LATE = 3.0                                    # weight of FastPass waiting


def make_cost(n_days=6, seed=rn.SEED + 600, w_seat=W_SEAT, w_fp=W_FP, w_late=W_LATE, base=park.Params()):
    """Returns h(i, j) on grid indices (seats index i, share index j), with a cache."""
    seeds = rn.replication_seeds(n_days, seed)
    cache = {}

    def h(i, j):
        if (i, j) not in cache:
            p = park.Params(**{**base.__dict__, "seats": int(SEATS[i]), "fp_share": float(SHARES[j])})
            S = [park.simulate_day(p, s, keep_paths=False).summary for s in seeds]
            w_sb = np.mean([x["mean_wait_standby"] for x in S])
            w_fp_ = np.mean([x["mean_wait_fastpass"] for x in S]) if SHARES[j] > 0 else 0.0
            cache[(i, j)] = float(w_sb + w_late * w_fp_ + w_seat * SEATS[i] - w_fp * SHARES[j])
        return cache[(i, j)]
    h.cache = cache
    return h


def log_schedule(n, a=5.0, b=2.0):
    """T_n = a / log(n + b)  (lecture). a sets the starting temperature, b avoids log(0)."""
    return a / math.log(n + b)


def anneal(h, shape, n_iter=3000, start=(0, 0), a=5.0, b=2.0, seed=rn.SEED, schedule=None):
    """Simulated annealing on a 2-D integer grid of the given shape.
    schedule(n) -> T_n; default logarithmic. Returns dict with path, best and acceptance."""
    s = rn.Stream(seed)
    u_dir, u_acc = s.uniform(n_iter), s.uniform(n_iter)
    sched = schedule or (lambda n: log_schedule(n, a, b))
    moves = [(1, 0), (-1, 0), (0, 1), (0, -1)]          # symmetric: each neighbour w.p. 1/4
    x = tuple(start)
    hx = h(*x)
    best, h_best = x, hx
    path, temps, accepted = [x], [], 0
    for n in range(1, n_iter + 1):
        T = sched(n)
        di, dj = moves[int(u_dir[n - 1] * 4)]
        y = (x[0] + di, x[1] + dj)
        if not (0 <= y[0] < shape[0] and 0 <= y[1] < shape[1]):
            path.append(x); temps.append(T)              # off the grid: proposal rejected
            continue
        hy = h(*y)
        if hy <= hx or u_acc[n - 1] < math.exp(-(hy - hx) / T):
            x, hx = y, hy
            accepted += 1
            if hx < h_best:
                best, h_best = x, hx
        path.append(x)
        temps.append(T)
    return dict(path=path, temps=temps, best=best, h_best=h_best, final=x, h_final=hx,
                acceptance=accepted / n_iter)


def greedy(h, shape, start=(0, 0)):
    """Steepest descent to the nearest local minimum (the 'cold' comparison)."""
    x = tuple(start)
    while True:
        nb = [(x[0] + d0, x[1] + d1) for d0, d1 in ((1, 0), (-1, 0), (0, 1), (0, -1))
              if 0 <= x[0] + d0 < shape[0] and 0 <= x[1] + d1 < shape[1]]
        y = min(nb, key=lambda z: h(*z))
        if h(*y) >= h(*x):
            return x, h(*x)
        x = y


def grid_minimum(h, shape):
    """Exhaustive search: the true optimum, used to check annealing."""
    H = np.array([[h(i, j) for j in range(shape[1])] for i in range(shape[0])])
    i, j = np.unravel_index(np.argmin(H), H.shape)
    return (int(i), int(j)), float(H[i, j]), H


def daily_cost(seats, fp_share, seed, w_seat=W_SEAT, w_fp=W_FP, w_late=W_LATE, base=park.Params()):
    """Cost h of ONE simulated day for setting (c, f); same formula as make_cost."""
    p = park.Params(**{**base.__dict__, "seats": int(seats), "fp_share": float(fp_share)})
    s = park.simulate_day(p, seed, keep_paths=False).summary
    w_fp_ = s["mean_wait_fastpass"] if fp_share > 0 else 0.0
    return float(s["mean_wait_standby"] + w_late * w_fp_ + w_seat * seats - w_fp * fp_share), s["mean_wait_standby"]


def out_of_sample(settings, n_days=200, seed=rn.SEED + 9000):
    """Re-evaluate settings on n_days NEW days (seeds never used by make_cost), with common
    random numbers: every setting sees the same days. Returns {setting: (costs, standby waits)}."""
    seeds = rn.replication_seeds(n_days, seed)
    out = {}
    for c, f in settings:
        res = [daily_cost(c, f, s) for s in seeds]
        out[(c, f)] = (np.array([r[0] for r in res]), np.array([r[1] for r in res]))
    return out
