"""
Digital twin of one rollercoaster queue over one park day.

The model (time in minutes, t = 0 is park opening at 10:00, entrance to the queue
closes at T_open; the ride keeps running until both queues are empty):

  Day type     D in {quiet, normal, busy} with probabilities p_D (discrete inversion);
               scales the whole day's demand.
  Crowding     X(t): Ornstein-Uhlenbeck SDE, Euler-Maruyama (crowding.py).
  Arrivals     non-homogeneous Poisson process with rate
                   lambda(t) = lam_peak * D * p(t) * exp(X(t) - v_h/2),
                   p(t) = b + (1 - b) exp(-((t - t_peak)/w)^2),
               simulated by thinning (variates.nhpp_thinning).
  FastPass     each arrival holds a FastPass with probability f (Bernoulli) and joins
               the FastPass lane; everyone else joins the standby lane (FCFS each).
  Service      batch service: a train with c seats is dispatched every Delta minutes
               (bulk queue). FastPass riders may fill at most floor(kappa c) seats per
               train, standby fills the rest, leftover seats go back to FastPass.
  Breakdowns   compound Poisson process (a Levy process): breakdowns arrive at rate
               beta (exponential gaps), each with a repair time R ~ Gamma(k, s)
               (acceptance-rejection) or heavy-tailed Lomax. No trains leave while
               the ride is down. Downtime is a pure-jump process: its jumps are the R's.

simulate_day(params, seed) returns a DayResult with every rider's wait and the
summary outputs used by the experiments. Nothing is plotted here.
"""
from dataclasses import dataclass, field, replace, asdict
import math
import numpy as np

import crowding
import random_numbers as rn
import variates

DAYTYPES = ("quiet", "normal", "busy")


@dataclass(frozen=True)
class Params:
    # ride
    seats: int = 24                    # c, seats per train
    dispatch: float = 2.0              # Delta, minutes between trains  -> capacity c/Delta = 12 riders/min
    # demand
    T_open: float = 600.0              # queue entrance open 10:00-20:00
    lam_peak: float = 14.0             # riders/min at the peak of a normal day
    base: float = 0.35                 # b, off-peak fraction of the peak rate
    t_peak: float = 330.0              # 15:30
    width: float = 150.0               # w, width of the afternoon peak
    day_mult: tuple = (0.75, 1.0, 1.2) # D for quiet / normal / busy days
    day_prob: tuple = (0.25, 0.5, 0.25)
    # crowding SDE
    theta: float = 1.0 / 60.0          # mean reversion (1/min): shocks last ~1 h
    crowd_sd: float = 0.15             # stationary sd of X (log scale)
    h: float = 1.0                     # Euler-Maruyama step (min)
    # FastPass
    fastpass: bool = True
    fp_share: float = 0.20             # f, fraction of riders holding a FastPass
    fp_seats: float = 0.50             # kappa, max fraction of each train for FastPass
    # breakdowns (compound Poisson)
    breakdown_rate: float = 1.0 / 150  # beta, per minute (4 per 10-hour day on average)
    repair_mean: float = 15.0          # E[R] in minutes
    repair_shape: float = 2.0          # k of the Gamma repair time
    repair_dist: str = "gamma"         # "gamma" or "lomax" (heavy tail, alpha = repair_alpha)
    repair_alpha: float = 1.5
    breakdown_horizon: float = None    # breakdowns are generated on [0, H); None -> H = T_open

    @property
    def sigma(self):                   # OU noise intensity giving stationary sd crowd_sd
        return self.crowd_sd * math.sqrt(2.0 * self.theta)

    @property
    def capacity(self):
        return self.seats / self.dispatch


@dataclass
class DayResult:
    daytype: int
    arrivals: np.ndarray               # all arrival times
    is_fp: np.ndarray                  # FastPass flag per arrival
    wait: np.ndarray                   # wait of each arrival (same order as arrivals)
    breakdown_times: np.ndarray
    repair_times: np.ndarray
    dispatch_times: np.ndarray         # trains that actually left
    standby_queue: np.ndarray          # standby queue length just before each of those trains
    crowd_t: np.ndarray
    crowd_x: np.ndarray
    log_lr: float = 0.0                # importance-sampling log likelihood ratio (0 if not used)
    summary: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
def demand_profile(t, p: Params):
    return p.base + (1.0 - p.base) * np.exp(-((t - p.t_peak) / p.width) ** 2)


def expected_arrivals(p: Params, daytype=None):
    """E[N] = lam_peak * D * integral_0^T p(t) dt (crowding has mean 1), exact up to
    the integral, which is in closed form via erf. daytype=None averages over D."""
    a, b = (0 - p.t_peak) / p.width, (p.T_open - p.t_peak) / p.width
    integral = p.base * p.T_open + (1 - p.base) * p.width * math.sqrt(math.pi) / 2 * (math.erf(b) - math.erf(a))
    D = np.dot(p.day_mult, p.day_prob) if daytype is None else p.day_mult[daytype]
    return p.lam_peak * D * integral


def draw_daytype(stream, p: Params):
    """Discrete inverse transform: smallest d with F(d) >= U."""
    return int(np.searchsorted(np.cumsum(p.day_prob), stream.uniform()))


def downtime_intervals(starts, repairs):
    """Merge overlapping [start, start+R) intervals (a breakdown during a repair extends it)."""
    out = []
    for s, r in zip(starts, repairs):
        e = s + r
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return np.array(out).reshape(-1, 2)


def _repairs(stream, p: Params, n, scale_override=None):
    if p.repair_dist == "gamma":
        scale = (p.repair_mean / p.repair_shape) if scale_override is None else scale_override
        return variates.gamma_ar(stream, p.repair_shape, scale, n)
    if p.repair_dist == "lomax":                    # mean scale/(alpha-1) = repair_mean
        scale = p.repair_mean * (p.repair_alpha - 1)
        return variates.lomax(stream, scale, p.repair_alpha, n)
    raise ValueError(p.repair_dist)


# ---------------------------------------------------------------------------
def simulate_day(p: Params = Params(), seed=rn.SEED, *, streams=None, daytype=None,
                 is_breakdown_rate=None, is_repair_scale=None, keep_paths=True):
    """Simulate one day.

    seed/streams : CRN - the same seed gives the same arrivals, flags, breakdowns ...
    daytype      : force the day type (0,1,2) - used for stratified sampling.
    is_*         : importance sampling. Breakdowns are drawn with rate is_breakdown_rate
                   and Gamma repair scale is_repair_scale instead of the model's values;
                   the log likelihood ratio log(f/g) of everything that was changed is
                   returned in DayResult.log_lr.
    """
    S = streams if streams is not None else rn.make_streams(seed)

    # day type ---------------------------------------------------------------
    d = draw_daytype(S["daytype"], p) if daytype is None else int(daytype)
    D = p.day_mult[d]

    # crowding SDE -----------------------------------------------------------
    horizon = p.T_open
    ct, cx = crowding.ou_euler_maruyama(S["crowding"], p.theta, p.sigma, horizon, p.h)
    mult = crowding.crowding_multiplier(cx, p.theta, p.sigma, p.h)

    def rate(t):
        j = np.minimum((t / p.h).astype(int), len(mult) - 1)     # X piecewise constant on the grid
        return p.lam_peak * D * demand_profile(t, p) * mult[j]

    rate_max = p.lam_peak * D * 1.0 * mult.max()                  # profile <= 1
    arr = variates.nhpp_thinning(S["arrivals"], rate, rate_max, p.T_open)

    # FastPass flags ---------------------------------------------------------
    fp_flag = variates.bernoulli(S["fastpass"], p.fp_share, len(arr))
    if not p.fastpass:
        fp_flag = np.zeros(len(arr), bool)          # same draws consumed -> CRN stays aligned

    # breakdowns: compound Poisson on [0, H) ---------------------------------
    beta = p.breakdown_rate if is_breakdown_rate is None else is_breakdown_rate
    H = p.T_open if p.breakdown_horizon is None else p.breakdown_horizon
    if beta > 0:
        gaps = variates.exponential(S["breakdowns"], 1.0 / beta, int(beta * H * 3 + 30))
        bt = np.cumsum(gaps)
        bt = bt[bt < H]
    else:
        bt = np.empty(0)
    rep = _repairs(S["repairs"], p, len(bt), is_repair_scale) if len(bt) else np.empty(0)

    log_lr = 0.0
    if is_breakdown_rate is not None:                # Poisson process on [0,H): n log(b/b') - (b-b')H
        log_lr += len(bt) * math.log(p.breakdown_rate / beta) - (p.breakdown_rate - beta) * H
    if is_repair_scale is not None:                  # Gamma(k, s) vs Gamma(k, s')
        s0, s1, k = p.repair_mean / p.repair_shape, is_repair_scale, p.repair_shape
        log_lr += np.sum(k * math.log(s1 / s0) - rep * (1 / s0 - 1 / s1))
    down = downtime_intervals(bt, rep)

    # batch service ----------------------------------------------------------
    sb_idx = np.flatnonzero(~fp_flag)                # standby riders, in arrival order
    fp_idx = np.flatnonzero(fp_flag)
    a_sb, a_fp = arr[sb_idx], arr[fp_idx]
    wait = np.full(len(arr), np.nan)
    fp_cap = int(math.floor(p.fp_seats * p.seats))
    nb_sb = nb_fp = 0                                # riders boarded so far per lane
    k_max = int((p.T_open + 3000) / p.dispatch)
    disp_t, disp_q = [], []
    for k in range(1, k_max):
        t = k * p.dispatch
        if len(down):                                # ride down at t?
            i = np.searchsorted(down[:, 0], t, side="right") - 1
            if i >= 0 and t < down[i, 1]:
                continue
        q_sb = np.searchsorted(a_sb, t, side="right") - nb_sb
        q_fp = np.searchsorted(a_fp, t, side="right") - nb_fp
        if t >= p.T_open and q_sb == 0 and q_fp == 0 and nb_sb + nb_fp == len(arr):
            break
        take_fp = min(q_fp, fp_cap)
        take_sb = min(q_sb, p.seats - take_fp)
        take_fp += min(q_fp - take_fp, p.seats - take_fp - take_sb)
        wait[sb_idx[nb_sb:nb_sb + take_sb]] = t - a_sb[nb_sb:nb_sb + take_sb]
        wait[fp_idx[nb_fp:nb_fp + take_fp]] = t - a_fp[nb_fp:nb_fp + take_fp]
        nb_sb += take_sb
        nb_fp += take_fp
        disp_t.append(t)
        disp_q.append(q_sb)

    res = DayResult(d, arr, fp_flag, wait, bt, rep, np.array(disp_t), np.array(disp_q),
                    ct if keep_paths else np.empty(0), cx if keep_paths else np.empty(0), log_lr)
    res.summary = summarise(res, p)
    return res


def summarise(r: DayResult, p: Params):
    w_sb = r.wait[~r.is_fp]
    w_fp = r.wait[r.is_fp]
    in_day = r.breakdown_times < p.T_open
    return dict(
        daytype=r.daytype,
        n_arrivals=len(r.arrivals),
        n_fastpass=int(r.is_fp.sum()),
        mean_wait=float(np.mean(r.wait)) if len(r.wait) else 0.0,
        mean_wait_standby=float(np.mean(w_sb)) if len(w_sb) else 0.0,
        mean_wait_fastpass=float(np.mean(w_fp)) if len(w_fp) else np.nan,
        p95_wait_standby=float(np.percentile(w_sb, 95)) if len(w_sb) else 0.0,
        max_wait=float(np.max(r.wait)) if len(r.wait) else 0.0,
        p95_wait_all=float(np.percentile(r.wait, 95)) if len(r.wait) else 0.0,
        var_wait_all=float(np.var(r.wait, ddof=1)) if len(r.wait) > 1 else 0.0,
        frac_wait_over_60=float(np.mean(r.wait > 60)) if len(r.wait) else 0.0,
        long_wait_event=bool(len(r.wait) and np.max(r.wait) > 120.0),   # someone waits > 2 h
        n_breakdowns=int(in_day.sum()),
        downtime=float(np.sum(r.repair_times[in_day])),
        last_train=float(r.dispatch_times[-1]) if len(r.dispatch_times) else 0.0,
    )


def run_days(p: Params, n_days, seed=rn.SEED, metric="mean_wait_standby", **kw):
    """n_days independent days (one seed each). Returns array of `metric`
    (or of whole summary dicts if metric=None)."""
    out = [simulate_day(p, s, keep_paths=False, **kw).summary for s in rn.replication_seeds(n_days, seed)]
    return out if metric is None else np.array([o[metric] for o in out], float)
