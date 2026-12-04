"""
Assignment 3 - the experiments of the storyline, in order. Returns raw numbers only.

    python experiments.py            # runs everything (~2-3 min), writes ../results/results.json

or import single parts:

    import experiments as ex
    day   = ex.example_day()             # one day: queue length, crowding path, breakdowns
    base  = ex.baseline(n_days=200)      # distribution of daily outputs + CIs
    fp    = ex.fastpass(n_days=200)      # FastPass on vs off with common random numbers
    vr    = ex.variance_reduction()      # crude vs antithetic / CV / stratified / IS
    sens  = ex.sensitivity()             # OAT, Morris, Sobol
    bay   = ex.bayes_breakdowns()        # MCMC posterior of the breakdown rate

Storyline: "How long will you queue for the coaster, and what should the park change?"
  1. Random numbers   - our own LCG passes the uniformity tests and gives the same answers as PCG64
  2. Inputs           - arrivals (NHPP + crowding SDE), breakdowns (compound Poisson), repair times (A-R)
  3. Validation       - simulator == bulk-service queue theory when the day is made stationary
  4. Baseline day     - distribution of daily waits; CI (CLT), bootstrap CI for the 95th percentile
  5. FastPass         - who pays for FastPass? standby vs FastPass vs everyone, paired with CRN
  6. Heavy tails      - Gamma vs Lomax (Levy-flight-like) repair times: same mean, very different worst days
  7. Variance red.    - antithetic, control variates, stratified, CRN, importance sampling for > 2 h waits
  8. Sensitivity      - OAT elasticities, Morris screening, Sobol indices (compulsory)
  9. MCMC             - breakdown rate learned from a 30-day log with Metropolis; diagnostics;
                        posterior uncertainty pushed through the twin
"""
import json
import math
import os
import time

import numpy as np

import crowding
import estimation as est
import mcmc
import park
import queue_theory as qt
import random_numbers as rn
import sensitivity as sa
import variance_reduction as vr
import variates

P0 = park.Params()                           # baseline parameters (see park.Params)


# 1 ---------------------------------------------------------------------------
def random_number_tests(n=100_000, seed=12345):
    """Uniformity/independence tests on our LCG and on PCG64; cycle length of the
    small lecture LCG (m = 65536); model output under LCG vs PCG64."""
    out = {}
    for kind in ("lcg", "pcg64"):
        u = rn.Stream(seed, kind).uniform(n)
        out[kind] = dict(
            chi2=rn.chi_square_uniform(u), ks=rn.ks_uniform(u),
            serial_pairs=rn.serial_pairs_test(u), runs=rn.runs_up_down(u),
            lag_corr=[rn.lag_correlation(u, k) for k in range(1, 16)],
            first_pairs=u[:2000].tolist())                      # for an x[i] vs x[i+1] scatter
    out["small_lcg_tail_cycle"] = rn.cycle_length(7, 1103515245, 12345, 65536)
    out["full_lcg_hull_dobell"] = dict(a=1103515245, c=12345, m=2**31)
    # same model, two generators (20 days each, normal day type)
    for kind in ("lcg", "pcg64"):
        x = [park.simulate_day(P0, streams=rn.make_streams(s, kind=kind), daytype=1, keep_paths=False)
             .summary["mean_wait_standby"] for s in rn.replication_seeds(20, seed)]
        out[f"model_{kind}"] = est.mean_ci(x)
    out["model_lcg_vs_pcg64"] = est.welch_t(*[np.array([park.simulate_day(P0, streams=rn.make_streams(s, kind=k), daytype=1,
                                               keep_paths=False).summary["mean_wait_standby"]
                                               for s in rn.replication_seeds(20, seed)]) for k in ("lcg", "pcg64")])
    return out


# 2 ---------------------------------------------------------------------------
def inputs(n_days=200, seed=rn.SEED):
    """Checks of the input processes against their exact means, plus samples for histograms."""
    S = park.run_days(P0, n_days, seed, metric=None)
    N = np.array([s["n_arrivals"] for s in S])
    nb = np.array([s["n_breakdowns"] for s in S])
    dt = np.array([s["downtime"] for s in S])
    st = rn.Stream(seed)
    rep, acc_rate = variates.gamma_ar(st, P0.repair_shape, P0.repair_mean / P0.repair_shape, 20_000, return_rate=True)
    lom = variates.lomax(st, P0.repair_mean * (P0.repair_alpha - 1), P0.repair_alpha, 20_000)
    k = P0.repair_shape
    t_grid = np.linspace(0, P0.T_open, 601)
    return dict(
        arrivals=dict(sim=est.mean_ci(N), exact=vr.control_means(P0)["n_arrivals"]),
        breakdowns=dict(sim=est.mean_ci(nb), exact=P0.breakdown_rate * P0.T_open),
        downtime=dict(sim=est.mean_ci(dt), exact=vr.control_means(P0)["downtime"]),
        gamma_repairs=rep.tolist(),
        gamma_acceptance=dict(sim=acc_rate, exact=1 / (k**k * np.exp(1 - k) / math.gamma(k))),
        lomax_repairs=lom.tolist(),
        demand_profile=dict(t=t_grid.tolist(), lam=[(P0.lam_peak * park.demand_profile(t, P0)) for t in t_grid]),
        crowding_paths=[crowding.ou_euler_maruyama(rn.Stream(seed + i), P0.theta, P0.sigma, P0.T_open)[1].tolist()
                        for i in range(5)],
        crowding_sd=dict(exact_ou=crowding.stationary_sd(P0.theta, P0.sigma),
                         euler_maruyama=np.sqrt(crowding.em_stationary_variance(P0.theta, P0.sigma, P0.h))),
    )


# 3 ---------------------------------------------------------------------------
def validation(rhos=(0.5, 0.8, 0.9), R=10, T=20_000, warmup=1000, seed=rn.SEED):
    """Stationary version of the ride (constant lambda, no crowding, no breakdowns, no FastPass)
    vs the bulk-service Markov chain. R long runs per rho, first `warmup` minutes discarded."""
    out = []
    for rho in rhos:
        lam = rho * P0.seats / P0.dispatch
        p = park.Params(base=1.0, crowd_sd=0.0, breakdown_rate=0.0, fastpass=False, lam_peak=lam, T_open=T)
        means = []
        for s in rn.replication_seeds(R, seed + int(100 * rho)):
            r = park.simulate_day(p, s, daytype=1, keep_paths=False)
            means.append(r.wait[r.arrivals > warmup].mean())
        theory = qt.bulk_mean_wait(lam, P0.seats, P0.dispatch)
        out.append(dict(rho=rho, lam=lam, theory=theory, sim=est.mean_ci(means), test=est.one_sample_t(means, theory)))
    return out


# 4 ---------------------------------------------------------------------------
def example_day(seed=rn.SEED, daytype=1):
    r = park.simulate_day(P0, seed, daytype=daytype)
    t_grid = np.arange(0, P0.T_open, 1.0)
    rate = (P0.lam_peak * P0.day_mult[daytype] * park.demand_profile(t_grid, P0)
            * crowding.crowding_multiplier(r.crowd_x[:len(t_grid)], P0.theta, P0.sigma, P0.h))
    tf, qf, wf = qt.fluid_queue(lambda t: P0.lam_peak * P0.day_mult[daytype] * park.demand_profile(t, P0),
                                P0.capacity, P0.T_open)
    return dict(summary=r.summary, arrivals=r.arrivals.tolist(), is_fp=r.is_fp.tolist(), wait=r.wait.tolist(),
                dispatch_times=r.dispatch_times.tolist(), standby_queue=r.standby_queue.tolist(),
                breakdowns=list(zip(r.breakdown_times.tolist(), r.repair_times.tolist())),
                crowd_t=r.crowd_t.tolist(), crowd_x=r.crowd_x.tolist(), rate=rate.tolist(),
                fluid=dict(t=tf.tolist(), queue=qf.tolist(), wait=wf.tolist()), capacity=P0.capacity)


def baseline(n_days=200, seed=rn.SEED):
    S = park.run_days(P0, n_days, seed, metric=None)
    cols = {k: np.array([s[k] for s in S], float) for k in S[0]}
    w = cols["mean_wait_standby"]
    return dict(
        daily=dict((k, v.tolist()) for k, v in cols.items()),
        mean_wait_standby=est.mean_ci(w),
        mean_wait_standby_chebyshev_halfwidth=est.chebyshev_halfwidth(w),
        p95_wait_standby=est.bootstrap_ci(cols["p95_wait_standby"]),
        median_of_daily_means=est.bootstrap_ci(w, np.median),
        p_long_wait_day=est.proportion_ci(cols["long_wait_event"]),
        days_needed_for_1min_halfwidth=est.runs_needed(w.std(ddof=1), 1.0),
        by_daytype={park.DAYTYPES[d]: est.mean_ci(w[cols["daytype"] == d]) for d in range(3)},
    )


# 5 ---------------------------------------------------------------------------
def fastpass(n_days=200, seed=rn.SEED, shares=(0.0, 0.1, 0.2, 0.3, 0.4)):
    """FastPass on vs off on the SAME days (CRN), and a sweep over the FastPass share."""
    p_on, p_off = P0, park.Params(fastpass=False)
    seeds = rn.replication_seeds(n_days, seed)
    on = [park.simulate_day(p_on, s, keep_paths=False).summary for s in seeds]
    off = [park.simulate_day(p_off, s, keep_paths=False).summary for s in seeds]
    g = lambda S, k: np.array([s[k] for s in S], float)
    out = dict(
        standby_on=est.mean_ci(g(on, "mean_wait_standby")), standby_off=est.mean_ci(g(off, "mean_wait_standby")),
        fastpass_on=est.mean_ci(g(on, "mean_wait_fastpass")),
        everyone_on=est.mean_ci(g(on, "mean_wait")), everyone_off=est.mean_ci(g(off, "mean_wait")),
        paired_standby=est.paired_t(g(on, "mean_wait_standby"), g(off, "mean_wait_standby")),
        paired_everyone=est.paired_t(g(on, "mean_wait"), g(off, "mean_wait")),
        wilcoxon_standby=est.wilcoxon_paired(g(on, "mean_wait_standby"), g(off, "mean_wait_standby")),
        crn_vs_independent={k: v for k, v in vr.crn_difference(p_on, p_off, n_days // 2, seed + 7).items()
                            if k in ("crn", "independent")},
        share_sweep=[],
    )
    for f in shares:
        S = [park.simulate_day(park.Params(fp_share=f), s, keep_paths=False).summary for s in seeds[:100]]
        out["share_sweep"].append(dict(fp_share=f, standby=est.mean_ci(g(S, "mean_wait_standby")),
                                       fastpass=est.mean_ci(g(S, "mean_wait_fastpass")) if f > 0 else None,
                                       everyone=est.mean_ci(g(S, "mean_wait"))))
    return out


# 6 ---------------------------------------------------------------------------
def heavy_tails(n_days=400, seed=rn.SEED):
    """Same breakdown process, repair time Gamma(k=2) vs Lomax(alpha=1.5); same mean 15 min."""
    out = {}
    for dist in ("gamma", "lomax"):
        S = park.run_days(park.Params(repair_dist=dist), n_days, seed, metric=None)
        mw = np.array([s["max_wait"] for s in S])
        out[dist] = dict(mean_wait_standby=est.mean_ci([s["mean_wait_standby"] for s in S]),
                         max_wait=mw.tolist(), downtime=[s["downtime"] for s in S],
                         p_max_over_120=est.proportion_ci(mw > 120), p_max_over_180=est.proportion_ci(mw > 180))
    return out


# 7 ---------------------------------------------------------------------------
def variance_reduction(n=200, n_rare=3000, seed=rn.SEED):
    c = vr.crude(P0, n, seed)
    a = vr.antithetic(P0, n // 2, seed + 1)
    cv = vr.control_variates(P0, n, seed + 2)
    sp = vr.stratified(P0, n, seed + 3, allocation="proportional")
    sn = vr.stratified(P0, n, seed + 4, allocation="neyman")
    cp = vr.crude_probability(P0, n_rare, seed=seed + 5)
    ip = vr.importance_sampling(P0, n_rare, seed=seed + 6)
    out = dict(crude=c, antithetic=a, control_variates={k: v for k, v in cv.items() if k != "crude_same_runs"},
               stratified_proportional=sp, stratified_neyman=sn,
               rare_event=dict(event="max wait > 120 min on a quiet day", crude=cp, importance=ip))
    out["vrf"] = dict(antithetic=vr.vrf(c, a), control_variates=vr.vrf(c, cv),
                      stratified_proportional=vr.vrf(c, sp), stratified_neyman=vr.vrf(c, sn),
                      importance_sampling=vr.vrf(cp, ip))
    return out


# 8 ---------------------------------------------------------------------------
def sensitivity(n_days=4, morris_r=20, sobol_N=512, seed=rn.SEED):
    f = sa.park_model(n_days=n_days, seed=seed)
    y0, oat = sa.oat(f, sa.BASELINE, sa.NAMES, bounds=sa.BOUNDS, steps=sa.OAT_STEPS)
    sweeps = {}
    for i, name in enumerate(sa.NAMES):
        lo, hi = sa.BOUNDS[i]
        vals = np.linspace(lo, hi, 9)
        if name == "seats":
            vals = np.round(vals)
        sweeps[name] = dict(x=vals.tolist(), y=sa.oat_sweep(f, sa.BASELINE, i, vals).tolist())
    mor, _ = sa.morris(f, sa.BOUNDS, r=morris_r, seed=seed, names=sa.NAMES)
    sob, raw = sa.sobol(f, sa.BOUNDS, N=sobol_N, seed=seed, names=sa.NAMES)
    return dict(factors=sa.FACTORS, baseline_output=y0, oat=oat, sweeps=sweeps, morris=mor,
                morris_runs=morris_r * (len(sa.NAMES) + 1), sobol=sob, sobol_runs=raw["n_runs"],
                sobol_output_var=float(np.var(np.concatenate([raw["fA"], raw["fB"]]), ddof=1)))


# 9 ---------------------------------------------------------------------------
def bayes_breakdowns(n_steps=20_000, burn=2000, steps=(0.05, 1.0, 10.0), seed=rn.SEED):
    """MCMC: posterior of the breakdown rate from a 30-day maintenance log, sampler
    diagnostics, and what the remaining uncertainty does to the waiting time."""
    k = mcmc.maintenance_log()
    a, b = mcmc.exact_posterior(k)
    runs = {}
    for st in steps:
        ch, acc = mcmc.metropolis(k, n_steps, step=st, seed=seed)
        post = ch[burn:]
        runs[str(st)] = dict(step=st, acceptance=acc, mean=post.mean(), sd=post.std(ddof=1),
                             ess=mcmc.effective_sample_size(post), trace=ch[:3000].tolist(),
                             acf=mcmc.autocorrelation(post, 60).tolist())
    main, _ = mcmc.metropolis(k, n_steps, step=1.0, seed=seed)
    chains = [mcmc.metropolis(k, n_steps, step=1.0, theta0=t0, seed=seed + 10 + i)[0]
              for i, t0 in enumerate((0.5, 3.0, 8.0, 15.0))]
    w_unc, w_fix, th = mcmc.posterior_predictive_wait(main, burn=burn)
    erg = mcmc.ergodic_bulk_queue()
    return dict(
        log=k.tolist(), prior=mcmc.PRIOR, true_rate_per_day=P0.breakdown_rate * P0.T_open,
        exact_posterior=dict(shape=a, rate=b, mean=a / b, sd=math.sqrt(a) / b),
        mcmc_posterior=dict(mean=main[burn:].mean(), sd=main[burn:].std(ddof=1),
                            ci95=np.quantile(main[burn:], [0.025, 0.975]).tolist(), samples=main[burn:].tolist()),
        step_sizes=runs, burn_in=burn,
        multi_chain=dict(starts=[0.5, 3.0, 8.0, 15.0], traces=[c[:1500].tolist() for c in chains],
                         r_hat=mcmc.gelman_rubin([c[burn:] for c in chains])),
        predictive=dict(with_uncertainty=est.mean_ci(w_unc), fixed_rate=est.mean_ci(w_fix),
                        waits_with_uncertainty=w_unc.tolist(), waits_fixed=w_fix.tolist(),
                        sd_with=float(w_unc.std(ddof=1)), sd_fixed=float(w_fix.std(ddof=1))),
        ergodic=dict(ensemble=erg["ensemble"], time_average=erg["time_average"],
                     running=erg["running"][::200].tolist(), pi=erg["pi"].tolist(), empirical=erg["empirical"].tolist()),
    )


# ---------------------------------------------------------------------------
def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return o


def run_all(path=None):
    parts = dict(random_numbers=random_number_tests, inputs=inputs, validation=validation,
                 example_day=example_day, baseline=baseline, fastpass=fastpass, heavy_tails=heavy_tails,
                 variance_reduction=variance_reduction, sensitivity=sensitivity, bayes_breakdowns=bayes_breakdowns)
    res = {}
    for name, fn in parts.items():
        t = time.time()
        res[name] = _clean(fn())
        print(f"  {name:<20} done in {time.time() - t:5.1f} s")
    if path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as fh:
            json.dump(res, fh)
    return res


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    run_all(os.path.join(here, "..", "results", "results.json"))
    print("results written to results/results.json")
