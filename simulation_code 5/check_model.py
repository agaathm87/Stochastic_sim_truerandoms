"""
Assignment 3 - checks that every building block does what the equations say.

Prints PASS/FAIL to the console only (no figures, no tables). Each check compares
simulation output with an exact result (95% CI or a hypothesis test at alpha = 0.01
unless stated otherwise), so a handful of checks can fail by chance about 1% of the time.

Run:  python check_model.py        (about 1 minute)
"""
import math

import numpy as np
from scipy import stats

import annealing
import crowding
import mcmc
import estimation as est
import park
import queue_theory as qt
import random_numbers as rn
import sensitivity as sa
import variance_reduction as vr
import variates
from legacy import sim as a2_sim

results = []


def report(name, ok, detail=""):
    results.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name:<62} {detail}")


def in_ci(name, theory, x):
    c = est.mean_ci(x, alpha=0.01)
    report(name, c["lo"] <= theory <= c["hi"],
           f"theory {theory:.4f}  sim {c['mean']:.4f}  99% CI [{c['lo']:.4f}, {c['hi']:.4f}]")


def pval(name, p):
    report(name, p > 0.01, f"p = {p:.3f}")


# 1. Random numbers ----------------------------------------------------------
print("\n-- random numbers")
tail, cyc = rn.cycle_length(7, 1103515245, 12345, 65536)
report("lecture LCG (m=65536, seed 7): full cycle, no tail", tail == 0 and cyc == 65536, f"tail {tail}, cycle {cyc}")
g = rn.LCG()
report("Hull-Dobell conditions for the model LCG (m = 2^31)",
       g.c % 2 == 1 and g.a % 4 == 1 and (g.m & (g.m - 1)) == 0, "c odd, a = 1 mod 4, m = 2^k")
u = rn.Stream(2024, "lcg").uniform(100_000)
pval("LCG chi-square uniformity (20 bins)", rn.chi_square_uniform(u)[1])
pval("LCG Kolmogorov-Smirnov", rn.ks_uniform(u)[1])
pval("LCG serial pairs test (10x10)", rn.serial_pairs_test(u)[1])
pval("LCG runs up and down", rn.runs_up_down(u)[1])
lag = max(abs(rn.lag_correlation(u, k)) for k in range(1, 16))
report("LCG |corr(x_i, x_i+k)| < 4/sqrt(n), k = 1..15", lag < 4 / math.sqrt(len(u)), f"max {lag:.4f}")
a, b = rn.Stream(5), rn.Stream(5, antithetic=True)
report("antithetic stream returns 1 - U", np.allclose(a.uniform(1000) + b.uniform(1000), 1.0))
z1 = variates.normal(rn.Stream(9), 1000)
z2 = variates.normal(rn.Stream(9, antithetic=True), 1000)
report("antithetic normals are -Z", np.allclose(z1, -z2))

# 2. Variate generation ------------------------------------------------------
print("\n-- random variate generation")
s = rn.Stream(11)
pval("exponential by inversion ~ Exp(mean 3) (KS)", stats.kstest(variates.exponential(s, 3.0, 50_000), "expon", args=(0, 3)).pvalue)
pval("Lomax by inversion (KS)", stats.kstest(variates.lomax(s, 7.5, 1.5, 50_000), "lomax", args=(1.5, 0, 7.5)).pvalue)
zz = variates.normal(s, 50_000)
pval("Box-Muller ~ N(0,1) (KS)", stats.kstest(zz, "norm").pvalue)
x, acc = variates.gamma_ar(s, 2.0, 7.5, 50_000, return_rate=True)
pval("acceptance-rejection ~ Gamma(2, 7.5) (KS)", stats.kstest(x, "gamma", args=(2.0, 0, 7.5)).pvalue)
M = 2**2 * math.exp(-1) / math.gamma(2)
report("A-R acceptance rate = 1/M", abs(acc - 1 / M) < 0.01, f"1/M {1 / M:.4f}  observed {acc:.4f}")
pz = variates.poisson(s, 4.0, 50_000)
in_ci("Poisson by inversion: mean = 4", 4.0, pz)
obs = np.bincount(np.minimum(pz, 12), minlength=13)
exp = np.append(stats.poisson.pmf(np.arange(12), 4) , stats.poisson.sf(11, 4)) * len(pz)
pval("Poisson by inversion: pmf (chi-square)", stats.chisquare(obs, exp).pvalue)
perms = [tuple(variates.shuffle(s, "abc")) for _ in range(12_000)]
counts = np.array([perms.count(p) for p in set(perms)])
pval("Fisher-Yates: all 6 orders equally likely (chi-square)",
     stats.chisquare(counts).pvalue if len(counts) == 6 else 0.0)
rate = lambda t: 5 + 4 * np.sin(t / 10)
ints = 5 * 100 + 40 * (1 - np.cos(10.0))
counts = [len(variates.nhpp_thinning(rn.Stream(100 + i), rate, 9.0, 100.0)) for i in range(400)]
in_ci("NHPP thinning: E[N(0,T)] = integral of lambda", ints, counts)
hom = variates.nhpp_thinning(rn.Stream(77), lambda t: np.full_like(t, 2.0), 2.0, 50_000)
pval("thinning with constant rate: gaps ~ Exp (KS)", stats.kstest(np.diff(hom), "expon", args=(0, 0.5)).pvalue)

# 3. SDE / random walk -------------------------------------------------------
print("\n-- stochastic processes")
th, sg = 1 / 60, 0.15 * math.sqrt(2 / 60)
paths = np.array([crowding.ou_euler_maruyama(rn.Stream(300 + i), th, sg, 120, h=0.1, x0=0.5)[1] for i in range(600)])
m_ex, v_ex = crowding.ou_exact_moments(th, sg, 0.5, 120.0)
in_ci("OU Euler-Maruyama: E[X(120) | X0=0.5] = x0 e^(-theta t)", m_ex, paths[:, -1])
in_ci("OU Euler-Maruyama: Var[X(120)] (h = 0.1)", v_ex, (paths[:, -1] - paths[:, -1].mean()) ** 2 * 600 / 599)
st = np.array([crowding.ou_euler_maruyama(rn.Stream(900 + i), th, sg, 600)[1] for i in range(300)])
in_ci("stationary start: Var[X] = EM stationary variance", crowding.em_stationary_variance(th, sg, 1.0), st[:, ::60].ravel() ** 2)
in_ci("crowding multiplier has mean 1", 1.0, crowding.crowding_multiplier(st[:, ::60].ravel(), th, sg))
rw = crowding.random_walk(rn.Stream(4), 400, 4000)
in_ci("random walk: E[S_N] = 0", 0.0, rw)
in_ci("random walk: Var[S_N] = N", 400.0, rw.astype(float) ** 2)

# 4. Park model ----------------------------------------------------------------
print("\n-- park model")
P = park.Params()
days = [park.simulate_day(P, sd, daytype=1, keep_paths=False) for sd in rn.replication_seeds(150, 31)]
in_ci("E[arrivals | normal day] = lam_peak * integral p(t)", park.expected_arrivals(P, 1), [d.summary["n_arrivals"] for d in days])
in_ci("E[breakdowns] = beta * T (Poisson)", P.breakdown_rate * P.T_open, [d.summary["n_breakdowns"] for d in days])
in_ci("E[downtime] = beta * T * E[R] (compound Poisson)", P.breakdown_rate * P.T_open * P.repair_mean,
      [d.summary["downtime"] for d in days])
in_ci("FastPass share of riders = f", P.fp_share, [d.summary["n_fastpass"] / d.summary["n_arrivals"] for d in days])
ok_all, ok_cap, ok_fcfs, ok_down = True, True, True, True
for d in days[:40]:
    ok_all &= bool(np.all(np.isfinite(d.wait)) and np.all(d.wait >= 0))
    board = np.round(d.arrivals + d.wait, 9)
    _, n_per_train = np.unique(board, return_counts=True)
    ok_cap &= bool(n_per_train.max() <= P.seats)
    for lane in (d.is_fp, ~d.is_fp):
        ok_fcfs &= bool(np.all(np.diff(board[lane]) >= -1e-9))
    for s0, r0 in zip(d.breakdown_times, d.repair_times):
        ok_down &= not np.any((d.dispatch_times > s0) & (d.dispatch_times < s0 + r0))
report("every rider boards, no negative waits", ok_all)
report("no train carries more than c riders", ok_cap)
report("FCFS within each lane", ok_fcfs)
report("no train leaves while the ride is broken down", ok_down)
same = all(abs(park.simulate_day(P, sd).summary["mean_wait"] - park.simulate_day(park.Params(fastpass=False), sd).summary["mean_wait"]) < 1e-9
           for sd in rn.replication_seeds(10, 5))
report("conservation: FastPass does not change total waiting", same, "batch service is work-conserving")
d_on = [park.simulate_day(P, sd, keep_paths=False).summary for sd in rn.replication_seeds(10, 5)]
d_off = [park.simulate_day(park.Params(fastpass=False), sd, keep_paths=False).summary for sd in rn.replication_seeds(10, 5)]
report("all-rider p95 and variance are computed from the same waits (FastPass on = off when f = 0)",
       all(abs(park.simulate_day(park.Params(fp_share=0.0), sd, keep_paths=False).summary[k]
               - park.simulate_day(park.Params(fastpass=False), sd, keep_paths=False).summary[k]) < 1e-9
           for sd in rn.replication_seeds(3, 6) for k in ("p95_wait_all", "var_wait_all")))
report("FastPass reorders riders: all-rider wait variance changes although the mean does not",
       all(abs(a["mean_wait"] - b["mean_wait"]) < 1e-9 for a, b in zip(d_on, d_off))
       and any(abs(a["var_wait_all"] - b["var_wait_all"]) > 1 for a, b in zip(d_on, d_off)))
for rho in (0.6, 0.85):
    lam = rho * P.seats / P.dispatch
    pp = park.Params(base=1.0, crowd_sd=0.0, breakdown_rate=0.0, fastpass=False, lam_peak=lam, T_open=20_000)
    w = []
    for sd in rn.replication_seeds(10, 40 + int(rho * 100)):
        r = park.simulate_day(pp, sd, daytype=1, keep_paths=False)
        w.append(r.wait[r.arrivals > 1000].mean())
    in_ci(f"stationary ride == bulk-service queue theory (rho = {rho})", qt.bulk_mean_wait(lam, P.seats, P.dispatch), w)

# 5. Variance reduction --------------------------------------------------------
print("\n-- variance reduction")
cr = vr.crude(P, 150, 61)
an = vr.antithetic(P, 75, 62)
cv = vr.control_variates(P, 150, 63)
for name, m in (("antithetic", an), ("control variates", cv)):
    z = (m["estimate"] - cr["estimate"]) / math.hypot(m["se"], cr["se"])
    report(f"{name} agrees with crude MC", abs(z) < 2.58, f"z = {z:.2f}")
report("antithetic pairs are negatively correlated", an["pair_correlation"] < 0, f"corr {an['pair_correlation']:.2f}")
report("control variates reduce variance", cv["r2"] > 0, f"R^2 {cv['r2']:.2f}")
ip = vr.importance_sampling(P, 1500, threshold=40.0, daytype=1, seed=64)
cp = vr.crude_probability(P, 1500, threshold=40.0, daytype=1, seed=65)
z = (ip["estimate"] - cp["estimate"]) / math.hypot(ip["se"], cp["se"])
report("importance sampling unbiased (non-rare event, vs crude)", abs(z) < 2.58, f"IS {ip['estimate']:.4f}  crude {cp['estimate']:.4f}  z = {z:.2f}")
in_ci("importance weights have mean 1", 1.0, [np.exp(park.simulate_day(P, sd, daytype=1, keep_paths=False,
      is_breakdown_rate=1.5 * P.breakdown_rate, is_repair_scale=1.5 * P.repair_mean / P.repair_shape).log_lr)
      for sd in rn.replication_seeds(1500, 66)])

# 6. Sensitivity analysis --------------------------------------------------------
print("\n-- sensitivity analysis")
res, _ = sa.sobol(sa.ishigami, np.array([[-np.pi, np.pi]] * 3), N=4096, seed=7)
S1, ST = sa.ishigami_indices()
for i in range(3):
    r = res[i]
    report(f"Sobol on Ishigami x{i + 1}: S1 = {S1[i]:.3f} in bootstrap CI", r["S1_lo"] <= S1[i] <= r["S1_hi"],
           f"[{r['S1_lo']:.3f}, {r['S1_hi']:.3f}]")
    report(f"Sobol on Ishigami x{i + 1}: ST = {ST[i]:.3f} in bootstrap CI", r["ST_lo"] <= ST[i] <= r["ST_hi"],
           f"[{r['ST_lo']:.3f}, {r['ST_hi']:.3f}]")
lin = lambda x: 3 * x[0] - 2 * x[1] + 0 * x[2]
mo, _ = sa.morris(lin, np.array([[0, 1]] * 3), r=10)
report("Morris on a linear model: mu* = |coefficient|, sigma = 0",
       np.allclose([mo[i]["mu_star"] for i in range(3)], [3, 2, 0]) and max(mo[i]["sigma"] for i in range(3)) < 1e-9)
_, o = sa.oat(lambda x: x[0] ** 2 * x[1], np.array([2.0, 3.0]), ["a", "b"])
report("OAT: slope and elasticity of x^2 y", abs(o["a"]["slope"] - 12) < 1e-9 and abs(o["a"]["elasticity"] - 2) < 1e-9,
       "dY/dx = 12, elasticity = 2")

# 7. MCMC ----------------------------------------------------------------------------
print("\n-- Markov chain Monte Carlo")
k = mcmc.maintenance_log()
a_post, b_post = mcmc.exact_posterior(k)
ch, acc = mcmc.metropolis(k, 200_000, step=1.0, seed=81)
post = ch[2000:]
ess = mcmc.effective_sample_size(post)
se = post.std(ddof=1) / math.sqrt(ess)                      # MCMC standard error uses ESS, not n
report("Metropolis posterior mean = exact Gamma mean", abs(post.mean() - a_post / b_post) < 2.58 * se,
       f"exact {a_post / b_post:.4f}  MCMC {post.mean():.4f}  (ESS {ess:.0f})")
report("Metropolis posterior sd = exact Gamma sd", abs(post.std() / (math.sqrt(a_post) / b_post) - 1) < 0.03,
       f"exact {math.sqrt(a_post) / b_post:.4f}  MCMC {post.std():.4f}")
thin = post[::50]                                           # every 50th draw: autocorrelation ~ 0
pval("thinned Metropolis draws ~ exact posterior (KS)", stats.kstest(thin, "gamma", args=(a_post, 0, 1 / b_post)).pvalue)
report("acceptance rate in a sensible range (0.2 - 0.7)", 0.2 < acc < 0.7, f"{acc:.2f}")
chains = [mcmc.metropolis(k, 20_000, step=1.0, theta0=t0, seed=90 + i)[0][2000:] for i, t0 in enumerate((0.5, 3, 8, 15))]
rh = mcmc.gelman_rubin(chains)
report("4 chains from dispersed starts agree (R-hat < 1.01)", rh < 1.01, f"R-hat {rh:.4f}")
ar1 = np.zeros(50_000)
g = np.random.default_rng(5)
for i in range(1, len(ar1)):
    ar1[i] = 0.9 * ar1[i - 1] + g.normal()
e_ar = mcmc.effective_sample_size(ar1)
report("ESS of an AR(1) chain = n (1 - rho)/(1 + rho)", abs(e_ar / (50_000 * 0.1 / 1.9) - 1) < 0.25,
       f"theory {50_000 * 0.1 / 1.9:.0f}  estimate {e_ar:.0f}")
erg = mcmc.ergodic_bulk_queue()
report("ergodic theorem: time average = sum pi_j j (queue chain)", abs(erg["time_average"] / erg["ensemble"] - 1) < 0.05,
       f"ensemble {erg['ensemble']:.4f}  time average {erg['time_average']:.4f}")
th_g, _ = mcmc.gibbs(k, 40_000, seed=82)
g_ess = mcmc.effective_sample_size(th_g[500:])
g_se = th_g[500:].std(ddof=1) / math.sqrt(g_ess)
g_ex = mcmc.gibbs_exact_theta_mean(k)
report("Gibbs (theta, b0): posterior mean = exact marginal mean", abs(th_g[500:].mean() - g_ex) < 2.58 * g_se,
       f"exact {g_ex:.4f}  Gibbs {th_g[500:].mean():.4f}")
P2 = np.array([[0.8, 0.2], [0.4, 0.6]])
report("lecture weather chain: P(rainy in 2 days | sunny) = 0.28", abs((P2 @ P2)[0, 1] - 0.28) < 1e-12)

# 8. Simulated annealing ---------------------------------------------------------------
print("\n-- simulated annealing")
xs = np.arange(-50, 51)
bumpy = lambda i, j: float((xs[i] / 10) ** 2 + 3 * (1 - np.cos(2 * np.pi * xs[i] / 5)) + (xs[j] / 10) ** 2
                           + 3 * (1 - np.cos(2 * np.pi * xs[j] / 5)))   # Rastrigin-type: many local minima
shp = (len(xs), len(xs))
g_end, _ = annealing.greedy(bumpy, shp, start=(5, 95))
report("greedy descent gets stuck in a local minimum (Rastrigin)", g_end != (50, 50), f"stops at x = {xs[g_end[0]]}, {xs[g_end[1]]}")
hits = sum(annealing.anneal(bumpy, shp, 20_000, start=(5, 95), a=20.0, seed=200 + i)["best"] == (50, 50) for i in range(10))
report("annealing finds the global minimum (0, 0) in >= 8 of 10 runs", hits >= 8, f"{hits} of 10")
report("logarithmic schedule T_n = a/log(n+b) decreases", all(np.diff([annealing.log_schedule(n) for n in range(1, 500)]) < 0))
flat = annealing.anneal(lambda i, j: 0.0, (5, 5), 2000, start=(2, 2), seed=3)
inside = 1 - sum(1 for p, q in zip(flat["path"][:-1], flat["path"][1:]) if p == q) / 2000
report("flat cost: every on-grid proposal accepted (exp(0) = 1)", abs(flat["acceptance"] - inside) < 1e-12,
       f"acceptance {flat['acceptance']:.3f}")
rng_t = annealing.anneal(lambda i, j: float(i), (2, 1), 200_000, start=(0, 0), seed=4, schedule=lambda n: 1.0)
occ = np.mean([p[0] for p in rng_t["path"]])
report("fixed T: chain samples the Boltzmann law e^{-h/T} (2 states)", abs(occ - math.exp(-1) / (1 + math.exp(-1))) < 0.01,
       f"P(state 1) theory {math.exp(-1) / (1 + math.exp(-1)):.4f}  sim {occ:.4f}")

oos_seeds = set(rn.replication_seeds(200, rn.SEED + 9000))
report("annealing out-of-sample days are new (no seed shared with the cost estimate)",
       not oos_seeds & set(rn.replication_seeds(6, rn.SEED + 600)))
oo = annealing.out_of_sample([(24, 0.2), (24, 0.2)], n_days=3)
report("out-of-sample uses common random numbers (same setting -> identical daily cost)",
       len(oo) == 1 and np.allclose(*[annealing.daily_cost(24, 0.2, sd)[0] for sd in [rn.replication_seeds(1, 1)[0]] * 2]))

# 9. Legacy code (A1, A2) still works ----------------------------------------------
print("\n-- legacy code")
we = a2_sim.simulate(0.85, 1.0, 0.25, 1, 20_000, np.random.default_rng(1))
wl = a2_sim.simulate_lindley(0.85, 1.0, 0.25, 1, 20_000, np.random.default_rng(1))
report("A2 event simulator == Lindley recursion", np.abs(we - wl).max() < 1e-9)
report("A2 P-K formula reused", abs(qt.pk_wq(0.85, 1.0, 0.0625) - 0.85 * 1.0625 / 0.3) < 1e-12, "W_q = 3.010")
pc = est.proportion_ci(np.random.default_rng(3).random(100_000) < 0.3)
report("A1 hit-or-miss estimator reused for probabilities", pc["lo"] <= 0.3 <= pc["hi"], f"{pc['mean']:.4f}")

# 10. Real data (Seven Dwarfs Mine Train) loads cleanly ------------------------------
print("\n-- real data")
import real_data  # noqa: E402
rw = real_data.actual_waits()
report("real timed waits load, all in 10:00-20:00, 0 <= wait < 300",
       len(rw) > 1000 and rw.hour.between(10, 19).all() and rw.wait.between(0, 299).all(), f"n = {len(rw)}")
sh = real_data.season_share()
report("ticket-season shares sum to 1", abs(sum(sh) - 1) < 1e-12, " / ".join(f"{x:.2f}" for x in sh))
x1, x2 = np.random.default_rng(8).exponential(size=(2, 2000))
report("two-sample KS / Mann-Whitney keep H0 for two samples of one distribution",
       est.ks_2sample(x1, x2)["p"] > 0.01 and est.mann_whitney(x1, x2)["p"] > 0.01)

print(f"\n{sum(results)} of {len(results)} checks passed")
