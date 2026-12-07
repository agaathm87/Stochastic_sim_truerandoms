"""
Markov Chain Monte Carlo (MCMC lecture): learning the breakdown rate from data.

Story: the park only has a 30-day maintenance log of how often the coaster broke
down. How sure are we about the breakdown rate, and what does that uncertainty
do to the waiting times?

  Parameter   theta = breakdowns per day  (model: breakdown_rate beta = theta / T_open)
  Prior       theta ~ Gamma(a0, b0)        manufacturer's guess: about 3 per day
  Likelihood  k_d | theta ~ Poisson(theta)  for each logged day d = 1..n
  Posterior   p(theta | k)  ∝  theta^(a0 + sum k - 1) exp(-(b0 + n) theta)

The posterior happens to be Gamma(a0 + sum k, b0 + n) (conjugate prior), which we
use ONLY to check the sampler. The sampler itself never uses the normalising
constant P(D): it is a random-walk Metropolis chain

    propose  theta' = theta + step * Z,  Z ~ N(0,1)          (symmetric proposal)
    accept   with probability  min(1, p(theta' | k) / p(theta | k))

whose stationary distribution is the posterior. By the ergodic theorem the time
average over the chain estimates posterior expectations.

Diagnostics: acceptance rate, trace, running mean, autocorrelation, effective
sample size (ESS), and Gelman-Rubin R-hat over several chains.

Lecture scope: the lecture covers Bayes (prior, likelihood, posterior), Markov chains,
transition matrices, the stationary distribution pi = pi P and the ergodic theorem.
Those parts are the conjugate posterior and ergodic_bulk_queue(), which shows
time average = ensemble average on the discrete Markov chain of the ride's queue
(transition matrix and pi from queue_theory.bulk_stationary). The Metropolis
sampler is the natural next step ("how do we construct such a chain?") and is
kept as an extra.
"""
import math

import numpy as np

import park
import queue_theory as qt
import random_numbers as rn
import variates

PRIOR = (3.0, 1.0)          # Gamma(shape a0, rate b0): prior mean 3 breakdowns/day, sd 1.7
N_LOG_DAYS = 30


def maintenance_log(n_days=N_LOG_DAYS, p=park.Params(), seed=rn.SEED + 300):
    """Observed breakdowns per day, generated from the 'true' model rate beta * T_open."""
    return variates.poisson(rn.Stream(seed), p.breakdown_rate * p.T_open, n_days)


def log_posterior(theta, k, prior=PRIOR):
    """log p(theta | k) up to a constant: log Gamma prior + Poisson log-likelihood."""
    if theta <= 0:
        return -np.inf
    a0, b0 = prior
    return (a0 - 1) * math.log(theta) - b0 * theta + np.sum(k) * math.log(theta) - len(k) * theta


def exact_posterior(k, prior=PRIOR):
    """Conjugate result Gamma(a, b) as (shape, rate) - for checking only."""
    return prior[0] + np.sum(k), prior[1] + len(k)


def metropolis(k, n_steps=20_000, step=1.0, theta0=3.0, seed=rn.SEED, prior=PRIOR):
    """Random-walk Metropolis. Returns (chain, acceptance rate)."""
    s = rn.Stream(seed)
    z = variates.normal(s, n_steps)
    u = s.uniform(n_steps)
    chain = np.empty(n_steps)
    theta, lp = theta0, log_posterior(theta0, k, prior)
    accepted = 0
    for i in range(n_steps):
        prop = theta + step * z[i]
        lp_prop = log_posterior(prop, k, prior)
        if math.log(u[i]) < lp_prop - lp:        # accept with prob min(1, ratio)
            theta, lp = prop, lp_prop
            accepted += 1
        chain[i] = theta
    return chain, accepted / n_steps


# --- diagnostics --------------------------------------------------------------
def autocorrelation(x, max_lag=100):
    x = np.asarray(x, float) - np.mean(x)
    v = np.dot(x, x) / len(x)
    return np.array([np.dot(x[:len(x) - L], x[L:]) / len(x) / v for L in range(max_lag + 1)])


def effective_sample_size(x, max_lag=1000):
    """ESS = n / (1 + 2 sum rho_L), summing until the autocorrelation first drops below 0."""
    rho = autocorrelation(x, min(max_lag, len(x) - 1))
    s = 0.0
    for r in rho[1:]:
        if r < 0:
            break
        s += r
    return len(x) / (1 + 2 * s)


def gelman_rubin(chains):
    """R-hat for m chains of equal length n (after burn-in). Close to 1 = converged."""
    c = np.asarray(chains, float)
    m, n = c.shape
    W = c.var(axis=1, ddof=1).mean()
    B = n * c.mean(axis=1).var(ddof=1)
    var_hat = (n - 1) / n * W + B / n
    return math.sqrt(var_hat / W)


def running_mean(x):
    return np.cumsum(x) / np.arange(1, len(x) + 1)


# --- uses of the posterior --------------------------------------------------------
def posterior_predictive_wait(chain, n_draws=100, burn=2000, seed=rn.SEED + 400, p=park.Params(), daytype=1):
    """Propagate parameter uncertainty: for n_draws posterior values of theta, simulate one
    normal day each with beta = theta / T_open (same day seeds as the 'fixed beta' run)."""
    post = chain[burn:]
    idx = np.linspace(0, len(post) - 1, n_draws).astype(int)       # thinned draws
    seeds = rn.replication_seeds(n_draws, seed)
    with_unc = [park.simulate_day(park.Params(**{**p.__dict__, "breakdown_rate": post[i] / p.T_open}), s,
                                  daytype=daytype, keep_paths=False).summary["mean_wait_standby"]
                for i, s in zip(idx, seeds)]
    fixed = [park.simulate_day(p, s, daytype=daytype, keep_paths=False).summary["mean_wait_standby"] for s in seeds]
    return np.array(with_unc), np.array(fixed), post[idx]


def ergodic_bulk_queue(lam=10.2, c=24, delta=2.0, n_steps=200_000, seed=rn.SEED + 500):
    """Discrete Markov chain R_{k+1} = max(R_k + A_k - c, 0) of the ride's queue.
    Ensemble average sum_j pi_j * j  (pi = pi P)  vs time average over one long run."""
    pi = qt.bulk_stationary(lam, c, delta)
    ensemble = float(np.arange(len(pi)) @ pi)
    A = variates.poisson(rn.Stream(seed), lam * delta, n_steps)
    r, path = 0, np.empty(n_steps)
    for i in range(n_steps):
        r = max(r + A[i] - c, 0)
        path[i] = r
    m = min(len(pi), 15)
    empirical = np.bincount(path.astype(int), minlength=m)[:m] / n_steps     # time spent in each state
    return dict(ensemble=ensemble, time_average=float(path.mean()), running=running_mean(path),
                pi=pi[:m], empirical=empirical)


# --- Gibbs sampler (lecture: MH with acceptance 1, sample each full conditional) ----
HYPER = (2.0, 2.0)          # b0 ~ Gamma(c0, d0): the prior's rate is itself uncertain (mean 1)


def gibbs(k, n_iter=20_000, theta0=3.0, seed=rn.SEED + 700, a0=PRIOR[0], hyper=HYPER):
    """Hierarchical version of the breakdown model with two unknowns (theta, b0):
        k_d | theta ~ Poisson(theta),  theta | b0 ~ Gamma(a0, b0),  b0 ~ Gamma(c0, d0).
    Both full conditionals are Gamma, so Gibbs alternates
        theta | b0, k ~ Gamma(a0 + sum k, b0 + n)
        b0 | theta    ~ Gamma(a0 + c0, d0 + theta)
    (Gamma draws by acceptance-rejection, variates.gamma_ar; shape >= 1 here)."""
    c0, d0 = hyper
    s = rn.Stream(seed)
    th = np.empty(n_iter)
    bb = np.empty(n_iter)
    theta, n, K = theta0, len(k), float(np.sum(k))
    for i in range(n_iter):
        b0 = variates.gamma_ar(s, a0 + c0, 1.0, 1)[0] / (d0 + theta)
        theta = variates.gamma_ar(s, a0 + K, 1.0, 1)[0] / (b0 + n)
        th[i], bb[i] = theta, b0
    return th, bb


def gibbs_exact_theta_mean(k, a0=PRIOR[0], hyper=HYPER):
    """Marginal posterior of theta after integrating b0 out analytically:
    p(theta | k) ∝ theta^(a0 + sum k - 1) e^(-n theta) (d0 + theta)^-(a0 + c0).
    Its mean by numerical integration on a fine grid (for checking the sampler)."""
    c0, d0 = hyper
    t = np.linspace(1e-6, 30, 300_001)
    logp = (a0 + np.sum(k) - 1) * np.log(t) - len(k) * t - (a0 + c0) * np.log(d0 + t)
    w = np.exp(logp - logp.max())
    return float(np.sum(t * w) / np.sum(w))
