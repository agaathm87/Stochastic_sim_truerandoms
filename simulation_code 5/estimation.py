"""
Output analysis (Monte Carlo Methods + Estimating Variance / Bootstrap lectures).

  mean_ci            sample mean, standard error s/sqrt(n), t-based CI (CLT)
  proportion_ci      hit-or-miss estimate of a probability - the A1 estimator, reused
  chebyshev_halfwidth distribution-free CI half-width (k = 1/sqrt(alpha))
  runs_needed        n so that the CI half-width is at most `eps`
  bootstrap_ci       percentile bootstrap CI for any statistic (e.g. 95th percentile wait)
  bootstrap_mse      bootstrap estimate of an estimator's mean squared error
  one_sample_t       H0: E[X] = mu0 (used to validate the simulator against theory)
  paired_t / welch_t compare scenarios with / without common random numbers
  wilcoxon_paired    non-parametric paired test
  ks_2sample         two-sample Kolmogorov-Smirnov (same distribution?), used against real data
  mann_whitney       two-sample rank test (same location?), used against real data
"""
import numpy as np
from scipy import stats

from legacy.mc_volume import mc_estimate as _a1_mc_estimate      # A1: |B| * p_hat, |B| * sqrt(p(1-p)/n)


def mean_ci(x, alpha=0.05):
    x = np.asarray(x, float)
    n = len(x)
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(n)
    h = stats.t.ppf(1 - alpha / 2, n - 1) * se
    return dict(mean=m, se=se, lo=m - h, hi=m + h, n=n)


def proportion_ci(hits, alpha=0.05):
    """Crude Monte Carlo probability (A1 hit-or-miss estimator with |B| = 1)."""
    p, se = _a1_mc_estimate(np.asarray(hits, bool), 1.0)
    z = stats.norm.ppf(1 - alpha / 2)
    return dict(mean=p, se=se, lo=p - z * se, hi=p + z * se, n=len(hits))


def chebyshev_halfwidth(x, alpha=0.05):
    x = np.asarray(x, float)
    return x.std(ddof=1) / np.sqrt(len(x)) / np.sqrt(alpha)


def runs_needed(sd, eps, alpha=0.05):
    return int(np.ceil((stats.norm.ppf(1 - alpha / 2) * sd / eps) ** 2))


def bootstrap_ci(x, stat=np.mean, B=2000, alpha=0.05, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    boots = np.array([stat(x[rng.integers(0, len(x), len(x))]) for _ in range(B)])
    return dict(estimate=stat(x), lo=np.quantile(boots, alpha / 2),
                hi=np.quantile(boots, 1 - alpha / 2), se=boots.std(ddof=1))


def bootstrap_mse(x, stat, B=2000, seed=0):
    """MSE ~ mean over bootstrap samples of (stat(x*) - stat(x))^2."""
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    t0 = stat(x)
    return float(np.mean([(stat(x[rng.integers(0, len(x), len(x))]) - t0) ** 2 for _ in range(B)]))


def one_sample_t(x, mu0):
    r = stats.ttest_1samp(x, mu0)
    return dict(t=r.statistic, p=r.pvalue)


def paired_t(x, y):
    r = stats.ttest_rel(x, y)
    return dict(t=r.statistic, p=r.pvalue, mean_diff=float(np.mean(np.asarray(x) - np.asarray(y))))


def welch_t(x, y):
    r = stats.ttest_ind(x, y, equal_var=False)
    return dict(t=r.statistic, p=r.pvalue, mean_diff=float(np.mean(x) - np.mean(y)))


def wilcoxon_paired(x, y):
    r = stats.wilcoxon(x, y)
    return dict(W=r.statistic, p=r.pvalue)


def ks_2sample(x, y):
    r = stats.ks_2samp(x, y)
    return dict(D=r.statistic, p=r.pvalue)


def mann_whitney(x, y):
    r = stats.mannwhitneyu(x, y)
    return dict(U=r.statistic, p=r.pvalue)
