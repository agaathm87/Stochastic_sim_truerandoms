"""
Random numbers for the theme-park digital twin.

Every random quantity in the model is built from uniforms U ~ U(0,1) that come
from a `Stream`. A stream can be driven by

  * our own linear congruential generator (LCG), written from scratch, or
  * NumPy's PCG64 (the reference generator used in Assignments 1 and 2),

so we can show that the model's answers do not depend on which (good) generator
is used, and test the LCG with the uniformity / independence tests from the
Random Numbers lecture.

Streams are split per model component (arrivals, FastPass flags, breakdowns,
crowding noise, ...). That is what makes common random numbers (CRN) work: two
scenarios that share a seed see the *same* arrival stream even if one of them
uses more breakdown draws than the other.

A stream can also be *antithetic*: it then returns 1 - U instead of U (and -Z
instead of Z for normals), which is all that antithetic sampling needs.
"""
import numpy as np
from scipy import stats

SEED = 20261207                      # deadline date; fixed so every run is reproducible
COMPONENTS = ("daytype", "crowding", "arrivals", "fastpass", "breakdowns", "repairs")


# ---------------------------------------------------------------------------
# 1. Linear congruential generator  X_{n+1} = (a X_n + c) mod m,  U_n = X_n / m
# ---------------------------------------------------------------------------
class LCG:
    """Mixed LCG. Defaults: a = 1103515245, c = 12345, m = 2^31 (the 'ANSI C'
    constants from the Random Numbers lecture). With m a power of 2, c odd and
    a = 1 mod 4 the Hull-Dobell theorem gives the full period m."""

    def __init__(self, seed=1, a=1103515245, c=12345, m=2**31):
        self.a, self.c, self.m = int(a), int(c), int(m)
        self.state = int(seed) % self.m

    def integers(self, n):
        out = np.empty(n, dtype=np.int64)
        x, a, c, m = self.state, self.a, self.c, self.m
        for i in range(n):
            x = (a * x + c) % m
            out[i] = x
        self.state = x
        return out

    def random(self, size=None):
        n = 1 if size is None else int(np.prod(size))
        u = (self.integers(n) + 0.5) / self.m          # +0.5 keeps U strictly inside (0,1)
        return u[0] if size is None else u.reshape(size)


def cycle_length(seed, a, c, m, max_steps=10**7):
    """Run an LCG until a state repeats. Returns (tail length, cycle length):
    the number of states before the cycle starts and the number of distinct
    states in the repeating cycle (do not assume every state is visited)."""
    seen = {}
    x = seed % m
    for n in range(max_steps):
        if x in seen:
            return seen[x], n - seen[x]
        seen[x] = n
        x = (a * x + c) % m
    raise RuntimeError("no repeat found within max_steps")


# ---------------------------------------------------------------------------
# 2. Stream: one source of uniforms (+ antithetic switch)
# ---------------------------------------------------------------------------
class Stream:
    """Uniform source used by variates.py.  kind = 'pcg64' or 'lcg'."""

    def __init__(self, seed, kind="pcg64", antithetic=False):
        self.kind, self.antithetic = kind, antithetic
        if kind == "pcg64":
            self._gen = np.random.default_rng(seed)
        elif kind == "lcg":
            self._gen = LCG(seed)
        else:
            raise ValueError(kind)

    def uniform(self, size=None):
        u = self._gen.random(size)
        if self.kind == "pcg64":                       # PCG64 can return exactly 0
            u = np.where(u == 0.0, 0.5 / 2**53, u)
        return 1.0 - u if self.antithetic else u


def make_streams(seed=SEED, kind="pcg64", antithetic=False):
    """One independent Stream per model component (SeedSequence.spawn, as in A2).
    Same seed -> same streams -> common random numbers across scenarios."""
    children = np.random.SeedSequence(seed).spawn(len(COMPONENTS))
    if kind == "lcg":                                  # LCG needs a single integer seed
        seeds = [int(c.generate_state(1)[0]) for c in children]
    else:
        seeds = children
    return {name: Stream(s, kind, antithetic) for name, s in zip(COMPONENTS, seeds)}


def replication_seeds(n, seed=SEED):
    """n independent integer seeds, one per replication (day)."""
    return [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(seed).spawn(n)]


# ---------------------------------------------------------------------------
# 3. Tests of uniformity and independence (Random Numbers lecture)
# ---------------------------------------------------------------------------
def chi_square_uniform(u, bins=20):
    """Chi-square goodness-of-fit of U(0,1) with equal-width bins. Returns (stat, p)."""
    obs, _ = np.histogram(u, bins=bins, range=(0, 1))
    exp = len(u) / bins
    stat = ((obs - exp) ** 2 / exp).sum()
    return stat, stats.chi2.sf(stat, bins - 1)


def ks_uniform(u):
    """Kolmogorov-Smirnov test against U(0,1). Returns (D, p)."""
    r = stats.kstest(u, "uniform")
    return r.statistic, r.pvalue


def lag_correlation(u, k):
    """Sample correlation between x[i] and x[i+k] (the 'counterfeit stream' test).
    For independent uniforms it is ~ N(0, 1/n)."""
    return np.corrcoef(u[:-k], u[k:])[0, 1]


def serial_pairs_test(u, cells=10):
    """2-D serial test: chi-square on non-overlapping pairs (u_2i, u_2i+1) in a
    cells x cells grid. Catches ordering patterns a histogram cannot see."""
    pairs = u[: len(u) // 2 * 2].reshape(-1, 2)
    h, _, _ = np.histogram2d(pairs[:, 0], pairs[:, 1], bins=cells, range=[[0, 1], [0, 1]])
    exp = len(pairs) / cells**2
    stat = ((h - exp) ** 2 / exp).sum()
    return stat, stats.chi2.sf(stat, cells**2 - 1)


def runs_up_down(u):
    """Runs-up-and-down test: number of runs R ~ N((2n-1)/3, (16n-29)/90). Returns (z, p)."""
    s = np.sign(np.diff(u))
    runs = 1 + np.count_nonzero(s[1:] != s[:-1])
    n = len(u)
    z = (runs - (2 * n - 1) / 3) / np.sqrt((16 * n - 29) / 90)
    return z, 2 * stats.norm.sf(abs(z))
