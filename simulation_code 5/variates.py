"""
Random variate generation from uniforms (Random Variate Generation lecture).

All functions take a `Stream` (random_numbers.py) and use only its uniforms, so
the same code runs on our LCG or on PCG64, and antithetic streams work
automatically.

  exponential   inverse transform        X = -mean * ln(U)
  lomax         inverse transform        X = scale * (U^(-1/alpha) - 1)   (heavy tail)
  normal        Box-Muller               Z = sqrt(-2 ln U1) cos(2 pi U2)
  gamma_ar      acceptance-rejection     Exp(mean=k) envelope for Gamma(k, 1), k >= 1
  bernoulli     inverse transform        1{U < p}
  poisson       inverse transform        smallest x with F(x) >= U
  shuffle       Fisher-Yates             uniform random permutation
  nhpp_thinning Lewis-Shedler thinning   non-homogeneous Poisson process
"""
import math
import numpy as np


def exponential(stream, mean, size):
    return -mean * np.log(stream.uniform(size))


def lomax(stream, scale, alpha, size):
    """Pareto type II: P(X > x) = (1 + x/scale)^(-alpha). Mean scale/(alpha-1) for alpha > 1;
    infinite variance for alpha <= 2 (Levy-flight-like heavy tail)."""
    return scale * (stream.uniform(size) ** (-1.0 / alpha) - 1.0)


def normal(stream, size):
    """Standard normals by Box-Muller (cos branch only, so one pair of uniforms per Z).
    Antithetic stream -> returns -Z of the original pair, the antithetic partner."""
    n = int(np.prod(size))
    s = stream
    flip = getattr(s, "antithetic", False)
    if flip:                                   # undo 1-U so the pair is the original one
        s.antithetic = False
    u1, u2 = s.uniform(n), s.uniform(n)
    s.antithetic = flip
    z = np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)
    return (-z if flip else z).reshape(size)


def gamma_ar(stream, shape, scale, size, return_rate=False):
    """Gamma(shape k >= 1, scale) by acceptance-rejection.
    Target f(x) = x^(k-1) e^(-x) / Gamma(k); envelope g = Exp(mean k).
    M = sup f/g = k^k e^(1-k) / Gamma(k); accept if U <= f/(M g) = (x/k)^(k-1) exp(-(x-k)(1-1/k)).
    Acceptance probability 1/M (return_rate=True also returns the observed acceptance rate)."""
    k = float(shape)
    if k < 1:
        raise ValueError("gamma_ar needs shape >= 1")
    out = np.empty(size)
    filled, tries, accepted = 0, 0, 0
    M = k**k * math.exp(1 - k) / math.gamma(k)
    while filled < size:
        m = int((size - filled) * M * 1.2) + 8          # propose a batch
        x = exponential(stream, k, m)
        u = stream.uniform(m)
        acc = x[u <= (x / k) ** (k - 1) * np.exp(-(x - k) * (1 - 1 / k))]
        accepted += len(acc)
        take = acc[: size - filled]
        out[filled: filled + len(take)] = take
        filled += len(take)
        tries += m
    out *= scale
    return (out, accepted / tries) if return_rate else out


def bernoulli(stream, p, size):
    return stream.uniform(size) < p


def poisson(stream, mean, size):
    """Inverse transform for the Poisson pmf (sequential search). Fine for small means."""
    u = stream.uniform(size)
    out = np.zeros(size, dtype=np.int64)
    p = math.exp(-mean)
    F = np.full(size, p)
    x = 0
    todo = u > F
    while todo.any():
        x += 1
        p *= mean / x
        F = F + p
        out[todo] = x
        todo = u > F
    return out


def shuffle(stream, items):
    """Fisher-Yates: for i = n-1 .. 1 swap a[i] with a[j], j uniform on {0..i}."""
    a = list(items)
    u = stream.uniform(max(len(a) - 1, 1))
    for t, i in enumerate(range(len(a) - 1, 0, -1)):
        j = int(u[t] * (i + 1))
        a[i], a[j] = a[j], a[i]
    return a


def nhpp_thinning(stream, rate_fn, rate_max, t_end):
    """Lewis-Shedler thinning on [0, t_end): candidates from a homogeneous Poisson
    process with rate rate_max (exponential gaps by inversion), each kept with
    probability rate_fn(t) / rate_max. Needs rate_fn(t) <= rate_max."""
    n_guess = int(rate_max * t_end * 1.2 + 10 * math.sqrt(rate_max * t_end) + 20)
    t = np.cumsum(exponential(stream, 1.0 / rate_max, n_guess))
    while t[-1] < t_end:                                # rarely needed
        t = np.concatenate([t, t[-1] + np.cumsum(exponential(stream, 1.0 / rate_max, n_guess))])
    t = t[t < t_end]
    keep = stream.uniform(len(t)) * rate_max <= rate_fn(t)
    return t[keep]
