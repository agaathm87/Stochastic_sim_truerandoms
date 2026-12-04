"""
Analytic queueing results used to validate the simulator (Discrete Event Simulation lecture).

1. Bulk-service queue (the rollercoaster without breakdowns, crowding or FastPass,
   with constant arrival rate lambda): trains with c seats leave every Delta minutes.
   Let R_k be the riders left behind by train k and A_k ~ Poisson(lambda Delta) the
   arrivals in between. Then

        R_{k+1} = max(R_k + A_k - c, 0)                      (a Lindley-type recursion, cf. A2)

   is a Markov chain; we solve its stationary distribution numerically. The number
   waiting at time u after a train is R + N(u), so its time average is E[R] + lambda Delta/2
   and Little's law gives the mean wait

        E[W] = E[R] / lambda + Delta / 2.                    Stable iff rho = lambda Delta / c < 1.

2. Pollaczek-Khintchine (A2), kept for reference / M/G/1 comparisons:
        W_q = rho / (1 - rho) * (1 + C_s^2) / 2 * E[S].

3. Fluid (deterministic) approximation of the time-varying day:
        Q'(t) = lambda(t) - mu   when Q > 0 or lambda(t) > mu,   mu = c / Delta,
   used to explain where the afternoon queue comes from.
"""
import numpy as np
from scipy import stats


def bulk_stationary(lam, c, delta, n_max=None):
    """Stationary distribution of R (riders left behind after a train)."""
    m = lam * delta
    if m >= c:
        raise ValueError("unstable: lambda * Delta >= c")
    if n_max is None:
        n_max = int(10 * c / (1 - m / c) + 50)
    a = stats.poisson.pmf(np.arange(n_max + c + 1), m)
    P = np.zeros((n_max + 1, n_max + 1))
    for r in range(n_max + 1):
        for j in range(len(a)):
            nxt = min(max(r + j - c, 0), n_max)
            P[r, nxt] += a[j]
    A = P.T - np.eye(n_max + 1)                       # solve pi P = pi, sum(pi) = 1
    A[-1, :] = 1.0
    b = np.zeros(n_max + 1)
    b[-1] = 1.0
    pi = np.linalg.solve(A, b)
    return np.clip(pi, 0, None) / np.clip(pi, 0, None).sum()


def bulk_mean_wait(lam, c, delta):
    """E[W] = E[R]/lambda + Delta/2 for the stationary bulk-service queue."""
    pi = bulk_stationary(lam, c, delta)
    return (np.arange(len(pi)) @ pi) / lam + delta / 2


def pk_wq(lam, mean_s, var_s):
    """Pollaczek-Khintchine mean wait in queue for M/G/1 (Assignment 2)."""
    rho = lam * mean_s
    return rho / (1 - rho) * (1 + var_s / mean_s**2) / 2 * mean_s


def fluid_queue(rate_fn, mu, t_end, h=0.5):
    """Euler solution of the fluid queue. Returns (t, Q(t), wait(t) ~ Q/mu)."""
    t = np.arange(0, t_end + h, h)
    q = np.zeros_like(t)
    lam = rate_fn(t)
    for j in range(len(t) - 1):
        q[j + 1] = max(q[j] + (lam[j] - mu) * h, 0.0)
    return t, q, q / mu
