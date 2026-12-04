"""
Park crowding as a stochastic differential equation (Stochastic Systems / SDE lecture).

X(t) is the log 'crowding level' of the park: sunny spells, a parade ending,
a group of school buses arriving... It is mean-reverting, so we model it as an
Ornstein-Uhlenbeck process

    dX = -theta X dt + sigma dW,        stationary law N(0, sigma^2 / (2 theta))

and solve it with Euler-Maruyama on a grid of step h:

    X_{j+1} = X_j - theta X_j h + sigma sqrt(h) Z_j,       Z_j ~ N(0,1)  (Box-Muller)

The Euler-Maruyama chain is an AR(1) process with its own stationary variance
v_h = sigma^2 h / (1 - (1 - theta h)^2)  (-> sigma^2/(2 theta) as h -> 0).
We start X_0 ~ N(0, v_h), so the simulated path is exactly stationary, and the
crowding multiplies the ride's arrival rate by exp(X - v_h/2), whose mean is
exactly 1 (lognormal mean). Crowding therefore adds noise but does not change the
expected number of visitors, which keeps the control variate's mean exact.

Also here: a plain random walk S_N = sum of +-1 steps, the discrete starting point
of the SDE lecture (E[S_N] = 0, Var[S_N] = N), used only in check_model.py.
"""
import numpy as np

import variates


def stationary_sd(theta, sigma):
    return sigma / np.sqrt(2.0 * theta)


def ou_euler_maruyama(stream, theta, sigma, t_end, h=1.0, x0=None):
    """Returns (grid t_0..t_n, path X_0..X_n). x0=None starts from the stationary law."""
    n = int(np.ceil(t_end / h))
    z = variates.normal(stream, n + 1)
    x = np.empty(n + 1)
    x[0] = np.sqrt(em_stationary_variance(theta, sigma, h)) * z[0] if x0 is None else x0
    a, b = 1.0 - theta * h, sigma * np.sqrt(h)
    for j in range(n):
        x[j + 1] = a * x[j] + b * z[j + 1]
    return np.arange(n + 1) * h, x


def ou_exact_moments(theta, sigma, x0, t):
    """Exact OU solution: X(t) | X(0)=x0 ~ N(x0 e^{-theta t}, s^2 (1 - e^{-2 theta t}))."""
    e = np.exp(-theta * t)
    return x0 * e, stationary_sd(theta, sigma) ** 2 * (1 - e * e)


def em_stationary_variance(theta, sigma, h):
    """Stationary variance of the Euler-Maruyama chain itself:
    sigma^2 h / (1 - (1 - theta h)^2) -> sigma^2/(2 theta) as h -> 0 (discretisation bias)."""
    return sigma**2 * h / (1.0 - (1.0 - theta * h) ** 2)


def crowding_multiplier(x, theta, sigma, h=1.0):
    """exp(X - v_h/2): mean exactly 1 under the stationary law of the EM chain."""
    return np.exp(x - 0.5 * em_stationary_variance(theta, sigma, h))


def random_walk(stream, n_steps, n_walkers):
    """Simple symmetric random walk, +-1 steps. Returns S_N for each walker."""
    steps = np.where(stream.uniform((n_walkers, n_steps)) < 0.5, -1, 1)
    return steps.sum(axis=1)
