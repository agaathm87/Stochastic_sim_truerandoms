"""
Assignment 1 - Monte Carlo volume of (sphere ∩ torus)
=====================================================

HOW THE METHOD WORKS (read this first)
--------------------------------------
We want V = volume of the region where a point is inside BOTH shapes.

1. Pick a box B that fully contains the intersection. Its volume |B| is easy.
2. Throw N points uniformly at random into B.
3. For each point compute an "indicator":  h = 1 if inside both shapes, else 0.
4. The fraction of hits estimates  V / |B|,  so
        V_hat = |B| * (hits / N) = |B| * mean(h)
5. Standard error (how uncertain V_hat is), since h is 0/1 (Bernoulli):
        p_hat = hits / N
        SE    = |B| * sqrt( p_hat * (1 - p_hat) / N )
   A 95% confidence interval is  V_hat ± 1.96 * SE.

Everything below is just this recipe, applied with different "point generators".

Run:  python mc_volume.py
"""

import numpy as np

N = 100_000          # recommended sample size from the assignment
SEED = 42            # fixed seed -> anyone re-running gets the same numbers


# ---------------------------------------------------------------------------
# 1. The two shapes, written exactly as the inequalities in the assignment
# ---------------------------------------------------------------------------
def inside_sphere(x, y, z, k):
    """x^2 + y^2 + z^2 <= k^2"""
    return x**2 + y**2 + z**2 <= k**2


def inside_torus(x, y, z, R, r, xc=0.0, yc=0.0, zc=0.0):
    """( sqrt((x-xc)^2 + (y-yc)^2) - R )^2 + (z-zc)^2 <= r^2"""
    rho = np.sqrt((x - xc)**2 + (y - yc)**2)   # distance from the torus axis
    return (rho - R)**2 + (z - zc)**2 <= r**2


def inside_both(pts, k, R, r, centre=(0.0, 0.0, 0.0)):
    """pts is an (N, 3) array. Returns an array of True/False, one per point."""
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    return inside_sphere(x, y, z, k) & inside_torus(x, y, z, R, r, *centre)


# ---------------------------------------------------------------------------
# 2. The bounding box
# ---------------------------------------------------------------------------
def tight_box(k, R, r, centre=(0.0, 0.0, 0.0)):
    """
    A box that surely contains the intersection:
      - the intersection is inside the sphere -> each coordinate in [-k, k]
      - it is inside the torus -> x,y within R+r of the torus centre,
                                  z within r of the torus centre
    Take the overlap of the two ranges on each axis.
    Returns (lower corner, upper corner) as two length-3 arrays.
    """
    c = np.asarray(centre, dtype=float)
    half = np.array([R + r, R + r, r])
    lo = np.maximum(-k, c - half)
    hi = np.minimum(k, c + half)
    return lo, hi


def box_volume(lo, hi):
    return float(np.prod(hi - lo))


# ---------------------------------------------------------------------------
# 3. Point generators: each returns N numbers in [0,1)^3 (the "unit cube").
#    We then stretch them into the box:  point = lo + (hi - lo) * u
# ---------------------------------------------------------------------------
def uniform_unit(n, rng):
    """Proper pseudo-random uniform numbers (NumPy's PCG64 generator)."""
    return rng.random((n, 3))


def logistic_unit(n, x0=(0.1234, 0.5678, 0.9012), m=3.8, burn_in=0):
    """
    Deterministic chaotic sequence  u_{n+1} = m * u_n * (1 - u_n), m = 3.8 (Equations doc),
    one independent sequence per coordinate, started from different X_0.
    This is NOT uniform: with m = 3.8 values stay in roughly [0.18, 0.95]
    and pile up near the edges. Q2 is about seeing what that does.
    """
    out = np.empty((n, 3))
    for j in range(3):
        x = x0[j]
        for _ in range(burn_in):            # optional: throw away the start
            x = m * x * (1 - x)
        for i in range(n):
            x = m * x * (1 - x)
            out[i, j] = x
    return out


def to_box(u, lo, hi):
    return lo + (hi - lo) * u


# ---------------------------------------------------------------------------
# 4. The plain Monte Carlo estimator (Q1, Q2, Q3a)
# ---------------------------------------------------------------------------
def mc_estimate(hits, vol_box):
    """hits: array of True/False. Returns (estimate, standard error)."""
    n = hits.size
    p_hat = hits.mean()
    est = vol_box * p_hat
    se = vol_box * np.sqrt(p_hat * (1 - p_hat) / n)
    return est, se


# ---------------------------------------------------------------------------
# 5. Mixture proposal (Q3b)
#    With probability p draw from the big box B, otherwise from a small box S
#    centred at the torus centre (0, 0, 0.1).
# ---------------------------------------------------------------------------
def mixture_sample(n, p, B, S, rng):
    """Returns the points and a flag saying which box each point came from."""
    from_B = rng.random(n) < p
    u = rng.random((n, 3))
    pts = np.where(from_B[:, None], to_box(u, *B), to_box(u, *S))
    return pts, from_B


def mixture_naive(hits, vol_B):
    """
    The 'obvious' estimate: pretend every point came uniformly from B.
    This is the FLAW: points from S land inside the intersection far more
    often, so the hit fraction is inflated and the volume is overestimated
    (unless p = 1).
    """
    return mc_estimate(hits, vol_B)


def mixture_weighted(pts, hits, p, B, S):
    """
    Correct (importance-weighted) estimate. The mixture density at a point x is
        q(x) = p / |B|  +  (1 - p) / |S| * [x in S]
    and the unbiased estimator is  V_hat = mean( h(x) / q(x) ).
    (The assignment says weights are optional; we show it to prove the flaw.)
    """
    vol_B, vol_S = box_volume(*B), box_volume(*S)
    lo_S, hi_S = S
    in_S = np.all((pts >= lo_S) & (pts <= hi_S), axis=1)
    q = p / vol_B + (1 - p) / vol_S * in_S
    w = hits / q
    est = w.mean()
    se = w.std(ddof=1) / np.sqrt(w.size)
    return est, se


# ---------------------------------------------------------------------------
# 6. Run everything and print a results table
# ---------------------------------------------------------------------------
CASES = {
    "Q1 case a": dict(k=1.0, R=0.75, r=0.4, centre=(0, 0, 0)),
    "Q1 case b": dict(k=1.0, R=0.5,  r=0.5, centre=(0, 0, 0)),
    "Q3 off-centre": dict(k=1.0, R=0.75, r=0.4, centre=(0, 0, 0.1)),
}


def mixture_boxes():
    """Q3b boxes from the team's Equations document:
    B = B_h = [-1,1]^2 x [-0.3,0.5] (|B| = 3.2),  S = [-1,1]^2 x [-0.2,0.4] (|S| = 2.4)."""
    c = CASES["Q3 off-centre"]
    B = tight_box(c["k"], c["R"], c["r"], c["centre"])
    S = (np.array([-1.0, -1.0, -0.2]), np.array([1.0, 1.0, 0.4]))
    return c, B, S


def run_case(name, sampler, rng=None, box=None):
    c = CASES[name]
    lo, hi = box if box is not None else tight_box(c["k"], c["R"], c["r"], c["centre"])
    u = sampler(N, rng) if rng is not None else sampler(N)
    pts = to_box(u, lo, hi)
    hits = inside_both(pts, c["k"], c["R"], c["r"], c["centre"])
    est, se = mc_estimate(hits, box_volume(lo, hi))
    return dict(case=name, box_lo=lo, box_hi=hi, vol_box=box_volume(lo, hi),
                est=est, se=se, hit_rate=hits.mean())


def main():
    rng = np.random.default_rng(SEED)
    rows = []

    # Q1: uniform pseudo-random sampling
    for name in ["Q1 case a", "Q1 case b"]:
        rows.append(("uniform", run_case(name, uniform_unit, rng)))

    # Q2: same cases, logistic map instead of a random number generator.
    # Run it in two boxes: the tight box and the full cube [-1,1]^3.
    # With a true uniform generator the box choice would not matter (only the
    # error would change). With the logistic map the ANSWER changes with the
    # box - a clear sign the method is biased.
    cube = (-np.ones(3), np.ones(3))
    for name in ["Q1 case a", "Q1 case b"]:
        rows.append(("logistic m=3.8", run_case(name, logistic_unit)))
        rows.append(("logistic m=3.8", run_case(name, logistic_unit, box=cube)))

    # Q3a: off-centre torus, uniform sampling
    rows.append(("uniform", run_case("Q3 off-centre", uniform_unit, rng)))

    print(f"{'case':15s} {'sampler':16s} {'box [lo]→[hi]':38s} {'|B|':>6s}"
          f" {'V_hat':>8s} {'SE':>8s} {'95% CI':>20s}")
    for sampler, r in rows:
        box = f"{np.round(r['box_lo'], 2)}→{np.round(r['box_hi'], 2)}"
        ci = f"[{r['est'] - 1.96 * r['se']:.3f}, {r['est'] + 1.96 * r['se']:.3f}]"
        print(f"{r['case']:15s} {sampler:16s} {box:38s} {r['vol_box']:6.3f}"
              f" {r['est']:8.4f} {r['se']:8.4f} {ci:>20s}")

    # Q3b: mixture proposal for several p (S as defined in the team's Equations document)
    c, B, S = mixture_boxes()
    print(f"\nQ3b mixture: B = {B[0]}→{B[1]} (|B|={box_volume(*B):.3f}), "
          f"S = {S[0]}→{S[1]} (|S|={box_volume(*S):.3f})")
    print(f"{'p':>5s} {'naive V':>9s} {'naive SE':>9s} {'weighted V':>11s} {'weighted SE':>12s}")
    for p in [1.0, 0.9, 0.7, 0.5, 0.3, 0.1]:
        pts, _ = mixture_sample(N, p, B, S, rng)
        hits = inside_both(pts, c["k"], c["R"], c["r"], c["centre"])
        nv, nse = mixture_naive(hits, box_volume(*B))
        wv, wse = mixture_weighted(pts, hits, p, B, S)
        print(f"{p:5.1f} {nv:9.4f} {nse:9.4f} {wv:11.4f} {wse:12.4f}")


if __name__ == "__main__":
    main()
