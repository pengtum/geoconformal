"""Checks for geoconformal.unicp (GeoUniCP).

1. Special cases: equal weights give split conformal prediction, and the target-centered Gaussian kernel
   reproduces the package's GeoCP engine exactly (with and without the +infinity atom).
2. Design-based validity on a fixed finite map, by repeated sampling: Poisson sample with odds weights,
   Poisson sample of whole clusters with the cluster atom (ratio form), and the randomized kernel.
3. The exact coverage law of a simple random audit, and the false discovery rate of CC-wBH screening.
4. The GeoUniCP estimator runs for every design and covers on average.

Run: python tests/test_unicp.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geoconformal import GeoConformalPrediction, GeoUniCP  # noqa: E402
from geoconformal.geocp.weights import spatial_kernel_weights, uniform_weights  # noqa: E402
from geoconformal.unicp import cluster, designs, engines, localizers, screening, weights  # noqa: E402

ALPHA = 0.1


def _check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    if not ok:
        raise AssertionError(name)


def _same(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.array_equal(np.isinf(a), np.isinf(b)) and np.allclose(a[np.isfinite(a)], b[np.isfinite(b)], atol=1e-12)


def map_population(N=400, seed=0):
    """A fixed map: spatially dependent outcomes and inclusion probabilities that are low where the
    model errs most, so that ignoring the design undercovers."""
    rng = np.random.default_rng(seed)
    s = rng.uniform(0, 10, (N, 2))
    field = np.sin(s[:, 0]) + np.cos(s[:, 1] / 2)
    err = (0.2 + 0.25 * s[:, 0]) * rng.standard_normal(N)
    y = field + err
    score = np.abs(err)                                   # a score fixed before sampling
    pi = np.clip(0.6 * np.exp(-0.35 * s[:, 0]), 0.05, 0.6)
    return s, y, score, pi


# ------------------------------------------------------------------ 1. special cases
def test_split_cp():
    rng = np.random.default_rng(1)
    S = rng.exponential(size=99)
    q = engines.quantile(S, np.ones(99), np.ones(5), ALPHA)
    k = int(np.ceil((99 + 1) * (1 - ALPHA)))
    gcp = GeoConformalPrediction(lambda x: np.zeros(len(x)), np.zeros((99, 1)), S, uniform_weights(), ALPHA)
    ref = gcp.conformalize(np.zeros((5, 1)), np.zeros(5), include_test_atom=True).uncertainty
    _check("equal weights give split CP", np.allclose(q, np.sort(S)[k - 1]) and _same(q, ref))


def test_geocp_setting():
    rng = np.random.default_rng(2)
    n, m, h = 120, 40, 1.3
    sc, st = rng.uniform(0, 10, (n, 2)), rng.uniform(0, 10, (m, 2))
    S = rng.exponential(size=n)
    gcp = GeoConformalPrediction(lambda x: np.zeros(len(x)), np.zeros((n, 1)), S, spatial_kernel_weights(sc, h), ALPHA)
    for atom in (False, True):
        ref = gcp.conformalize(np.zeros((m, 1)), np.zeros(m), coord_test=st, include_test_atom=atom).uncertainty
        level = None if atom else min(np.ceil((1 - ALPHA) * (n + 1)) / n, 1.0)
        q = engines.quantile(S, np.ones(n), np.ones(m), ALPHA, localizers.test_centered(sc, st, h, atom=atom), level=level)
        _check(f"GeoCP is a setting (atom={atom})", _same(q, ref))


# ------------------------------------------------------------------ 2. design-based validity
def test_poisson_validity(reps=2000):
    s, y, S, pi = map_population()
    N = len(y); w = weights.design_odds(pi); rng = np.random.default_rng(3)
    cov_w, cov_u = [], []
    for _ in range(reps):
        L = designs.poisson(pi, rng)
        T = np.setdiff1d(np.arange(N), L)
        if len(T) == 0 or len(L) < 4:
            continue
        _, C = designs.split(L, rng)
        cov_w.append(np.mean(S[T] <= engines.quantile(S[C], w[C], w[T], ALPHA)))
        cov_u.append(np.mean(S[T] <= engines.quantile(S[C], np.ones(len(C)), np.ones(len(T)), ALPHA)))
    mw, se = np.mean(cov_w), np.std(cov_w) / np.sqrt(len(cov_w))
    _check("Poisson sample, odds weights: mean coverage >= 0.90", mw >= 1 - ALPHA - 3 * se, f"{mw:.4f} (se {se:.4f})")
    _check("ignoring the design undercovers on this map", np.mean(cov_u) < 1 - ALPHA - 0.02, f"{np.mean(cov_u):.4f}")


def test_cluster_validity(reps=1500):
    s, y, S, pi_unit = map_population(N=2000, seed=4)
    cl = np.minimum(s[:, 0].astype(int), 9) * 10 + np.minimum(s[:, 1].astype(int), 9)   # 100 clusters of 1 x 1
    G = cl.max() + 1
    pi_g = np.clip(np.array([pi_unit[cl == g].mean() for g in range(G)]) + 0.3, 0.3, 0.8)
    w_g = weights.design_odds(pi_g)
    sizes = np.bincount(cl, minlength=G)
    rng = np.random.default_rng(5)
    miss, targets, inf_units = 0.0, 0.0, 0.0
    for _ in range(reps):
        sampled = np.flatnonzero(rng.random(G) < pi_g)
        if len(sampled) < 4:
            continue
        L = np.flatnonzero(np.isin(cl, sampled)); T = np.setdiff1d(np.arange(len(y)), L)
        _, C = designs.split(L, rng, clusters=cl)
        q = cluster.cluster_atom_quantile(S[C], cl[C], cl[T], sizes, ALPHA, w_cluster=w_g)
        miss += np.sum(S[T] > q); targets += len(T); inf_units += np.sum(~np.isfinite(q))
    ratio = miss / targets
    _check("Poisson sample of clusters, cluster atom: misses <= alpha * targets", ratio <= ALPHA + 0.005,
           f"{ratio:.4f}, infinite intervals {inf_units / targets:.3f}")
    _check("cluster test is informative (most intervals finite)", inf_units / targets < 0.2)


def test_rlcp_validity(reps=800):
    s, y, S, _ = map_population(N=300, seed=6)
    N = len(y); rng = np.random.default_rng(7)
    cov = []
    for _ in range(reps):
        L = designs.srswor(N, 105, rng); T = np.setdiff1d(np.arange(N), L)
        D, C = designs.split(L, rng)
        one = np.ones(N)
        loc = localizers.rlcp_plus(s[C], s[T], s[D], one[C], one[T], one[D], 20, rng)
        cov.append(np.mean(S[T] <= engines.quantile(S[C], one[C], one[T], ALPHA, loc)))
    m, se = np.mean(cov), np.std(cov) / np.sqrt(len(cov))
    _check("random sample, randomized kernel: mean coverage >= 0.90", m >= 1 - ALPHA - 3 * se, f"{m:.4f} (se {se:.4f})")


# ------------------------------------------------------------------ 3. audit law and screening
def test_audit_law(reps=20000):
    n, m, eps = 20, 60, 0.05
    rng = np.random.default_rng(8)
    k = int(np.ceil((n + 1) * (1 - ALPHA)))
    low = 0
    for _ in range(reps):
        u = rng.permutation(n + m)                        # ranks of distinct scores; the first n are audited
        cut = np.sort(u[:n])[k - 1]
        low += np.mean(u[n:] <= cut) < 1 - ALPHA - eps
    exact = float(designs.audit_coverage_tail([n], m, ALPHA, eps)[0])
    sim = low / reps
    _check("audit coverage law matches simulation", abs(sim - exact) < 4 * np.sqrt(exact * (1 - exact) / reps) + 1e-3,
           f"exact {exact:.4f}, simulated {sim:.4f}")
    _check("audit size is finite and monotone", designs.audit_size(ALPHA, 0.05, 0.1, 300) >= designs.audit_size(ALPHA, 0.08, 0.1, 300))


def test_screening_fdr(reps=300, q=0.2):
    rng0 = np.random.default_rng(9)
    N = 160
    s = rng0.uniform(0, 10, (N, 2))
    center = np.sin(s[:, 0])
    y = center + 0.5 * rng0.standard_normal(N)
    pi = np.clip(0.55 * np.exp(-0.2 * s[:, 0]), 0.08, 0.55)
    w = weights.design_odds(pi); c = 0.5
    rng = np.random.default_rng(10)
    fdp, n_rej = [], 0
    for _ in range(reps):
        L = designs.poisson(pi, rng); T = np.setdiff1d(np.arange(N), L)
        if len(T) == 0 or len(L) < 4:
            continue
        _, C = designs.split(L, rng)
        V, Vhat = screening.clip_scores(y[C], center[C], center[T], c)
        rej = screening.cc_wbh(V, w[C], Vhat, w[T], q, id_cal=C, id_test=T)
        n_rej += rej.sum()
        fdp.append(np.sum(rej & (y[T] <= c)) / max(rej.sum(), 1))
    f, se = np.mean(fdp), np.std(fdp) / np.sqrt(len(fdp))
    _check("CC-wBH under a Poisson sample: FDR <= q", f <= q + 3 * se, f"FDR {f:.4f} (se {se:.4f}), rejections {n_rej}")


# ------------------------------------------------------------------ 4. the estimator
def test_estimator(reps=10):
    from sklearn.linear_model import LinearRegression
    rng = np.random.default_rng(11)
    N = 900
    s = rng.uniform(0, 10, (N, 2)); X = np.c_[rng.standard_normal((N, 2)), s]
    y = X[:, 0] + np.sin(s[:, 0]) + (0.3 + 0.1 * s[:, 0]) * rng.standard_normal(N)
    pi = np.clip(0.6 * np.exp(-0.3 * s[:, 0]), 0.05, 0.6)
    cov = []
    for r in range(reps):
        L = designs.poisson(pi, np.random.default_rng(100 + r)); T = np.setdiff1d(np.arange(N), L)
        res = GeoUniCP(design="poisson", score="studentized", mean_model=LinearRegression(), seed=r).fit(
            X[L], y[L], s[L], pi=pi[L]).predict(X[T], s[T], pi=pi[T])
        cov.append(res.coverage(y[T]))
    _check("estimator, Poisson design: mean coverage near 0.90", np.mean(cov) >= 0.86, f"{np.mean(cov):.3f} over {reps} draws")
    L = designs.srswor(N, 300, rng); T = np.setdiff1d(np.arange(N), L)
    strata = (s[:, 0] > 5).astype(int)
    cl = np.minimum(s[:, 0].astype(int), 9) * 10 + np.minimum(s[:, 1].astype(int), 9)
    Lc = np.flatnonzero(np.isin(cl, rng.choice(100, 40, replace=False))); Tc = np.setdiff1d(np.arange(N), Lc)
    runs = {
        "random, geo score": GeoUniCP().fit(X[L], y[L], s[L]).predict(X[T], s[T]),
        "random, kernel": GeoUniCP(score="studentized", kappa=20).fit(X[L], y[L], s[L]).predict(X[T], s[T]),
        "stratified": GeoUniCP(design="stratified", score="studentized").fit(X[L], y[L], s[L], strata=strata[L]).predict(X[T], s[T], strata=strata[T]),
        "cluster": GeoUniCP(design="cluster", score="studentized").fit(X[Lc], y[Lc], s[Lc], clusters=cl[Lc]).predict(X[Tc], s[Tc], clusters=cl[Tc]),
        "audit": GeoUniCP(design="audit", score="studentized").fit(X[L[:200]], y[L[:200]], s[L[:200]], audit=(X[L[200:]], y[L[200:]], s[L[200:]])).predict(X[T], s[T]),
    }
    for name, res in runs.items():
        ok = len(res.lower) == len(res.upper) and np.all(res.lower <= res.upper)
        _check(f"estimator runs: {name}", ok, repr(res))
    flags = GeoUniCP(design="poisson", score="studentized").fit(X[L], y[L], s[L], pi=pi[L]).screen(X[T], s[T], c=1.0, q=0.2, pi=pi[T])
    _check("estimator screening returns a mask", flags.dtype == bool and len(flags) == len(T), f"{int(flags.sum())} flagged")


if __name__ == "__main__":
    for t in (test_split_cp, test_geocp_setting, test_poisson_validity, test_cluster_validity, test_rlcp_validity,
              test_audit_law, test_screening_fdr, test_estimator):
        t()
    print("All GeoUniCP checks passed.")
