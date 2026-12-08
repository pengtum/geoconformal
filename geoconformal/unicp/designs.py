"""Sampling designs on a finite map, the training/calibration split that inherits them, and the
exact coverage law of a simple random audit (to size an audit before running it)."""
import numpy as np


def srswor(N, n, rng):
    """Simple random sample of n of N units, without replacement."""
    return rng.choice(N, n, replace=False)


def poisson(pi, rng):
    """Poisson sample: unit k enters independently with probability pi[k]."""
    return np.flatnonzero(rng.random(len(pi)) < pi)


def cps(ptil, n, rng):
    """Conditional Poisson (rejective) sample of size n with working probabilities ptil."""
    while True:
        Z = rng.random(len(ptil)) < ptil
        if Z.sum() == n:
            return np.flatnonzero(Z)


def cps_inclusion(ptil, n):
    """Exact first-order inclusion probabilities of a conditional Poisson sample of size n, by prefix
    and suffix elementary symmetric polynomials (rescaled for numerical range)."""
    ptil = np.asarray(ptil, float)
    r = ptil / (1 - ptil); N = len(r); r = r * n / (np.e * r.sum())
    pre = np.zeros((N + 1, n + 1)); pre[0, 0] = 1
    for i in range(N):
        pre[i + 1] = pre[i]; pre[i + 1, 1:] += r[i] * pre[i, :-1]
    suf = np.zeros((N + 2, n + 1)); suf[N + 1, 0] = suf[N, 0] = 1
    for i in range(N - 1, -1, -1):
        suf[i] = suf[i + 1]; suf[i, 1:] += r[i] * suf[i + 1, :-1]
    en = pre[N, n]
    return np.array([r[k] * (pre[k, :n] @ suf[k + 1, :n][::-1]) / en for k in range(N)])


def stratified(strata, alloc, rng):
    """Stratified simple random sample with alloc[h] units from stratum h."""
    strata = np.asarray(strata)
    return np.concatenate([rng.choice(np.flatnonzero(strata == h), alloc[h], replace=False)
                           for h in np.unique(strata)])


def split(L, rng, frac=0.5, strata=None, clusters=None):
    """Training / calibration split that inherits the design: a fixed-size simple random split of
    the observed units L, within each stratum, or by whole clusters. Returns (train, calib)."""
    L = np.asarray(L)
    if clusters is not None:
        clusters = np.asarray(clusters)
        ub = np.unique(clusters[L]); tb = rng.choice(ub, int(round(frac * len(ub))), replace=False)
        tr = np.isin(clusters[L], tb)
        return L[tr], L[~tr]
    if strata is not None:
        strata = np.asarray(strata)
        tr = np.zeros(len(L), bool)
        for h in np.unique(strata[L]):
            idx = np.flatnonzero(strata[L] == h)
            tr[rng.choice(idx, int(round(frac * len(idx))), replace=False)] = True
        return L[tr], L[~tr]
    perm = rng.permutation(len(L)); k = int(round(frac * len(L)))
    return L[perm[:k]], L[perm[k:]]


# ------------------------------------------------------------------ audits
def audit_coverage_tail(ns, m, alpha, eps):
    """P(coverage of the m unaudited units < 1 - alpha - eps) for a simple random audit of n units
    (n in `ns`) among n + m, with a score fixed before the audit and the common cutoff given by the
    ceil((n + 1)(1 - alpha))-th audited score. The covered count is then beta-binomial for distinct
    scores (Vovk 2012; Marques 2025); this evaluates its exact tail. m=None gives the Beta limit."""
    from scipy.stats import beta, hypergeom
    ns = np.atleast_1d(ns); t = 1 - alpha - eps
    k = np.ceil((ns + 1) * (1 - alpha)).astype(int); ok = k <= ns
    out = np.zeros(len(ns))
    if m is None:
        out[ok] = beta.cdf(t, k[ok], ns[ok] + 1 - k[ok])
        return out
    cmax = int(np.ceil(m * t - 1e-9)) - 1
    if cmax < 0:
        return out
    draws = np.minimum(k + cmax, ns + m)
    out[ok] = 1 - hypergeom.cdf(k[ok] - 1, ns[ok] + m, ns[ok], draws[ok])
    return out


def audit_size(alpha, eps, delta, m, nmax=20000):
    """Smallest audit size n such that every audit of at least n units has
    P(coverage < 1 - alpha - eps) <= delta, for a region with m unaudited units (m=None: large region)."""
    ns = np.arange(1, nmax + 1)
    bad = np.flatnonzero(audit_coverage_tail(ns, m, alpha, eps) > delta)
    if len(bad) == 0:
        return 1
    return np.nan if bad[-1] + 1 >= nmax else int(ns[bad[-1]] + 1)
