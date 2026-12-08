"""The regression-kriged score of GeoUniCP: locality goes into the score.

    z(y) = (y - c(x, s)) / t(x, s)
    S(y) = max(z_lo(x) - z, z - z_hi(x)) / w(x),   interval = c + t * [z_lo - q w, z_hi + q w]

  c = mu(x) + sigma(x) m(s)   m: local kriging of the training fold's out-of-fold standardized residuals
  t                           random-forest scale of the residuals after kriging, with the kriging variance as a feature
  z_lo, z_hi                  shallow quantile models of z (levels alpha/2 and 1 - alpha/2); w = z_hi - z_lo

Everything is fitted on the training fold, so the score is fixed given the training fold and the guarantee of the
observation design holds as it stands. A wrong covariance or a poor quantile model costs width, not validity.

Guard. The kriging, and then the residual quantiles on top of it, are each kept only if they lower the interval score on
the training fold (by more than `guard_z` standard errors of the paired difference; 0 by default), cross-fitted over the
same folds as the residuals and weighted by the exchange weights. With neither upgrade the score is exactly the
studentized score |y - mu| / sigma. Cluster samples with fewer than `min_groups` training clusters stay studentized,
because a cross-fitted comparison over so few clusters cannot be trusted.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import solve_triangular
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from .scores import _default_mean_model, rf_scale_model


@dataclass
class GeoScore:
    """The fitted score on the `targets` passed to `fit_geo_score` (arrays aligned with targets)."""
    center: np.ndarray
    scale: np.ndarray
    z_lo: np.ndarray
    z_hi: np.ndarray
    z_w: np.ndarray
    info: dict = field(default_factory=dict)

    def _sel(self, idx):
        if idx is None:
            return self.center, self.scale, self.z_lo, self.z_hi, self.z_w
        return self.center[idx], self.scale[idx], self.z_lo[idx], self.z_hi[idx], self.z_w[idx]

    def scores(self, y, idx=None):
        """S for outcomes y at targets[idx] (all targets if idx is None)."""
        c, t, lo, hi, w = self._sel(idx)
        z = (np.asarray(y, float) - c) / t
        return np.maximum(lo - z, z - hi) / w

    def interval(self, q, idx=None):
        """(lower, upper) for thresholds q. Empty when q is below -1/2 of the quantile spread (lower > upper)."""
        c, t, lo, hi, w = self._sel(idx)
        q = np.asarray(q, float)
        return c + t * (lo - q * w), c + t * (hi + q * w)

    def width(self, q, idx=None):
        lower, upper = self.interval(q, idx)
        return np.maximum(upper - lower, 0.0)


def fit_covariance(coords, e, rng, nmax=800):
    """Exponential covariance with nugget for unit-variance residuals, by profile likelihood on a grid. (range, nugget share);
    nugget 1.0 means no spatial correlation was found."""
    idx = rng.permutation(len(e))[:nmax]
    c, z = np.asarray(coords)[idx], np.asarray(e)[idx]
    D = cdist(c, c)
    n = len(z)
    if n < 10 or not (D > 0).any():
        return 1.0, 1.0
    dmax = np.quantile(D[D > 0], 0.95)
    best = (-0.5 * n * np.log(z @ z / n), dmax, 1.0)
    for rg in dmax * np.array([0.01, 0.02, 0.05, 0.1, 0.2, 0.4]):
        R = np.exp(-D / rg)
        for nu in (0.1, 0.25, 0.5, 0.75, 0.9):
            L = np.linalg.cholesky((1 - nu) * R + nu * np.eye(n))
            u = solve_triangular(L, z, lower=True)
            ll = -0.5 * n * np.log(u @ u / n) - np.log(np.diag(L)).sum()
            if ll > best[0]:
                best = (ll, rg, nu)
    return best[1], best[2]


def local_kriging(s_src, e_src, s_tgt, rg, nu, k=64, loo=False, chunk=1500):
    """Simple kriging of unit-variance residuals on the k nearest source units: mean and variance ratio at each target.
    loo: targets are the sources themselves and each leaves itself out."""
    s_src, s_tgt, e_src = np.asarray(s_src, float), np.asarray(s_tgt, float), np.asarray(e_src, float)
    n_t = len(s_tgt)
    k = min(k, len(s_src) - int(loo))
    if nu >= 1.0 or k < 1:
        return np.zeros(n_t), np.ones(n_t)
    dist, idx = cKDTree(s_src).query(s_tgt, k=k + int(loo))
    dist, idx = dist.reshape(n_t, -1), idx.reshape(n_t, -1)
    if loo:
        keep = idx != np.arange(n_t)[:, None]
        keep[~(~keep).any(1), -1] = False                # a duplicate location displaced the unit itself
        idx, dist = idx[keep].reshape(n_t, k), dist[keep].reshape(n_t, k)
    m, v = np.empty(n_t), np.empty(n_t)
    eye = np.eye(k)
    for a in range(0, n_t, chunk):
        b = min(n_t, a + chunk)
        pts = s_src[idx[a:b]]
        D = np.sqrt(((pts[:, :, None, :] - pts[:, None, :, :]) ** 2).sum(-1))
        K = (1 - nu) * np.exp(-D / rg) + nu * eye
        kt = (1 - nu) * np.exp(-dist[a:b] / rg)
        G = np.linalg.solve(K, kt[..., None])[..., 0]
        m[a:b] = (G * e_src[idx[a:b]]).sum(1)
        v[a:b] = 1 - (G * kt).sum(1)
    return m, v


def _quantile_models(X_tr, z_tr, X_t, alpha, seed):
    """Shallow quantile models of a studentized residual: the asymmetry varies slowly."""
    from sklearn.ensemble import HistGradientBoostingRegressor as H
    ms = max(20, len(z_tr) // 50)
    q = [H(loss="quantile", quantile=t, max_iter=80, learning_rate=0.05, max_depth=3, min_samples_leaf=ms,
           random_state=seed).fit(X_tr, z_tr).predict(X_t) for t in (alpha / 2, 1 - alpha / 2)]
    lo, hi = np.minimum(*q), np.maximum(*q)
    return lo, hi, np.maximum(hi - lo, 0.2)


def _folds(n, n_folds, rng, groups=None):
    """Positions 0..n-1 split into folds; with groups, each group stays whole in one fold."""
    if groups is None:
        return np.array_split(rng.permutation(n), n_folds)
    ug = np.unique(groups)
    n_folds = min(n_folds, len(ug))
    if n_folds < 2:
        return []
    assign = dict(zip(rng.permutation(ug), np.arange(len(ug)) % n_folds))
    lab = np.array([assign[g] for g in groups])
    return [np.flatnonzero(lab == f) for f in range(n_folds)]


def _weighted_quantile(S, w, level):
    o = np.argsort(S)
    cw = np.cumsum(w[o])
    return S[o][min(np.searchsorted(cw, level * cw[-1]), len(S) - 1)]


def _interval_scores(r, c, t, lo, hi, w, weights, alpha):
    """Unit interval scores of one form on cross-fitted pieces, at the one threshold that gives weighted coverage 1 - alpha."""
    z = (r - c) / t
    q = _weighted_quantile(np.maximum(lo - z, z - hi) / w, weights, 1 - alpha)
    lower, upper = c + t * (lo - q * w), c + t * (hi + q * w)
    return np.maximum(upper - lower, 0) + (2 / alpha) * (np.maximum(lower - r, 0) + np.maximum(r - upper, 0))


def _improves(new, base, weights, guard_z):
    """Is the weighted mean interval score lower by more than guard_z standard errors of the paired difference?"""
    d = new - base
    tot = weights.sum()
    mean = (weights * d).sum() / tot
    se = np.sqrt(((weights * (d - mean)) ** 2).sum()) / tot
    return bool(mean < -guard_z * se), float(mean / (weights * base).sum() * tot), float(mean / se) if se > 0 else 0.0


def _guard(X, r, sig, s, folds, rg, nu, scale_factory, alpha, weights, guard_z, k, seed, try_krige, try_quant):
    """Cross-fitted comparison on the training fold. Every model in a fold sees only the other folds. Returns the switches."""
    n = len(r)
    pieces = {key: [np.empty(n) for _ in range(5)] for key in ("plain", "krige", "quant", "both")}
    done = np.zeros(n, bool)
    for f, b in enumerate(folds):
        a = np.setdiff1d(np.arange(n), b)
        if len(a) < 10 or len(b) == 0:
            continue
        floor0 = 0.1 * np.abs(r[a]).mean()
        Sm0 = scale_factory().fit(X[a], np.abs(r[a]))
        t0_a, t0_b = np.maximum(Sm0.predict(X[a]), floor0), np.maximum(Sm0.predict(X[b]), floor0)
        none = (np.zeros(len(b)), np.zeros(len(b)), np.ones(len(b)))
        for key, vals in (("plain", (np.zeros(len(b)), t0_b) + none),):
            for arr, val in zip(pieces[key], vals):
                arr[b] = val
        if try_quant:
            lo, hi, w = _quantile_models(X[a], r[a] / t0_a, X[b], alpha, seed + f)
            for arr, val in zip(pieces["quant"], (np.zeros(len(b)), t0_b, lo, hi, w)):
                arr[b] = val
        if try_krige:
            e = r / sig
            m_a, v_a = local_kriging(s[a], e[a], s[a], rg, nu, k=k, loo=True)
            m_b, v_b = local_kriging(s[a], e[a], s[b], rg, nu, k=k)
            r2 = r[a] - sig[a] * m_a
            floor1 = 0.1 * np.abs(r2).mean()
            Sm1 = scale_factory().fit(np.c_[X[a], v_a], np.abs(r2))
            t1_a, t1_b = np.maximum(Sm1.predict(np.c_[X[a], v_a]), floor1), np.maximum(Sm1.predict(np.c_[X[b], v_b]), floor1)
            c_b = sig[b] * m_b
            for arr, val in zip(pieces["krige"], (c_b, t1_b) + none):
                arr[b] = val
            if try_quant:
                lo, hi, w = _quantile_models(X[a], r2 / t1_a, X[b], alpha, seed + f)
                for arr, val in zip(pieces["both"], (c_b, t1_b, lo, hi, w)):
                    arr[b] = val
        done[b] = True
    if done.sum() < 10:
        return False, False, {}
    wt = weights[done]
    IS = {}
    for key in pieces:
        if (key in ("krige", "both") and not try_krige) or (key in ("quant", "both") and not try_quant):
            continue
        c, t, lo, hi, w = (arr[done] for arr in pieces[key])
        IS[key] = _interval_scores(r[done], c, t, lo, hi, w, wt, alpha)
    use_k, gain_k, z_k = (_improves(IS["krige"], IS["plain"], wt, guard_z) if try_krige else (False, 0.0, 0.0))
    base, target = ("krige", "both") if use_k else ("plain", "quant")
    use_q, gain_q, z_q = (_improves(IS[target], IS[base], wt, guard_z) if try_quant else (False, 0.0, 0.0))
    return use_k, use_q, dict(gain_krige=gain_k, z_krige=z_k, gain_quantiles=gain_q, z_quantiles=z_q)


def fit_geo_score(X, y, coords, train, targets, mu=None, sigma=None, alpha=0.1, weights=None, groups=None, mean_factory=None,
                  scale_factory=None, krige=True, quantiles=True, guard=True, guard_z=0.0, n_folds=5, k_neighbors=64, min_groups=30,
                  seed=0):
    """Fit the score on the training fold and evaluate it on `targets`. y is read only at `train`.

    X, coords, y   arrays over the whole population (y may hold anything outside `train`)
    mu, sigma      the mean and studentizing scale over the whole population; fitted by scores.fit_mu_sigma if None
    weights        exchange weights over the whole population: the guard's interval score targets the unsampled units
    groups         cluster ids over the whole population: folds keep clusters whole, so the guard sees what an unsampled cluster sees;
                   with fewer than min_groups training clusters the score stays studentized
    mean_factory   f(seed) -> unfitted regressor, for the out-of-fold residuals (default random forest, as scores.fit_mu_sigma)
    scale_factory  f() -> unfitted regressor for the scale of the residuals after kriging (default scores.rf_scale_model)
    krige, quantiles  which upgrades may be used; guard=False uses them unconditionally
    """
    X, coords, y = np.asarray(X, float), np.asarray(coords, float), np.asarray(y, float)
    train, targets = np.asarray(train), np.asarray(targets)
    mean_factory = mean_factory or (lambda sd: _default_mean_model(sd))
    scale_factory = scale_factory or (lambda: rf_scale_model(seed))
    rng = np.random.default_rng(seed)
    if mu is None or sigma is None:
        from .scores import fit_mu_sigma
        mu, sigma = fit_mu_sigma(X[train], y[train], X, lambda: mean_factory(seed), seed)
    mu, sigma = np.asarray(mu, float), np.asarray(sigma, float)

    info = dict(krige=False, quantiles=False, range=np.nan, nugget=np.nan, n_train=len(train))
    m_tgt = len(targets)
    plain = GeoScore(mu[targets], sigma[targets], np.zeros(m_tgt), np.zeros(m_tgt), np.ones(m_tgt), info)
    if (not krige and not quantiles) or len(train) < 30:
        return plain

    grp = None if groups is None else np.asarray(groups)[train]
    if grp is not None and len(np.unique(grp)) < min_groups:
        return plain
    folds = _folds(len(train), n_folds, rng, grp)
    if len(folds) < 2:
        return plain
    r = np.empty(len(train))
    for i, b in enumerate(folds):
        a = np.setdiff1d(np.arange(len(train)), b)
        r[b] = y[train[b]] - mean_factory(10 + i).fit(X[train[a]], y[train[a]]).predict(X[train[b]])
    Xt, st, sg = X[train], coords[train], sigma[train]
    rg, nu = fit_covariance(st, r / sg, rng)
    info.update(range=float(rg), nugget=float(nu))
    can_krige = krige and nu < 1.0
    if guard:
        use_k, use_q, detail = _guard(Xt, r, sg, st, folds, rg, nu, scale_factory, alpha,
                                      np.ones(len(train)) if weights is None else np.asarray(weights, float)[train],
                                      guard_z, k_neighbors, seed, can_krige, quantiles)
        info.update(detail)
    else:
        use_k, use_q = can_krige, quantiles
    info.update(krige=use_k, quantiles=use_q)
    if not use_k and not use_q:
        return plain

    c, t = mu[targets].copy(), sigma[targets].copy()
    z_tr = r / sg
    if use_k:
        e = r / sg
        if grp is None:
            m_cv, v_cv = local_kriging(st, e, st, rg, nu, k=k_neighbors, loo=True)
        else:                                            # leave each cluster's fold out: as an unsampled cluster sees it
            m_cv, v_cv = np.empty(len(e)), np.empty(len(e))
            for b in folds:
                a = np.setdiff1d(np.arange(len(e)), b)
                m_cv[b], v_cv[b] = local_kriging(st[a], e[a], st[b], rg, nu, k=k_neighbors)
        m_t, v_t = local_kriging(st, e, coords[targets], rg, nu, k=k_neighbors)
        r2 = r - sg * m_cv
        floor = 0.1 * np.abs(r2).mean()
        Sm = scale_factory().fit(np.c_[Xt, v_cv], np.abs(r2))
        c = mu[targets] + sigma[targets] * m_t
        t = np.maximum(Sm.predict(np.c_[X[targets], v_t]), floor)
        z_tr = r2 / np.maximum(Sm.predict(np.c_[Xt, v_cv]), floor)
    if use_q:
        lo, hi, w = _quantile_models(Xt, z_tr, X[targets], alpha, seed)
    else:
        lo, hi, w = np.zeros(m_tgt), np.zeros(m_tgt), np.ones(m_tgt)
    return GeoScore(c, t, lo, hi, w, info)

# ------------------------------------------------------------------ vector targets: one joint box
def _joint_scores(r, c, t, sd, weights, alpha):
    """Unit interval scores of a joint box, averaged over entries in units of each entry's spread, at the one threshold q that
    gives weighted joint coverage 1 - alpha: width 2 q t, plus (2 / alpha) t (S - q) for a unit outside the box."""
    S = (np.abs(r - c) / t).max(1)
    q = _weighted_quantile(S, weights, 1 - alpha)
    return ((2 * q * t + (2 / alpha) * t * np.maximum(S - q, 0)[:, None]) / sd).mean(1)


@dataclass
class GeoScoreMulti:
    """The fitted score for a vector target on `targets`: center and scale are (m, d) arrays."""
    center: np.ndarray
    scale: np.ndarray
    info: dict = field(default_factory=dict)

    def entry_scores(self, Y, idx=None):
        """|y_d - c_d| / t_d, entry by entry, at targets[idx]."""
        c, t = (self.center, self.scale) if idx is None else (self.center[idx], self.scale[idx])
        return np.abs(np.asarray(Y, float) - c) / t

    def scores(self, Y, idx=None):
        """The max-studentized score: one threshold q gives one box for all entries."""
        return self.entry_scores(Y, idx).max(1)

    def halfwidth(self, q, idx=None):
        """Half-widths around `center` for thresholds q, shape (m, d)."""
        t = self.scale if idx is None else self.scale[idx]
        return np.asarray(q, float)[:, None] * t


def fit_geo_score_multi(Z, Y, coords, train, targets, mu, sigma, alpha=0.1, weights=None, mean_factory=None, scale_factory=None,
                        guard=False, guard_z=0.0, min_train=100, n_folds=5, k_neighbors=64, floor=0.05, seed=0):
    """The kriged score for a vector target, such as the explanation vector of each unit (score = max_d |y_d - c_d| / t_d).

    Each entry with spatial structure gets its own kriged residual field, and all entries get one new scale model. The whole vector
    is upgraded together: the threshold of a joint box is set by the largest entry score, so entries on mismatched scales would widen
    the whole box. With fewer than min_train training units the score stays scores.multi_max(Y, mu, sigma). No residual quantiles: a
    joint box is symmetric around the center. Y is read only at `train`.

    The guard is off by default, unlike fit_geo_score. It compares kriging plus the new scale with the new scale alone, so it misses
    what the new scale itself gains over sigma and abstains too often: in the explanation benchmarks of the GeoUniCP paper the
    unguarded box was narrower in every case with no loss of coverage.

    mu, sigma     (N, d) arrays over the whole population
    mean_factory  f(seed) -> unfitted multi-output regressor, for the out-of-fold residuals
    scale_factory f() -> unfitted multi-output regressor for the scale of the residuals after kriging
    """
    Z, Y, coords = np.asarray(Z, float), np.asarray(Y, float), np.asarray(coords, float)
    train, targets = np.asarray(train), np.asarray(targets)
    mu, sigma = np.asarray(mu, float), np.asarray(sigma, float)
    mean_factory = mean_factory or (lambda sd: _default_mean_model(sd))
    scale_factory = scale_factory or (lambda: rf_scale_model(seed))
    rng = np.random.default_rng(seed)
    d = Y.shape[1]
    info = dict(upgraded=False, krige=np.zeros(d, bool), range=np.full(d, np.nan), nugget=np.full(d, np.nan), n_train=len(train))
    plain = GeoScoreMulti(mu[targets], sigma[targets], info)
    if len(train) < min_train:
        return plain
    n = len(train)
    folds = _folds(n, n_folds, rng)
    r = np.empty((n, d))
    for i, b in enumerate(folds):
        a = np.setdiff1d(np.arange(n), b)
        r[b] = Y[train[b]] - mean_factory(20 + i).fit(Z[train[a]], Y[train[a]]).predict(Z[train[b]])
    Zt, st, sg = Z[train], coords[train], sigma[train]
    e = r / sg
    cov = [fit_covariance(st, e[:, j], rng, nmax=400) for j in range(d)]
    info["range"], info["nugget"] = np.array([c[0] for c in cov]), np.array([c[1] for c in cov])
    use = np.array([c[1] < 1.0 for c in cov])
    if guard:
        wt = np.ones(n) if weights is None else np.asarray(weights, float)[train]
        c1, t0, t1 = np.zeros((n, d)), np.empty((n, d)), np.empty((n, d))
        for b in folds:
            a = np.setdiff1d(np.arange(n), b)
            f0 = floor * np.abs(r[a]).mean(0)
            t0[b] = np.maximum(scale_factory().fit(Zt[a], np.abs(r[a])).predict(Zt[b]), f0)
            m_a, m_b = np.zeros((len(a), d)), np.zeros((len(b), d))
            for j in np.flatnonzero(use):
                m_a[:, j] = local_kriging(st[a], e[a, j], st[a], cov[j][0], cov[j][1], k=k_neighbors, loo=True)[0]
                m_b[:, j] = local_kriging(st[a], e[a, j], st[b], cov[j][0], cov[j][1], k=k_neighbors)[0]
            r2 = r[a] - sg[a] * m_a
            t1[b] = np.maximum(scale_factory().fit(Zt[a], np.abs(r2)).predict(Zt[b]), floor * np.abs(r2).mean(0))
            c1[b] = sg[b] * m_b
        sd = np.maximum(Y[train].std(0), 1e-12)
        adopt, gain, z = _improves(_joint_scores(r, c1, t1, sd, wt, alpha), _joint_scores(r, np.zeros((n, d)), t0, sd, wt, alpha), wt, guard_z)
        info.update(gain_krige=gain, z_krige=z)
        if not adopt:
            return plain
    info.update(upgraded=True, krige=use)
    m_cv, m_t = np.zeros((n, d)), np.zeros((len(targets), d))
    for j in np.flatnonzero(use):
        m_cv[:, j] = local_kriging(st, e[:, j], st, cov[j][0], cov[j][1], k=k_neighbors, loo=True)[0]
        m_t[:, j] = local_kriging(st, e[:, j], coords[targets], cov[j][0], cov[j][1], k=k_neighbors)[0]
    r2 = r - sg * m_cv
    t_new = np.maximum(scale_factory().fit(Zt, np.abs(r2)).predict(Z[targets]), floor * np.abs(r2).mean(0))
    return GeoScoreMulti(mu[targets] + sigma[targets] * m_t, t_new, info)
