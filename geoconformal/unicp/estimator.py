"""High-level GeoUniCP estimator: validity from the observation design, locality from the score."""
from dataclasses import dataclass, field

import numpy as np

from . import cluster as Cl
from . import designs as Dz
from . import engines as E
from . import localizers as Lz
from . import robust as Rb
from . import screening as Sc
from . import weights as W
from .geoscore import fit_geo_score
from .scores import fit_mu_sigma

DESIGNS = ("random", "poisson", "stratified", "cluster", "audit")
SCORES = ("geo", "studentized", "absolute")


@dataclass
class GeoUniCPResults:
    """Prediction intervals for the target units, with diagnostics."""
    lower: np.ndarray
    upper: np.ndarray
    prediction: np.ndarray
    threshold: np.ndarray
    info: dict = field(default_factory=dict)

    @property
    def frac_infinite(self) -> float:
        """Share of targets whose interval is unbounded (the calibration cannot support a finite one)."""
        return float(np.mean(~np.isfinite(self.threshold)))

    @property
    def median_width(self) -> float:
        """Median width over the targets with a finite interval."""
        w = self.upper - self.lower
        w = w[np.isfinite(w)]
        return float(np.median(w)) if len(w) else float("inf")

    def covered(self, y_true) -> np.ndarray:
        """Whether each interval contains the true value (for evaluation, when the truth is known)."""
        y_true = np.asarray(y_true, float)
        return (self.lower <= y_true) & (y_true <= self.upper)

    def coverage(self, y_true) -> float:
        """Share of targets whose interval contains the true value."""
        return float(np.mean(self.covered(y_true)))

    def to_frame(self):
        import pandas as pd
        return pd.DataFrame(dict(prediction=self.prediction, lower=self.lower, upper=self.upper, threshold=self.threshold))

    def summary(self) -> dict:
        return dict(n_targets=len(self.threshold), median_width=self.median_width, frac_infinite=self.frac_infinite, **self.info)

    def __repr__(self) -> str:
        return f"GeoUniCPResults(n_targets={len(self.threshold)}, median_width={self.median_width:.4g}, frac_infinite={self.frac_infinite:.4f})"


def _factories(mean_model):
    """(no-argument factory, seed factory) for the mean learner; None keeps the package default (random forest)."""
    if mean_model is None:
        return None, None
    from sklearn.base import clone
    return (lambda: clone(mean_model)), (lambda seed: clone(mean_model))


def _iscore(R, q, alpha):
    q = np.asarray(q, float)
    if not np.all(np.isfinite(q)):
        return np.inf
    return float(np.mean(2 * q + (2 / alpha) * np.maximum(R - q, 0)))


class GeoUniCP:
    """Geographic conformal prediction whose validity follows the observation design.

    The observation process supplies validity: calibration uses the exchange weights of the design that
    selected the observed units (equal weights for a simple random sample or an audit, odds (1 - pi) / pi for
    a Poisson sample with known inclusion probabilities pi, whole clusters with a cluster atom for a cluster
    sample). Coverage then holds in finite samples, on average over the unobserved units, for any fixed map and
    hence under any spatial dependence. Locality comes from the score, by default a regression-kriged residual
    fitted on the training fold, and optionally from a randomized kernel.

    Parameters
    ----------
    design : {"random", "poisson", "stratified", "cluster", "audit"}
        How the observed units were selected. "poisson" needs inclusion probabilities `pi` in `fit` and
        `predict`; with estimated probabilities there is no guarantee (use `gate` and `gamma` in `predict`).
        "stratified" needs `strata`, "cluster" needs `clusters` (and `pi` per unit, constant within each cluster,
        for a Poisson sample of clusters). "audit": the model is trained on data from elsewhere and calibrated on a
        simple random audit of the target region, passed as `audit=(X, y, coords)` to `fit`.
    alpha : float
        Miscoverage level; intervals aim at 1 - alpha coverage of the unobserved units.
    score : {"geo", "studentized", "absolute"}
        "geo" is the regression-kriged score (kriging and residual quantiles, each kept only if it helps on the
        training fold); "studentized" is |y - mu| / sigma; "absolute" is |y - mu|, the score of split CP and GeoCP.
    kappa : None, int or "auto"
        Randomized kernel with design-weighted nearest-neighbor bandwidths holding kappa times a unit's weight
        (random, poisson and stratified designs). None: no kernel. "auto": chosen on the training fold among
        20, 40, 80 and 160.
    train_frac : float
        Share of the observed units (or clusters) used to fit the model and the score; the rest calibrates.
    mean_model : sklearn regressor, optional
        Any regressor; default a random forest. The scale model is a random forest on out-of-fold residuals.
    seed : int

    Examples
    --------
    >>> from geoconformal import GeoUniCP
    >>> m = GeoUniCP(design="poisson", alpha=0.1).fit(X_obs, y_obs, coords_obs, pi=pi_obs)
    >>> res = m.predict(X_new, coords_new, pi=pi_new)
    >>> res.lower, res.upper
    """

    def __init__(self, design="random", alpha=0.1, score="geo", kappa=None, train_frac=0.5, mean_model=None, seed=0):
        if design not in DESIGNS:
            raise ValueError(f"design must be one of {DESIGNS}")
        if score not in SCORES:
            raise ValueError(f"score must be one of {SCORES}")
        if kappa is not None and design in ("cluster", "audit"):
            raise ValueError("the randomized kernel is available for random, poisson and stratified designs")
        self.design, self.alpha, self.score, self.kappa = design, float(alpha), score, kappa
        self.train_frac, self.mean_model, self.seed = train_frac, mean_model, seed

    # ------------------------------------------------------------------ fit
    def fit(self, X, y, coords, pi=None, strata=None, clusters=None, audit=None):
        """Split the observed units into a training fold and calibration units, inheriting the design.

        X, y, coords : observed units (coords projected, for example in km). pi, strata, clusters : per observed unit,
        as the design requires. audit : (X_audit, y_audit, coords_audit) for design="audit"; then (X, y, coords) is
        the training data from elsewhere and the audit calibrates."""
        X = np.asarray(X, float); y = np.asarray(y, float); coords = np.asarray(coords, float)
        rng = np.random.default_rng(self.seed)
        need = dict(poisson=pi, stratified=strata, cluster=clusters, audit=audit)
        if self.design in need and need[self.design] is None:
            raise ValueError(f"design='{self.design}' needs " + dict(poisson="pi", stratified="strata", cluster="clusters", audit="audit")[self.design])
        if self.design == "audit":
            Xa, ya, sa = (np.asarray(a, float) for a in audit)
            self._D = dict(X=X, y=y, s=coords, pi=None, g=None)
            self._C = dict(X=Xa, y=ya, s=sa, pi=None, g=None)
            return self
        L = np.arange(len(y))
        g = None if self.design != "stratified" else np.asarray(strata)
        cl = None if self.design != "cluster" else np.asarray(clusters)
        D, C = Dz.split(L, rng, self.train_frac, strata=g, clusters=cl)
        p = None if pi is None else np.asarray(pi, float)

        def part(idx):
            return dict(X=X[idx], y=y[idx], s=coords[idx], pi=None if p is None else p[idx],
                        g=None if g is None else g[idx], cl=None if cl is None else cl[idx])
        self._D, self._C = part(D), part(C)
        return self

    # ------------------------------------------------------------------ helpers
    def _weights(self, part):
        """Exchange weight of each unit of a part (training, calibration or targets)."""
        n = len(part["y"]) if "y" in part else len(part["X"])
        if self.design == "poisson" or (self.design == "cluster" and part.get("pi") is not None):
            return W.design_odds(part["pi"])
        return np.ones(n)

    def _tune_kappa(self, rng):
        from sklearn.ensemble import RandomForestRegressor
        Xd, yd, sd = self._D["X"], self._D["y"], self._D["s"]
        wd = self._weights(self._D)
        perm = rng.permutation(len(yd)); k = int(0.6 * len(perm))
        D1, D2 = perm[:k], perm[k:]
        rf = RandomForestRegressor(n_estimators=60, min_samples_leaf=4, random_state=self.seed, n_jobs=1).fit(Xd[D1], yd[D1])
        R2 = np.abs(yd[D2] - rf.predict(Xd[D2]))
        halves = [np.random.default_rng(r).permutation(len(D2)) for r in range(2)]
        best, best_sc = None, np.inf
        for kap in [a for a in (20, 40, 80, 160) if a < len(D1)]:
            sc, infs = [], []
            for h in halves:
                a, b = h[: len(h) // 2], h[len(h) // 2:]
                loc = Lz.rlcp_plus(sd[D2][a], sd[D2][b], sd[D1], wd[D2][a], wd[D2][b], wd[D1], kap, np.random.default_rng(7))
                q = E.quantile(R2[a], wd[D2][a], wd[D2][b], self.alpha, loc)
                infs.append(np.mean(~np.isfinite(q)))
                sc.append(_iscore(R2[b][np.isfinite(q)], q[np.isfinite(q)], self.alpha) if np.isfinite(q).any() else np.inf)
            if np.mean(infs) <= 0.005 and np.mean(sc) < best_sc:
                best, best_sc = kap, float(np.mean(sc))
        return best

    def _prepare(self, X, coords, pi, strata, clusters):
        """Mean, scale, score and weights for the calibration units and the targets."""
        X = np.asarray(X, float); coords = np.asarray(coords, float)
        T = dict(X=X, s=coords, pi=None if pi is None else np.asarray(pi, float),
                 g=None if strata is None else np.asarray(strata), cl=None if clusters is None else np.asarray(clusters))
        if self.design == "poisson" and T["pi"] is None:
            raise ValueError("design='poisson' needs pi for the targets")
        if self.design == "stratified" and T["g"] is None:
            raise ValueError("design='stratified' needs strata for the targets")
        if self.design == "cluster" and T["cl"] is None:
            raise ValueError("design='cluster' needs clusters for the targets")
        D, C = self._D, self._C
        nD, nC, nT = len(D["y"]), len(C["y"]), len(X)
        X_all = np.vstack([D["X"], C["X"], X]); s_all = np.vstack([D["s"], C["s"], coords])
        y_all = np.r_[D["y"], C["y"], np.zeros(nT)]
        f0, f1 = _factories(self.mean_model)
        mu, sig = fit_mu_sigma(D["X"], D["y"], X_all, f0, self.seed)
        wD, wC, wT = self._weights(D), self._weights(C), self._weights(T)
        w_all = np.r_[wD, wC, wT]
        codes = None
        if self.design == "cluster":
            labels = np.r_[D["cl"], C["cl"], T["cl"]]
            _, codes = np.unique(labels, return_inverse=True)
        iC, iT = np.arange(nD, nD + nC), np.arange(nD + nC, nD + nC + nT)
        if self.score == "geo":
            gs = fit_geo_score(X_all, y_all, s_all, np.arange(nD), np.r_[iC, iT], mu=mu, sigma=sig, alpha=self.alpha,
                               weights=w_all, groups=codes, mean_factory=f1, seed=self.seed)
            S_C = gs.scores(C["y"], np.arange(nC))

            def interval(q):
                return gs.interval(q, np.arange(nC, nC + nT))
            center_C, center_T, info = gs.center[:nC], gs.center[nC:], dict(krige=bool(gs.info.get("krige")), quantiles=bool(gs.info.get("quantiles")))
        else:
            scale = sig if self.score == "studentized" else np.ones(len(mu))
            S_C = np.abs(C["y"] - mu[iC]) / scale[iC]

            def interval(q):
                return mu[iT] - q * scale[iT], mu[iT] + q * scale[iT]
            center_C, center_T, info = mu[iC], mu[iT], {}
        return dict(T=T, S_C=S_C, wD=wD, wC=wC, wT=wT, codes=codes, nD=nD, nC=nC, interval=interval,
                    mu_T=mu[iT], center_C=center_C, center_T=center_T, info=info)

    # ------------------------------------------------------------------ predict
    def predict(self, X, coords, pi=None, strata=None, clusters=None, gate=False, gamma=1.0):
        """Prediction intervals for target units (their outcomes are not needed).

        gate : withhold a finite interval (return +inf) where pi falls below the observed sample's first percentile,
               for estimated inclusion probabilities. gamma : worst case over weights within a factor gamma of the
               given ones (sensitivity for estimated probabilities; poisson design, no kernel)."""
        P = self._prepare(X, coords, pi, strata, clusters)
        T, S_C, wC, wT, alpha = P["T"], P["S_C"], P["wC"], P["wT"], self.alpha
        rng = np.random.default_rng([self.seed, 9011])
        kappa = self._tune_kappa(np.random.default_rng([self.seed, 17])) if self.kappa == "auto" else self.kappa
        if self.design == "cluster":
            codes, nD, nC = P["codes"], P["nD"], P["nC"]
            sizes = np.bincount(codes)
            w_cluster = None
            if self._C.get("pi") is not None:
                w_cluster = np.zeros(len(sizes))
                w_cluster[codes[nD:nD + nC]] = wC
                w_cluster[codes[nD + nC:]] = wT
            q = Cl.cluster_atom_quantile(S_C, codes[nD:nD + nC], codes[nD + nC:], sizes, alpha, w_cluster)
        elif gamma != 1.0:
            if self.design != "poisson" or kappa is not None:
                raise ValueError("gamma sensitivity is for the poisson design without a kernel")
            q = Rb.gamma_box_quantile(S_C, wC, wT, gamma, alpha)
        else:
            loc = None
            if kappa is not None:
                loc = Lz.rlcp_plus(self._C["s"], T["s"], self._D["s"], wC, wT, P["wD"], kappa, rng)
            if self.design == "stratified":
                mon = Lz.mondrian(self._C["g"], T["g"])
                loc = mon if loc is None else Lz.compose(mon, loc)
            q = E.quantile(S_C, wC, wT, alpha, loc)
        if gate:
            if self.design != "poisson":
                raise ValueError("gate is for the poisson design with estimated inclusion probabilities")
            floor = np.quantile(np.r_[self._D["pi"], self._C["pi"]], 0.01)
            q = np.where(T["pi"] < floor, np.inf, q)
        lower, upper = P["interval"](q)
        lower = np.where(np.isfinite(q), lower, -np.inf); upper = np.where(np.isfinite(q), upper, np.inf)
        ws = wC
        info = dict(design=self.design, score=self.score, kappa=kappa, n_train=P["nD"], n_cal=P["nC"],
                    kish_ess=float(ws.sum() ** 2 / (ws ** 2).sum()), **P["info"])
        return GeoUniCPResults(lower=lower, upper=upper, prediction=P["mu_T"], threshold=q, info=info)

    # ------------------------------------------------------------------ screening
    def screen(self, X, coords, c, q=0.1, pi=None, strata=None, gamma_bh=1.0, ids=None):
        """Flag the targets with y > c (a scalar threshold) with false discovery rate control at q.

        Uses the clip score centered at the score's center and CC-wBH; valid for fixed unit weights (random,
        poisson with known pi, stratified). gamma_bh in (0, 1] is the BH level fraction of CC-wBH, fixed in advance.
        ids: permanent unit IDs (calibration units first, then targets) to break tied scores.
        Returns a boolean array over the targets, True where flagged."""
        if self.design not in ("random", "poisson", "stratified"):
            raise ValueError("screening is for random, poisson and stratified designs")
        if np.ndim(c) != 0:
            raise ValueError("c must be a scalar threshold")
        P = self._prepare(X, coords, pi, strata, None)
        V, Vhat = Sc.clip_scores(self._C["y"], P["center_C"], P["center_T"], float(c))
        g_cal = self._C["g"] if self.design == "stratified" else None
        g_test = P["T"]["g"] if self.design == "stratified" else None
        id_cal = id_test = None
        if ids is not None:
            ids = np.asarray(ids); id_cal, id_test = ids[:len(V)], ids[len(V):]
        return Sc.cc_wbh(V, P["wC"], Vhat, P["wT"], q, gamma=gamma_bh, g_cal=g_cal, g_test=g_test, id_cal=id_cal, id_test=id_test)
