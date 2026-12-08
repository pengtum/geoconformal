"""Exchange weights: what the observation process says about which place went unobserved.

Given that the calibration units and one target unit form a set A, the exchange distribution
Pi(k | A) is the probability that unit k is the unobserved member. For the designs below it is
proportional to a fixed weight w_k of each unit, so one weight vector serves the calibration
units (w[C]) and the targets (w[T]). Calibrating with these weights gives coverage on average
over the unobserved units in finite samples, for any fixed map and hence under any spatial
dependence.
"""
import numpy as np


def uniform(N):
    """Simple random sample, or a random split of a fixed set of units: equal weights."""
    return np.ones(N)


def design_odds(pi):
    """Poisson sample with known inclusion probabilities pi: w = (1 - pi) / pi.

    The odds target the unobserved units; 1 / pi would target all units, observed or not."""
    pi = np.asarray(pi, float)
    return (1 - pi) / pi


def cps_odds(ptil):
    """Conditional Poisson (rejective) sample: the odds of its working probabilities."""
    return design_odds(ptil)


def covariate_shift(density_ratio):
    """Covariate shift between calibration and target populations (Tibshirani et al. 2019): w = dQ/dP(x)."""
    return np.asarray(density_ratio, float)


# ------------------------------------------------------------------ nonrandom sites
def estimate_pi(X_pop, sampled, n_target=None, model=None, clip=(1e-4, 0.999)):
    """Estimate inclusion probabilities of a sample with no known design (convenience sites, a
    monitoring network) from covariates known for every unit of the map.

    A probabilistic classifier of 'sampled vs not', cross-fitted so that a unit's own label does
    not set its probability, and rescaled to sum to the sample size. No guarantee follows from
    estimated weights: report `overlap_diagnostics`, withhold intervals below the overlap floor,
    and use `robust.gamma_box_quantile` for sensitivity."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    X_pop = np.asarray(X_pop, float); sampled = np.asarray(sampled, bool)
    clf = model or HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05,
                                                  min_samples_leaf=40, l2_regularization=1.0)
    rng = np.random.default_rng(0)
    fold = rng.integers(0, 5, len(X_pop))
    p = np.empty(len(X_pop))
    for f in range(5):
        tr, te = fold != f, fold == f
        clf.fit(X_pop[tr], sampled[tr])
        p[te] = clf.predict_proba(X_pop[te])[:, 1]
    n = sampled.sum() if n_target is None else n_target
    return np.clip(p * n / p.sum(), *clip)


def overlap_diagnostics(pi_hat, sampled, floor=None):
    """Diagnostics for estimated weights: AUC of the sample-versus-map classifier, Kish effective
    sample size of the sample's weights, and the share of unobserved units below the overlap floor
    (by default the sample's first percentile of pi_hat), where an interval should be withheld."""
    from sklearn.metrics import roc_auc_score
    pi_hat = np.asarray(pi_hat); sampled = np.asarray(sampled, bool)
    w = design_odds(pi_hat)
    floor = np.quantile(pi_hat[sampled], 0.01) if floor is None else floor
    ws = w[sampled]
    return dict(auc=float(roc_auc_score(sampled, pi_hat)),
                kish_ess=float(ws.sum() ** 2 / (ws ** 2).sum()),
                n_sample=int(sampled.sum()),
                extrapolation_share=float(np.mean(pi_hat[~sampled] < floor)),
                pi_floor=float(floor))
