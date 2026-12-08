"""Nonconformity scores. Any score fixed given the training fold keeps validity; the choice only
changes efficiency (interval width and locality)."""
import numpy as np


def abs_residual(y, mu):
    """|y - mu|, the score of split conformal prediction and of GeoCP."""
    return np.abs(np.asarray(y) - np.asarray(mu))


def studentized(y, mu, sigma):
    """|y - mu| / sigma(x), with the scale sigma fitted on the training fold."""
    return np.abs(np.asarray(y) - np.asarray(mu)) / np.maximum(np.asarray(sigma), 1e-12)


def cqr(y, q_lo, q_hi):
    """Conformalized quantile regression score max(q_lo - y, y - q_hi)."""
    y = np.asarray(y)
    return np.maximum(np.asarray(q_lo) - y, y - np.asarray(q_hi))


def multi_max(Y, MU, SIG):
    """Joint score max_d |y_d - mu_d| / sigma_d for a vector target, such as an explanation vector:
    one threshold gives a box that covers all entries at once."""
    return np.max(np.abs(np.asarray(Y) - np.asarray(MU)) / np.maximum(np.asarray(SIG), 1e-12), axis=1)


def rf_scale_model(seed=0):
    """Default scale model: a random forest on the out-of-fold absolute residuals, whatever the mean learner."""
    from sklearn.ensemble import RandomForestRegressor
    return RandomForestRegressor(n_estimators=100, min_samples_leaf=10, max_features=0.6,
                                 random_state=seed, n_jobs=1)


def _default_mean_model(seed=0):
    from sklearn.ensemble import RandomForestRegressor
    return RandomForestRegressor(n_estimators=200, min_samples_leaf=3, max_features=0.6,
                                 random_state=seed, n_jobs=1)


def fit_sigma(X_train, y_train, X_all, mu_model_factory=None, seed=0, n_folds=2, scale_model_factory=None):
    """Cross-fitted residual scale from the training fold only (calibration labels are never read).

    The out-of-fold absolute residuals of `mu_model_factory` are regressed on X with
    `scale_model_factory` (default `rf_scale_model`); returns sigma on X_all, floored at 0.1 times
    the mean absolute residual."""
    X_train = np.asarray(X_train); y_train = np.asarray(y_train)
    mu_model_factory = mu_model_factory or (lambda: _default_mean_model(seed))
    rng = np.random.default_rng(seed)
    fold = rng.integers(0, n_folds, len(y_train))
    oof = np.empty(len(y_train))
    for f in range(n_folds):
        tr, te = fold != f, fold == f
        m = mu_model_factory().fit(X_train[tr], y_train[tr])
        oof[te] = np.abs(y_train[te] - m.predict(X_train[te]))
    sm = (scale_model_factory() if scale_model_factory else rf_scale_model(seed)).fit(X_train, oof)
    return np.maximum(sm.predict(X_all), 0.1 * oof.mean())


def fit_mu_sigma(X_train, y_train, X_all, mean_model_factory=None, seed=0, n_folds=2, scale_model_factory=None):
    """Mean and scale from the training fold: mu from any mean learner (default random forest) fitted
    on the whole training fold, sigma from `fit_sigma`. Returns (mu, sigma) on X_all."""
    mean_model_factory = mean_model_factory or (lambda: _default_mean_model(seed))
    mu = mean_model_factory().fit(np.asarray(X_train), np.asarray(y_train)).predict(np.asarray(X_all))
    return mu, fit_sigma(X_train, y_train, X_all, mean_model_factory, seed, n_folds, scale_model_factory)
