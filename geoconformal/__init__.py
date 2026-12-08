"""
geoconformal: Geographically Weighted Conformal Prediction Methods.

This package exposes two complementary APIs:

Classic spatial-regression API (stateful, GeoDataFrame-friendly)
----------------------------------------------------------------
- GeoConformalSpatialRegression    : geographically weighted conformal prediction (GeoCP)
- GeoSIMConformalSpatialRegression : geographic + feature-similarity conformal prediction (GeoSIMCP)
- GeoConformalResults              : result container with ``.to_gpd()``

Finite-sample-valid weighted / Bayesian framework (``geoconformal.geocp``)
--------------------------------------------------------------------------
A general, model-agnostic framework that restores finite-sample validity by
including the unobserved test point's atom at +infinity with weight w(x)
(Tibshirani et al. 2019), and adds the Bayesian threshold posterior of
Weighted Bayesian CP / GeoBCP (Lou & Luo 2026).

- GeoConformalPrediction : general weighted (Bayesian) CP with the +inf test atom
- GeoConformalRegressor  : high-level spatial wrapper (point estimate or GeoBCP)
- GeoCPResults           : results with finite-sample / Bayesian diagnostics
- weights                : weight-function factories (spatial, adaptive, covariate
                           shift, k-NN, uniform, RBF)

GeoUniCP: validity from the observation design (``geoconformal.unicp``)
------------------------------------------------------------------------
Calibration with the exchange weights of the design that selected the observed units
(random, Poisson with known inclusion probabilities, stratified, whole clusters, or a
random audit of a new region), with a regression-kriged score for locality. Coverage
holds on average over the unobserved units in finite samples, under any spatial
dependence.

- GeoUniCP        : fit / predict / screen
- GeoUniCPResults : intervals and diagnostics

Quick start (corrected GeoCP / GeoBCP)::

    from geoconformal import GeoConformalRegressor

    reg = GeoConformalRegressor(model.predict, X_calib, y_calib, coord_calib,
                                bandwidth=0.15, miscoverage_level=0.1)
    res = reg.geo_conformalize(X_test, y_test, coord_test)              # corrected GeoCP
    bres = reg.geo_conformalize(X_test, y_test, coord_test, bayesian=True, beta=0.9)  # GeoBCP

Quick start (GeoUniCP, Poisson sample with known inclusion probabilities)::

    from geoconformal import GeoUniCP

    m = GeoUniCP(design="poisson", alpha=0.1).fit(X_obs, y_obs, coord_obs, pi=pi_obs)
    res = m.predict(X_new, coord_new, pi=pi_new)       # res.lower, res.upper
"""

# --- Classic spatial-regression API (stateful) ---
from .GeoConformalSpatialRegression import GeoConformalSpatialRegression
from .GeoSIMConformalSpatialRegression import GeoSIMConformalSpatialRegression
from .utils import GeoConformalResults

# --- Finite-sample-valid weighted / Bayesian framework ---
from .geocp import (
    GeoConformalPrediction,
    GeoConformalRegressor,
    GeoCPResults,
    WeightFunction,
    abs_nonconformity_score,
    effective_sample_size,
    weighted_quantile,
    bayesian_weighted_quantile,
    weights,
)

# --- GeoUniCP: validity from the observation design ---
from .unicp import GeoUniCP, GeoUniCPResults
from . import unicp

__version__ = "0.4.0"

__all__ = [
    # classic spatial-regression API
    "GeoConformalSpatialRegression",
    "GeoSIMConformalSpatialRegression",
    "GeoConformalResults",
    # finite-sample-valid weighted / Bayesian framework
    "GeoConformalPrediction",
    "GeoConformalRegressor",
    "GeoCPResults",
    "WeightFunction",
    "abs_nonconformity_score",
    "effective_sample_size",
    "weighted_quantile",
    "bayesian_weighted_quantile",
    "weights",
    # GeoUniCP
    "GeoUniCP",
    "GeoUniCPResults",
    "unicp",
    "__version__",
]
