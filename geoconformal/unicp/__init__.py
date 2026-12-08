"""
GeoUniCP: geographic conformal prediction whose validity follows the observation design.

Neighbors supply locality, the observation design supplies validity. Calibration uses the exchange
distribution of the process that selected the observed units:

    simple random sample, random split, random audit   equal weights
    Poisson sample with known inclusion probabilities   odds (1 - pi) / pi
    stratified sample                                   equal weights within the target's stratum
    sample of whole clusters                            cluster weights and a cluster atom (ratio guarantee)

so intervals reach 1 - alpha coverage on average over the unobserved units in finite samples, for any fixed
map and hence under any spatial dependence. Locality enters through the score (a regression-kriged residual
fitted on the training fold) and an optional randomized kernel, so a poor spatial model costs width, not
coverage. Without a known design (convenience sites) there is no distribution-free guarantee: estimate the
inclusion probabilities, check overlap, withhold intervals outside it, report a Gamma sensitivity, or run a
small random audit, whose exact coverage law sizes it in advance.

GeoCP (Lou, Luo & Meng 2025), GeoSIMCP and LSCP are settings of the same calibration with kernels centered at
the target (``localizers.test_centered``, ``joint_test_centered``, ``knn_test_centered``); such kernels carry no
design guarantee.

Modules
-------
estimator    GeoUniCP, GeoUniCPResults: fit / predict / screen
weights      exchange weights; estimated inclusion probabilities and overlap diagnostics
designs      sampling designs, the design-inheriting split, audit coverage law and audit size
scores       absolute, studentized, CQR and multi-output scores; mean and scale from the training fold
geoscore     the regression-kriged score (single output and explanation vectors)
localizers   randomized kernel, Mondrian groups, and the target-centered kernels of the published methods
engines      the exchange-weighted quantile with the target's atom
cluster      the cluster atom
robust       worst case over a box of weights (Gamma sensitivity)
screening    weighted conformal p-values, BH, WCS and CC-wBH screening of all unobserved units
"""
from . import cluster, designs, engines, geoscore, localizers, robust, scores, screening, weights  # noqa: F401
from .estimator import GeoUniCP, GeoUniCPResults

__all__ = ["GeoUniCP", "GeoUniCPResults", "cluster", "designs", "engines", "geoscore", "localizers", "robust",
           "scores", "screening", "weights"]
