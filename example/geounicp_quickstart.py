"""GeoUniCP quick start: a map sampled with unequal probabilities.

A synthetic map of 3,000 places. Places near the left edge are easy to reach and sampled up to twelve times as often
as remote ones, and the model errs most in the remote places. Split conformal prediction ignores the design and
undercovers there; GeoUniCP calibrates with the design odds (1 - pi) / pi and covers the unobserved places.
The guarantee is on average over repeated samples, so the coverage of a single sample varies around 0.90.

Run: python example/geounicp_quickstart.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geoconformal import GeoUniCP  # noqa: E402
from geoconformal.unicp import designs  # noqa: E402

rng = np.random.default_rng(0)
N = 3000
coords = rng.uniform(0, 10, (N, 2))                      # projected coordinates, e.g. in units of 10 km
X = np.c_[rng.standard_normal((N, 3)), coords]
field = np.sin(coords[:, 0]) + 0.5 * np.cos(coords[:, 1])
y = X[:, 0] + 0.5 * X[:, 1] ** 2 + field + (0.2 + 0.1 * coords[:, 0]) * rng.standard_normal(N)

pi = np.clip(0.6 * np.exp(-0.3 * coords[:, 0]), 0.05, 0.6)  # inclusion probabilities, known from the design
obs = designs.poisson(pi, rng)                          # the observed places
new = np.setdiff1d(np.arange(N), obs)                    # the places to map
remote = pi[new] <= np.quantile(pi, 1 / 3)

for name, model in (("split CP (design ignored)", GeoUniCP(design="random", score="absolute")),
                    ("GeoUniCP", GeoUniCP(design="poisson", score="geo"))):
    model.fit(X[obs], y[obs], coords[obs], pi=pi[obs] if model.design == "poisson" else None)
    res = model.predict(X[new], coords[new], pi=pi[new] if model.design == "poisson" else None)
    cov = res.covered(y[new])
    print(f"{name:26s} coverage {cov.mean():.3f}, least-sampled third {cov[remote].mean():.3f}, "
          f"median width {res.median_width:.2f}")
