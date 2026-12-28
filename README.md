# geoconformal

<p align="center"><b>Main contributors</b></p>
<table align="center">
  <tr>
    <td align="center" valign="top" width="300">
      <a href="https://peng-luo.com"><img src="figures/peng_luo.png" width="150" height="150" alt="Peng Luo"/></a><br/>
      <a href="https://peng-luo.com"><b>Peng Luo</b></a><br/>
      <sub>Assistant Professor<br/>University of Iowa<br/>Trustworthy GeoAI Lab (TrustGeoAI)</sub><br/>
      <sub><a href="https://peng-luo.com">Homepage</a> · <a href="https://scholar.google.com/citations?user=Okwd550AAAAJ&amp;hl=en">Google Scholar</a> · <a href="https://github.com/pengtum">GitHub</a></sub>
    </td>
    <td align="center" valign="top" width="300">
      <a href="https://vezarachan.github.io"><img src="figures/xiayin_lou.png" width="150" height="150" alt="Xiayin Lou"/></a><br/>
      <a href="https://vezarachan.github.io"><b>Xiayin Lou</b></a><br/>
      <sub>PhD Candidate<br/>Technical University of Munich<br/>Chair of Cartography and Visual Analytics</sub><br/>
      <sub><a href="https://vezarachan.github.io">Homepage</a> · <a href="https://scholar.google.com/citations?user=a3XN798AAAAJ">Google Scholar</a> · <a href="https://github.com/vezarachan">GitHub</a></sub>
    </td>
  </tr>
</table>

<p align="center">
  <a href="https://peng-luo.com"><img src="https://img.shields.io/badge/%F0%9F%8F%A0%20Homepage-peng--luo.com-1f6feb" alt="Homepage: peng-luo.com"/></a>
  <a href="https://scholar.google.com/citations?user=Okwd550AAAAJ&amp;hl=en"><img src="https://img.shields.io/badge/Google%20Scholar-Peng%20Luo-4285F4?logo=googlescholar&amp;logoColor=white" alt="Google Scholar: Peng Luo"/></a>
  <a href="https://github.com/pengtum"><img src="https://img.shields.io/github/followers/pengtum?label=Follow%20%40pengtum&amp;style=social" alt="Follow @pengtum on GitHub"/></a>
  <a href="https://peng-luo.com/lab.html"><img src="https://img.shields.io/badge/Lab-TrustGeoAI%20%40%20University%20of%20Iowa-FFCD00" alt="Trustworthy GeoAI Lab, University of Iowa"/></a>
</p>

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python](https://img.shields.io/badge/python-3.7+-blue.svg)](https://www.python.org/downloads/)
[![PyPI](https://img.shields.io/pypi/v/geoconformal.svg)](https://pypi.org/project/geoconformal/)
[![Downloads](https://static.pepy.tech/badge/geoconformal)](https://pepy.tech/project/geoconformal)
[![PyPI Downloads](https://img.shields.io/pypi/dm/geoconformal.svg?label=PyPI%20downloads)](https://pypi.org/project/geoconformal/)
[![GitHub](https://img.shields.io/github/stars/pengluo/geoconformal?style=social)](https://github.com/pengtum/geoconformal)
[![Live Demo](https://img.shields.io/badge/%F0%9F%8C%90%20Live%20Demo-Open%20app-2ea44f)](https://spatialuncertaintyviz-production.up.railway.app)

**Model-agnostic uncertainty quantification for geospatial prediction.**

`geoconformal` attaches a prediction interval to any spatial model (XGBoost, Random Forest, neural nets, …) **without retraining it** — and tells you **how much to trust each interval**.

> **🌐 Try it live — [interactive demo](https://spatialuncertaintyviz-production.up.railway.app).** Pick a dataset, a base model, and a conformal-prediction method, then explore coverage, uncertainty, intervals, posterior and effective-sample-size views right in your browser — no install.

<p align="center">
  <a href="https://spatialuncertaintyviz-production.up.railway.app">
    <img src="figures/spatial_uncertainty_viz.png" width="88%" alt="Spatial Uncertainty Visualizer — interactive demo (click to open)"/>
  </a>
</p>
<p align="center"><em><a href="https://spatialuncertaintyviz-production.up.railway.app">▶ Open the live app</a> — “Revealing the Dark Side of GeoAI”</em></p>

---

## The big idea

A map of predictions is only actionable if it carries a *reliable* statement of uncertainty. For spatial data, a trustworthy uncertainty map has to get **three things** right — and most tools address only the first:

| | Question | Concern | Method |
|---|---|---|---|
| **①** | How uncertain is the prediction at each location? | **Locality** — error is spatially non-stationary, so each place needs its own interval | **GeoCP** · **GeoSIMCP** |
| **②** | How much can you trust that interval itself? | **Reliability** — a local interval estimated from a handful of nearby points looks as authoritative as one backed by hundreds | **GeoBCP** |
| **③** | Do the intervals hold *where you map*, given how the data were collected? | **Validity** — calibration data are rarely a random sample of the places you map | **GeoUniCP** |

Skipping ② and ③ is how a "90%" map quietly under-covers exactly where data are thin or were not sampled at random — and where decisions are riskiest. `geoconformal` gives you a method for each concern, all built on **one weighted split-conformal pipeline**.

---

## What is spatial conformal prediction?

Conformal prediction turns a model's point prediction into a **prediction interval** that is valid for *any* model, using the errors the model makes on a held-out **calibration** set. **Spatial** conformal prediction makes that interval **location-specific**: rather than one global interval, it weights each calibration error by how *close* it is to the point being predicted, so the interval adapts to the local uncertainty.

<p align="center">
  <img src="figures/what_is_spatial_conformal.png" width="92%" alt="Spatial conformal prediction in four steps: split, calibrate, rank errors, geographically weighted quantile"/>
</p>

In four steps (above):

1. **Split** the data into training, calibration, and test sets.
2. **Fit** the model on the training set and record its **errors on the calibration set**.
3. **Rank** those errors — the nonconformity scores.
4. For each test location, take a **geographically weighted quantile**: nearby calibration points count more (a distance-decay kernel), giving an interval whose width reflects the *local* error structure.

The result is a map where every location carries its own, honestly-sized interval. *(Figure: Figure 2 of the GeoCP paper — see [Citation](#citation).)*

---

## The framework

The deepest of the three concerns is **validity**, and it is where the package's most general method, **GeoUniCP** ([Luo, 2026](https://arxiv.org/abs/2612.12519)), lives. Its insight:

> **Validity follows the _observation design_ — *how* places entered your data — while locality is added on top, without disturbing validity.**

```mermaid
flowchart LR
    T["Training fold<br/>model + kriged score"]
    subgraph V ["VALIDITY — from the observation design"]
        D["How were the<br/>places sampled?"] --> PI["Exchange weights<br/>of that design"]
    end
    subgraph L ["LOCALITY — from the score"]
        SC["Regression-kriged<br/>residual"] --> KE["+ optional<br/>randomized kernel"]
    end
    T --> V
    T --> L
    V --> Q["Design-weighted quantile"]
    L --> Q
    Q --> O{"Outputs"}
    O --> I["Prediction intervals"]
    O --> S["Spatial screening (FDR)"]
```

Calibration uses the **exchange weights of the design that selected the observed units**, so coverage of the *unobserved* places holds in finite samples under **any** spatial dependence. Locality comes from the score (a regression-kriged residual), so a poor spatial model costs *width*, not *coverage*. **GeoCP, GeoSIMCP and GeoBCP are special cases of the same calibration** with a kernel centred at the target — excellent when the sample is random and dense, but such a kernel carries no design guarantee when it isn't.

| How the observed places were selected | `design=` | Calibration weights | Guarantee |
|---|---|---|---|
| Random sample / random split | `"random"` | equal | mean coverage of the unobserved places ≥ 1 − α |
| Poisson, known inclusion prob. π | `"poisson"` (+ `pi`) | odds (1 − π)/π | same |
| Stratified | `"stratified"` (+ `strata`) | equal within the stratum | same, within strata |
| Whole clusters (counties, cities) | `"cluster"` (+ `clusters`) | cluster weights + a cluster atom | expected misses ≤ α × expected targets |
| Random audit of a new region | `"audit"` (+ `audit=` in `fit`) | equal among the region's places | mean coverage of the region's unaudited places |
| Convenience sites / fixed networks | `"poisson"` + estimated π | estimated odds | **none** — diagnostics, `gate=True`, `gamma=` sensitivity |

---

## Installation

```bash
pip install geoconformal
```

Requires Python ≥ 3.7. Dependencies: `numpy`, `scikit-learn`, `scipy`, `pandas`, `geopandas`.

---

## Quick start

```python
from sklearn.ensemble import RandomForestRegressor
from geoconformal import GeoConformalSpatialRegression

# 1. Train any model
model = RandomForestRegressor(n_estimators=100, random_state=42).fit(X_train, y_train)

# 2. Add location-specific prediction intervals with GeoCP
geo_cp = GeoConformalSpatialRegression(
    predict_f=model.predict,    # your model's predict function
    bandwidth=2.0,              # spatial kernel bandwidth
    miscoverage_level=0.1,      # 0.1 → 90% prediction interval
    coord_calib=coords_calib, coord_test=coords_test,   # (n, 2) / (m, 2)
    X_calib=X_calib, y_calib=y_calib,                   # calibration set
    X_test=X_test,   y_test=y_test,                     # test set
)

results = geo_cp.analyze()          # intervals, coverage, and more
gdf = results.to_gpd()              # GeoDataFrame, ready to map
```

Walkthroughs: **[`example/geoconformal_tutorial.ipynb`](example/geoconformal_tutorial.ipynb)** (GeoCP/GeoSIMCP), **[`example/geobcp_tutorial.ipynb`](example/geobcp_tutorial.ipynb)** (GeoBCP), **[`example/geounicp_quickstart.py`](example/geounicp_quickstart.py)** (GeoUniCP).

---

## Methods in this package

### ① GeoCP — geographic weighting

Nearby locations tend to behave similarly (Tobler's First Law). **GeoCP** weights calibration residuals by **geographic distance** to each test point, so every location gets an interval that reflects its *local* error structure. Best when you have only coordinates, or the error surface is spatially smooth. → `GeoConformalSpatialRegression`

### ① GeoSIMCP — geographic + feature similarity

Sometimes adjacent locations are different (residential vs. commercial parcels), so geographic distance alone borrows strength from the *wrong* neighbours. **GeoSIMCP** blends geographic **and** feature distance, so process-consistent points contribute more even if farther away. → `GeoSIMConformalSpatialRegression`

<p align="center">
  <img src="figures/geocp_vs_geosimcp.png" width="90%" alt="GeoCP vs GeoSIMCP: geographic weighting vs joint feature-geographic weighting"/>
</p>

```
d_joint = sqrt( lambda * d_geo^2 + (1 - lambda) * d_feat^2 )
```

`lambda = 1` → pure GeoCP · `lambda = 0` → pure feature similarity. Tune `bandwidth` (and `lambda`) on a validation set.

<details>
<summary>Full GeoSIMCP workflow</summary>
<p align="center"><img src="figures/workflow_geosimcp.png" width="90%" alt="Workflow of GeoSIMCP"/></p>
</details>

### ② GeoBCP — a posterior over the interval *(meta-uncertainty)*

A local interval is itself **estimated** — in data-sparse areas from just a handful of points. **GeoBCP** puts a *posterior* over each location's threshold, so you can tell "wide because genuinely uncertain" from "wide/narrow but barely supported": posterior spread, Kish effective sample size, and the probability the interval is uninformative. → `GeoConformalRegressor(..., bayesian=True)` · walkthrough: **[`example/geobcp_tutorial.ipynb`](example/geobcp_tutorial.ipynb)**

### ③ GeoUniCP — validity from the observation design

When the calibration data were **not** a random sample of the places you map — surveys that over-sample some places, whole counties entering together, monitors at convenient sites, models carried into new regions — kernel methods can silently lose coverage. **GeoUniCP** (`geoconformal.unicp`) takes its calibration weights from the [observation design](#the-framework) and its locality from a regression-kriged score, so coverage of the unobserved places holds in finite samples under any spatial dependence. When no known design supports a guarantee, it reports **diagnostics** instead.

```python
from geoconformal import GeoUniCP

# Poisson sample with known inclusion probabilities
m = GeoUniCP(design="poisson", alpha=0.1).fit(X_obs, y_obs, coords_obs, pi=pi_obs)
res = m.predict(X_new, coords_new, pi=pi_new)        # res.lower, res.upper, res.frac_infinite

# Whole clusters (e.g. counties), or a random audit of a new region
GeoUniCP(design="cluster").fit(X_obs, y_obs, coords_obs, clusters=county_obs).predict(X_new, coords_new, clusters=county_new)
GeoUniCP(design="audit").fit(X_src, y_src, coords_src, audit=(X_aud, y_aud, coords_aud)).predict(X_region, coords_region)

# Screen all unobserved places for y > c with false-discovery-rate control at q
flags = m.screen(X_new, coords_new, c=35.0, q=0.2, pi=pi_new)
```

### The engine & weight schemes

The classic classes are convenience wrappers over one engine, **`GeoConformalPrediction`**, which accepts **any** weight function plus an optional finite-sample correction:

| weight factory (`geoconformal.geocp.weights`) | method |
|---|---|
| `spatial_kernel_weights` | GeoCP / GeoBCP (Gaussian kernel on coordinates) |
| `joint_geo_feature_weights` | GeoSIMCP (geographic + feature kernel) |
| `adaptive_spatial_weights` | adaptive-bandwidth GeoCP |
| `covariate_shift_weights` | weighted CP under covariate shift (Tibshirani 2019) |
| `knn_weights` | localized CP (Guan 2023) |
| `uniform_weights` | standard split CP |
| `rbf_feature_weights` | RBF kernel in feature space |

**Finite-sample correction (`include_test_atom=True`)** — the unobserved test point contributes its own atom at `+∞` (Tibshirani et al. 2019), restoring finite-sample coverage on small/sparse calibration sets; where local data cannot certify the level the interval becomes `+∞` (an honest abstention). With `uniform_weights` the engine reduces **exactly** to standard split CP.

---

## Choosing a method

| Your situation | Use |
|---|---|
| Only coordinates, or a spatially smooth error surface | **GeoCP** |
| Features available **and** nearby points can belong to different regimes | **GeoSIMCP** (tune `lambda`; `distance_metric='mnd'` if one feature dominates) |
| You need to know **how reliable** each interval is | **GeoBCP** (`bayesian=True`) |
| **The calibration sample is not random** w.r.t. where you map (unequal probabilities, clusters, convenience sites, a new region) | **GeoUniCP** (`design=...`) |
| Small / sparse calibration (kernel methods) | add **`include_test_atom=True`** (abstains with `+∞` where unsupported) |
| Non-spatial covariate shift / localized / plain baseline | `covariate_shift_weights` / `knn_weights` / `uniform_weights` |

```
Is the calibration sample random w.r.t. where you map?
   │ no  → GeoUniCP (design = poisson / stratified / cluster / audit)
   │ yes
   ▼
Only coordinates? ───────── yes → GeoCP        no → GeoSIMCP (regimes) / GeoCP
   ▼
Need per-interval reliability? ── yes → GeoBCP (bayesian=True)
```

The concerns **compose** — e.g. GeoSIMCP + `include_test_atom=True`, or spatial weights + Bayesian (GeoBCP).

---

## API reference

<details>
<summary><b>Classic classes</b> — <code>GeoConformalSpatialRegression</code> / <code>GeoSIMConformalSpatialRegression</code></summary>

```python
from geoconformal import GeoConformalSpatialRegression, GeoSIMConformalSpatialRegression

geo_cp = GeoConformalSpatialRegression(
    predict_f,              # Callable: model's predict function
    nonconformity_score_f,  # optional: custom score(pred, gt); default |pred - true|
    miscoverage_level,      # e.g. 0.1 for 90% intervals
    bandwidth,              # Gaussian kernel bandwidth
    coord_calib, coord_test, X_calib, y_calib, X_test, y_test,
    include_test_atom=False,  # True → finite-sample +∞ atom
)

geo_simcp = GeoSIMConformalSpatialRegression(
    ...,                          # all of the above, plus:
    lambda_weight=0.5,            # [0,1]; 1.0 = pure GeoCP (default)
    distance_metric='euclidean',  # 'euclidean' or 'mnd'
    standardize_weights=True, X_calib_weight=None, X_test_weight=None,
)
```
</details>

<details>
<summary><b>Engine &amp; GeoBCP</b> — <code>GeoConformalRegressor</code> / <code>GeoConformalPrediction</code></summary>

```python
from geoconformal import GeoConformalRegressor
reg = GeoConformalRegressor(model.predict, X_calib, y_calib, coords_calib,
                            bandwidth=0.15, miscoverage_level=0.1)
res  = reg.geo_conformalize(X_test, y_test, coords_test)                                   # point estimate
bres = reg.geo_conformalize(X_test, y_test, coords_test, bayesian=True, beta=0.9, num_mc=1000)  # GeoBCP

from geoconformal import GeoConformalPrediction
from geoconformal.geocp.weights import spatial_kernel_weights
geo = GeoConformalPrediction(model.predict, X_calib, y_calib,
                             spatial_kernel_weights(coords_calib, bandwidth=0.15), miscoverage_level=0.1)
geo.conformalize(X_test, y_test, coord_test=coords_test)
geo.bayesian_conformalize(X_test, y_test, coord_test=coords_test, beta=0.9)
```

`GeoCPResults`: `coverage`, `lower_bound`/`upper_bound`/`uncertainty`, `frac_infinite`, `mean_width_finite`, and (Bayesian) `n_eff`, `posterior_std`, `prob_infinite`.
</details>

<details>
<summary><b>GeoUniCP</b> — <code>geoconformal.unicp</code> (designs, screening, diagnostics)</summary>

```python
GeoUniCP(design="random", alpha=0.1, score="geo", kappa=None, train_frac=0.5, mean_model=None, seed=0)
    .fit(X, y, coords, pi=None, strata=None, clusters=None, audit=None)
    .predict(X, coords, pi=None, strata=None, clusters=None, gate=False, gamma=1.0)  # → GeoUniCPResults
    .screen(X, coords, c, q=0.1, pi=None, strata=None)                               # → bool array (FDR ≤ q)
```

- `design` ∈ `{"random","poisson","stratified","cluster","audit"}`; `score` ∈ `{"geo","studentized","absolute"}`.
- `GeoUniCPResults`: `.lower`, `.upper`, `.prediction`, `.threshold`, `.frac_infinite`, `.median_width`, `.coverage(y_true)`, `.to_frame()`, `.summary()`.
- Convenience-site tools: `unicp.weights.estimate_pi` / `overlap_diagnostics`, `predict(..., gate=True, gamma=...)`, `unicp.designs.audit_size`, `unicp.robust.gamma_box_quantile`. Explanation vectors (e.g. SHAP): `unicp.geoscore.fit_geo_score_multi` with `unicp.engines.quantile` for joint boxes.
</details>

<details>
<summary><b>Results, data preparation &amp; tuning</b></summary>

`GeoConformalResults` (classic classes): `geo_uncertainty`, `uncertainty`, `pred`, `upper_bound`, `lower_bound`, `coverage_probability`, and `.to_gpd()` → GeoDataFrame.

```python
import matplotlib.pyplot as plt
gdf = results.to_gpd()
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
gdf.plot(column='pred',            cmap='RdYlBu_r', legend=True, ax=axes[0], title='Predicted Values')
gdf.plot(column='geo_uncertainty', cmap='Reds',     legend=True, ax=axes[1], title='Prediction Uncertainty')
plt.tight_layout(); plt.show()
```

**Data split** — train (fit model) → calibration (residuals) → validation (tune `bandwidth`/`lambda`) → test (final only). **Key parameters:** `miscoverage_level` (0.1→90%), `bandwidth` (Gaussian `exp(-0.5·(d/bw)²)`; grid-search `[0.1,0.5,1,2,3,5]`), `lambda_weight` (GeoSIMCP), `distance_metric` (`'euclidean'`/`'mnd'`), `standardize_weights`, `X_*_weight`, `nonconformity_score_f`. Tune on the validation set by minimising the interval score (width + miscoverage penalty) subject to valid coverage; the classic classes also expose the steps individually (`predict_geoconformal_uncertainty()` → `predict_confidence_interval()` → `coverage_probability()`).
</details>

---

## Citation

If you use this package in your research, please cite:

**GeoCP:**
```bibtex
@article{lou2025geoconformal,
  title={Geoconformal prediction: a model-agnostic framework for measuring the uncertainty of spatial prediction},
  author={Lou, Xiayin and Luo, Peng and Meng, Liqiu},
  journal={Annals of the American Association of Geographers},
  volume={115},
  number={8},
  pages={1971--1998},
  year={2025},
  publisher={Taylor \& Francis}
}
```

**GeoSIMCP:**
```bibtex
@article{luo2025geosimcp,
  title={Quantifying uncertainty in spatial prediction for nonstationary spatial processes},
  author={Luo, Peng},
  journal={Annals of the American Association of Geographers},
  year={2026}
}
```

**GeoBCP / Weighted Bayesian Conformal Prediction** (the `geoconformal.geocp` framework):
```bibtex
@article{lou2026wbcp,
  title={Weighted Bayesian Conformal Prediction},
  author={Lou, Xiayin and Luo, Peng},
  journal={arXiv preprint arXiv:2604.06464},
  year={2026}
}
```

**GeoUniCP** (the `geoconformal.unicp` framework):
```bibtex
@article{luo2026geounicp,
  title={GeoUniCP: Geographic Conformal Prediction Whose Validity Follows the Observation Design},
  author={Luo, Peng},
  year={2026},
  note={Preprint}
}
```

## Contact

`geoconformal` is maintained by [Peng Luo](https://peng-luo.com), Assistant Professor in the [School of Earth, Environment, and Sustainability](https://sees.uiowa.edu/) at the University of Iowa and head of the [Trustworthy GeoAI Lab (TrustGeoAI)](https://peng-luo.com/lab.html) ([Homepage](https://peng-luo.com) · [Google Scholar](https://scholar.google.com/citations?user=Okwd550AAAAJ&hl=en) · [GitHub](https://github.com/pengtum)).

Questions and suggestions are welcome through [GitHub issues](https://github.com/pengtum/geoconformal/issues) or via [Peng Luo's homepage](https://peng-luo.com).

## License

MIT License
