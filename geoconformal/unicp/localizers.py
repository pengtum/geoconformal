"""Localizers: per-target multiplicative factors on the calibration weights and on the target's atom.

Two kinds:

* valid localizers keep the guarantee: a kernel around a *random* center drawn near the target
  (Hore & Barber), with bandwidths fixed given the training fold (`rlcp`, `rlcp_plus`), and
  conditioning on a group fixed in advance (`mondrian`);
* kernels centered at the target itself (`test_centered`, the GeoCP kernel; `joint_test_centered`,
  the GeoSIMCP kernel; `knn_test_centered`, the LSCP neighbors) change with the target, so they are
  not an exchange distribution and carry no design guarantee. They are kept so that the published
  methods can be expressed as settings of the same calibration.

A Localizer exposes fac(sl) -> (len(sl), n_cal) and atom(sl) -> (len(sl),) for a slice sl of the
targets, so the engine can stream over many targets.
"""
import numpy as np
from scipy.spatial import cKDTree

VALID = "valid"
BASELINE = "no design guarantee (kernel centered at the target)"


def sqd(A, B):
    """Squared Euclidean distances between the rows of A and B."""
    A = np.asarray(A, float); B = np.asarray(B, float)
    return np.maximum((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T, 0)


class Localizer:
    def __init__(self, fac, atom, status, name):
        self.fac, self.atom, self.status, self.name = fac, atom, status, name

    def __repr__(self):
        return f"<Localizer {self.name}: {self.status}>"


def none(n_cal):
    """No localization."""
    return Localizer(lambda sl: np.ones((sl.stop - sl.start, n_cal)),
                     lambda sl: np.ones(sl.stop - sl.start), VALID, "none")


# ------------------------------------------------------------------ valid localizers
def _logphi(D2, h):
    return -np.log(2 * np.pi * h ** 2) - 0.5 * D2 / h ** 2


def rlcp(s_cal, s_test, h, rng, h_cal=None, h_test=None):
    """Randomized kernel (Hore & Barber 2025): each target j gets a random center
    s~_j = s_j + h_j * N(0, I_2); calibration unit i gets the factor phi_{h_i}(s~_j - s_i) and the
    atom phi_{h_j}(s~_j - s_j), phi the normalized 2-D Gaussian density (needed when bandwidths
    vary by unit). h is a scalar, or per-unit bandwidths h_cal / h_test fixed given the training fold."""
    s_cal = np.asarray(s_cal, float); s_test = np.asarray(s_test, float)
    hc = np.full(len(s_cal), float(h)) if h_cal is None else np.asarray(h_cal, float)
    ht = np.full(len(s_test), float(h)) if h_test is None else np.asarray(h_test, float)
    xi = rng.standard_normal(s_test.shape)
    stil = s_test + ht[:, None] * xi
    # a common per-row factor cancels in the weighted quantile; subtracting the atom's log-density
    # keeps exp() in floating-point range
    ref = _logphi((ht ** 2) * (xi ** 2).sum(1), ht)

    def fac(sl):
        return np.exp(_logphi(sqd(stil[sl], s_cal), hc[None, :]) - ref[sl, None])

    def atom(sl):
        return np.ones(sl.stop - sl.start)          # = exp(ref - ref)

    return Localizer(fac, atom, VALID, "rlcp")


def knn_bandwidth(ref, w_ref, query, w_query, kappa, kmax=1024, floor=1e-9):
    """Bandwidth of unit k: the smallest radius around s_k that holds kappa * w_k of the training
    fold's design weight. It depends on k only through (s_k, w_k) and on the training fold, so it is
    fixed given the training fold; bandwidths widen where the design samples sparsely."""
    ref = np.asarray(ref, float); query = np.asarray(query, float)
    kmax = int(min(kmax, len(ref)))
    dist, idx = cKDTree(ref).query(query, k=kmax)
    dist = dist.reshape(len(query), kmax); idx = idx.reshape(len(query), kmax)
    cw = np.cumsum(np.asarray(w_ref)[idx], axis=1)
    pos = (cw < (kappa * np.asarray(w_query))[:, None]).sum(1)
    return np.maximum(dist[np.arange(len(pos)), np.minimum(pos, kmax - 1)], floor)


def rlcp_plus(s_cal, s_test, s_train, w_cal, w_test, w_train, kappa, rng, floor=1e-9):
    """Randomized kernel with design-weighted nearest-neighbor bandwidths from the training fold."""
    hc = knn_bandwidth(s_train, w_train, s_cal, w_cal, kappa, floor=floor)
    ht = knn_bandwidth(s_train, w_train, s_test, w_test, kappa, floor=floor)
    loc = rlcp(s_cal, s_test, 1.0, rng, h_cal=hc, h_test=ht)
    loc.name = "rlcp_plus"
    return loc


def mondrian(g_cal, g_test):
    """Condition on the target's group (a region, a stratum, a class fixed in advance)."""
    g_cal = np.asarray(g_cal); g_test = np.asarray(g_test)
    return Localizer(lambda sl: (g_cal[None, :] == g_test[sl][:, None]).astype(float),
                     lambda sl: np.ones(sl.stop - sl.start), VALID, "mondrian")


def compose(*locs):
    """Independent localizers multiply."""
    st = VALID if all(l.status == VALID for l in locs) else BASELINE
    return Localizer(lambda sl: np.prod([l.fac(sl) for l in locs], axis=0),
                     lambda sl: np.prod([l.atom(sl) for l in locs], axis=0), st,
                     "*".join(l.name for l in locs))


# ------------------------------------------------------------------ kernels centered at the target
def gauss(D2, h):
    return np.exp(-0.5 * D2 / h ** 2)


def test_centered(s_cal, s_test, h, atom=True):
    """Gaussian kernel K_h(s_i - s_j) centered at the target. atom=False is the published GeoCP
    weighting; atom=True adds the target's atom K(0) = 1."""
    s_cal = np.asarray(s_cal, float); s_test = np.asarray(s_test, float)
    return Localizer(lambda sl: gauss(sqd(s_test[sl], s_cal), h),
                     (lambda sl: np.ones(sl.stop - sl.start)) if atom else
                     (lambda sl: np.zeros(sl.stop - sl.start)), BASELINE,
                     "test_centered_kernel_with_atom" if atom else "geocp_kernel")


def joint_test_centered(s_cal, x_cal, s_test, x_test, lam, h, atom=False):
    """GeoSIMCP kernel exp(-0.5 (lam d_geo^2 + (1 - lam) d_feat^2) / h^2) centered at the target."""
    s_cal = np.asarray(s_cal, float); s_test = np.asarray(s_test, float)
    x_cal = np.asarray(x_cal, float); x_test = np.asarray(x_test, float)
    return Localizer(lambda sl: gauss(lam * sqd(s_test[sl], s_cal) + (1 - lam) * sqd(x_test[sl], x_cal), h),
                     (lambda sl: np.ones(sl.stop - sl.start)) if atom else
                     (lambda sl: np.zeros(sl.stop - sl.start)), BASELINE, "geosimcp_kernel")


def knn_test_centered(s_cal, s_test, k):
    """LSCP (Mao, Martin & Reich 2024): equal weights on the k nearest calibration units of the
    target, no atom."""
    tree = cKDTree(np.asarray(s_cal, float))

    def fac(sl):
        _, idx = tree.query(np.asarray(s_test, float)[sl], k=k)
        F = np.zeros((sl.stop - sl.start, len(s_cal)))
        F[np.arange(F.shape[0])[:, None], idx.reshape(F.shape[0], -1)] = 1.0
        return F
    return Localizer(fac, lambda sl: np.zeros(sl.stop - sl.start), BASELINE, "lscp_knn")
