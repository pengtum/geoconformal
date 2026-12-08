"""Cluster samples: whole clusters enter the sample, targets are units.

When whole clusters are sampled, exchange between single units is degenerate (a unit's cluster
mates are observed if and only if it is), so exchange acts on whole clusters. For a target unit in
an unsampled cluster g of size m_g, put an atom of mass w_g * m_g at +infinity and take the
(1 - alpha) quantile of the calibration scores, each weighted by its cluster's weight. Then

    E[ number of target units not covered ] <= alpha * E[ number of target units ],

for any dependence within and between clusters; w_g = 1 for a simple random sample of clusters and
(1 - pi_g) / pi_g for a Poisson sample of clusters with known inclusion probabilities pi_g.
"""
import numpy as np


def cluster_atom_quantile(S_cal, cl_cal, cl_test, sizes, alpha, w_cluster=None, target="unit"):
    """S_cal: unit scores of the calibration clusters; cl_cal, cl_test: integer cluster ids;
    sizes[g]: number of units of cluster g; w_cluster: cluster weights indexed by cluster id
    (default equal).

    target="unit"          the ratio guarantee above (atom w_g m_g; wide when there are few clusters)
    target="cluster_mean"  E sum over target clusters of the miscovered fraction <= alpha E(number of
                           target clusters): each cluster has total weight w_g, unit weight w_g / m_g
                           and atom w_g, so the interval is finite once there are about 1 / alpha
                           calibration clusters of similar weight."""
    S = np.asarray(S_cal, float); o = np.argsort(S); Ss = S[o]
    cl_cal = np.asarray(cl_cal); cl_test = np.asarray(cl_test); sizes = np.asarray(sizes, float)
    wc = np.ones(int(max(cl_cal.max(), cl_test.max())) + 1) if w_cluster is None else np.asarray(w_cluster, float)
    wu = wc[cl_cal] if target == "unit" else wc[cl_cal] / sizes[cl_cal]
    cs = np.cumsum(wu[o])
    atom = wc[cl_test] * (sizes[cl_test] if target == "unit" else 1.0)
    tot = cs[-1] + atom
    idx = np.searchsorted(cs, (1 - alpha) * tot - 1e-9 * tot, side="left")
    q = np.full(len(cl_test), np.inf); ok = idx < len(Ss)
    q[ok] = Ss[idx[ok]]
    return q
