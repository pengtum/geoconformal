"""Screening all unobserved places: which targets have y_j > c_j, with false discovery rate control.

weighted_pvalues  conformal p-values with exchange weights and the target's atom
bh / ebh          Benjamini-Hochberg on p-values / e-BH on e-values
wcs               weighted conformalized selection (Jin & Candes 2023), exact and vectorized
cc_wbh            CC-wBH: BH on the weighted conformal p-values, calibrated conditionally on each set
                  A = C u {j} (Lee & Ren 2024) and run as e-BH. Controls the false discovery rate at q over
                  all unobserved units for any fixed map when the units have fixed exchange weights (Poisson,
                  conditional Poisson, simple random and stratified samples), with the clip score of
                  `clip_scores` and permanent unit IDs to break ties.
"""
import numpy as np


def _screening_keys(V_cal, Vhat, id_cal, id_test, *, swaps=False):
    V_cal, Vhat = np.asarray(V_cal), np.asarray(Vhat)
    scores = np.concatenate((V_cal, Vhat))
    if id_cal is None and id_test is None:
        if swaps and len(np.unique(scores)) < len(scores):
            raise ValueError("Tied scores require permanent id_cal and id_test for screening swaps.")
        return V_cal, Vhat
    if id_cal is None or id_test is None:
        raise ValueError("Supply both id_cal and id_test, or neither.")
    id_cal, id_test = np.asarray(id_cal), np.asarray(id_test)
    if id_cal.shape != V_cal.shape or id_test.shape != Vhat.shape:
        raise ValueError("Unit IDs must have the same shape as their scores.")
    ids = np.concatenate((id_cal, id_test))
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Unit IDs must be unique across calibration and target units.")
    order = np.lexsort((ids, scores))
    ranks = np.empty(len(order), dtype=int)
    ranks[order] = np.arange(len(order))
    return ranks[:len(V_cal)], ranks[len(V_cal):]


def _weighted_pvalues(cal_key, w_cal, test_key, w_test):
    order = np.argsort(cal_key)
    cumulative = np.r_[0.0, np.cumsum(np.asarray(w_cal, float)[order])]
    # Keys are distinct with permanent IDs. With scores alone, include all ties.
    base = cumulative[np.searchsorted(cal_key[order], test_key, side="right")]
    w_test = np.asarray(w_test, float)
    return (base + w_test) / (cumulative[-1] + w_test), base, cumulative[-1]


def weighted_pvalues(V_cal, w_cal, Vhat, w_test, *, id_cal=None, id_test=None):
    """Lower-tail ranks with a self atom and permanent IDs to break score ties.

    IDs must be fixed independently of calibration and target roles, and unique
    across the pooled units. Without IDs, all equal calibration scores count
    towards the p-value.
    """
    cal_key, test_key = _screening_keys(V_cal, Vhat, id_cal, id_test)
    return _weighted_pvalues(cal_key, w_cal, test_key, w_test)


def _bh_thresholds(m, q):
    return q * np.arange(1, m + 1) / m


def bh(p, q):
    p = np.asarray(p); m = len(p)
    if m == 0:
        return np.zeros(0, bool)
    ps = np.sort(p)
    thresholds = _bh_thresholds(m, q)
    ok = np.flatnonzero(ps <= thresholds)
    return p <= thresholds[ok[-1]] if len(ok) else np.zeros(m, bool)


def ebh(e, q):
    """e-BH (Wang & Ramdas 2022): reject the k* largest e-values, k* = max{k: e_(k) >= m/(q k)}.
    Valid for compound e-values (Ignatiadis, Wang & Ramdas 2024)."""
    e = np.asarray(e, float); m = len(e)
    es = np.sort(e)[::-1]
    ok = np.flatnonzero(es >= m / (q * np.arange(1, m + 1)))
    if len(ok) == 0:
        return np.zeros(m, bool)
    return e >= es[ok[-1]]


def _prune(R1, size):
    if not R1.any():
        return R1.copy()
    kk = np.sort(size[R1])
    r_ok = np.flatnonzero(np.arange(1, len(kk) + 1) >= kk)
    return R1 & (size <= r_ok[-1] + 1) if len(r_ok) else np.zeros(len(R1), bool)


def wcs(V_cal, w_cal, Vhat, w_test, q, rng=None, *, id_cal=None, id_test=None):
    """Vectorised WCS with permanent IDs to break ties in screening scores."""
    m = len(Vhat)
    cal_key, test_key = _screening_keys(V_cal, Vhat, id_cal, id_test, swaps=True)
    p, base, W = _weighted_pvalues(cal_key, w_cal, test_key, w_test)
    cand = np.flatnonzero(p <= q)
    z = np.zeros(m, bool)
    if len(cand) == 0:
        return dict(R1=z, dtm=z, hete=z)
    order = np.argsort(test_key)
    ordered_base = base[order]
    position = np.empty(m, int)
    position[order] = np.arange(m)
    thresholds = _bh_thresholds(m, q)
    ksz = np.ones(m, int)
    for j in cand:
        pos = position[j]
        weight = w_test[j]
        # The other auxiliary p-values remain ordered. The tested unit's
        # own auxiliary p-value is zero, which occupies the first BH rank.
        auxiliary = np.r_[ordered_base[:pos], ordered_base[pos + 1:] + weight] / (W + weight)
        ok = np.flatnonzero(auxiliary <= thresholds[1:])
        if len(ok):
            ksz[j] = ok[-1] + 2
    R1 = np.zeros(m, bool)
    R1[cand] = p[cand] <= thresholds[ksz[cand] - 1]
    out = dict(R1=R1, dtm=_prune(R1, ksz.astype(float)))
    if rng is not None:
        out["hete"] = _prune(R1, rng.random(m) * ksz)
    return out


# ------------------------------------------------------------------ CC-wBH
def cc_wbh_evalues(V_cal, w_cal, Vhat, w_test, q, gamma=1.0, alloc="greedy", g_cal=None, g_test=None,
                   id_cal=None, id_test=None):
    """E-values of CC-wBH (conditionally calibrated weighted BH) for every target.

    Base rule: BH at level q' = gamma q on the (pooled) weighted conformal p-values. For each base
    rejection j, the bag is A_j = C u {j}; for every swappable bag element k (all of A_j, or with
    groups only those in j's group: Mondrian / stratified Pi) the base rule is rerun with k as the
    test unit, giving delta_k (k rejected) and r_k (#rejections). Element costs
    c_k = Pi(k|A) m / (q' r_k) are funded greedily (cheapest first, ties by score) while the total
    stays <= 1; e_j = m / (q' r_j * funded total) if j is funded, else 0 (alloc='greedy'), or
    e_j = m / (q' r_j beta(A_j)) with beta = sum of all costs (alloc='uniform'). Every bag then
    satisfies sum_k Pi(k|A) e_A(k) <= 1, so e-BH_q has FDR <= q when V_j = Vhat_j on nulls (clip
    score). Speed-ups (do not change the result): (1) units whose weighted p-value exceeds q'
    under every possible swap are dropped from the counting; (2) the per-element BH count is a
    bincount over entry ranks ceil(m P / q') instead of a sort.

    Conditions: gamma > 0 must be fixed given the training fold
    (never tuned on calibration outcomes); on real data gamma = 0.9 avoids the e-BH cliff (bag
    budgets often sit just above 1). Groups: stratified SRSWOR with fixed n_h, weights constant
    (or product-form) within strata, swaps restricted to j's stratum (validity by conditioning on
    the other strata). Use permanent population IDs (id_cal / id_test) to break ties in
    score in every swap. IDs may be omitted when all pooled scores are distinct. Greedy
    allocation orders equal costs by the same score/ID order."""
    V_cal = np.asarray(V_cal, float); w_cal = np.asarray(w_cal, float)
    Vhat = np.asarray(Vhat, float); w_test = np.asarray(w_test, float)
    m = len(Vhat)
    if m == 0:
        return np.zeros(0)
    equal_weight_reduction = (
        gamma == 1 and g_cal is None
        and np.all(w_cal == w_test[0]) and np.all(w_test == w_test[0])
    )
    if equal_weight_reduction and w_test[0] > 0:
        # A common rescaling preserves every rank and makes the rank sums exact.
        w_cal, w_test = np.ones_like(w_cal), np.ones_like(w_test)
    cal_key, test_key = _screening_keys(V_cal, Vhat, id_cal, id_test, swaps=True)
    p, base, W = _weighted_pvalues(cal_key, w_cal, test_key, w_test)
    q0 = gamma * q
    thresholds = _bh_thresholds(m, q0)
    R = bh(p, q0)
    e = np.zeros(m)
    if not R.any():
        return e
    grouped = g_cal is not None
    if grouped:
        g_cal = np.asarray(g_cal); g_test = np.asarray(g_test)
    # (1) prefilter: P_kl >= (base_l - max w_cal + w_l) / (W + max w_test + w_l)  for every bag/swap
    lb = (base - w_cal.max() + w_test) / (W + w_test.max() + w_test)
    Lc_all = np.flatnonzero(lb <= thresholds[-1])
    for j in np.flatnonzero(R):
        bag_key = np.r_[cal_key, test_key[j]]
        order = np.argsort(bag_key)
        bag_key = bag_key[order]
        wb = np.r_[w_cal, w_test[j]][order]
        gb = np.r_[g_cal, g_test[j]][order] if grouped else None
        jj = int(np.searchsorted(bag_key, test_key[j]))
        cum = np.cumsum(wb); WA = cum[-1]
        Lc = Lc_all[Lc_all != j]
        wo = w_test[Lc]
        pos = np.searchsorted(bag_key, test_key[Lc])           # earlier score/ID pairs
        F = np.r_[0.0, cum][pos]
        pk = cum / WA                                         # inclusive weighted rank (= p-value as test)
        swap = (gb == gb[jj]) if grouped else np.ones(len(bag_key), bool)
        ks = np.flatnonzero((pk <= thresholds[-1]) & swap)    # others can never be rejected
        if len(ks) == 0 or jj not in ks:
            continue
        below = pos[None, :] > ks[:, None]
        P = (F[None, :] - wb[ks, None] * below + wo[None, :]) / (WA - wb[ks, None] + wo[None, :])
        rmax = len(Lc) + 1
        rho = np.searchsorted(thresholds[:rmax], np.c_[pk[ks], P]) + 1
        nk = len(ks)
        cnt = np.bincount((np.arange(nk)[:, None] * (rmax + 2) + rho).ravel(),
                          minlength=nk * (rmax + 2)).reshape(nk, rmax + 2)[:, 1:rmax + 1]
        Ncum = np.cumsum(cnt, axis=1)                         # N_k(r), r = 1..rmax
        okr = Ncum >= np.arange(1, rmax + 1)[None, :]
        rk = np.where(okr.any(1), rmax - np.argmax(okr[:, ::-1], axis=1), 0)
        rk = np.minimum(rk, m)
        dk = (rk > 0) & (pk[ks] <= thresholds[rk - 1])
        WAg = wb[swap].sum()
        cost = wb[ks][dk] / WAg * m / (q0 * rk[dk])
        jrow = int(np.flatnonzero(ks == jj)[0])
        if not dk[jrow]:
            continue
        full_e = m / (q0 * rk[jrow])
        if alloc == "uniform":
            allocated_cost = cost.sum()
        else:
            kk = ks[dk]
            od = np.lexsort((bag_key[kk], cost))
            cs_ = np.cumsum(cost[od])
            nf = np.searchsorted(cs_, 1 + 1e-12, side="right")
            if jj not in kk[od[:nf]]:
                continue
            allocated_cost = cs_[nf - 1]
        # Lemma S8.1 gives a budget at most one in this case. Rounding at one
        # can otherwise put an e-value just below the e-BH cutoff.
        if equal_weight_reduction:
            allocated_cost = min(allocated_cost, 1.0)
        if allocated_cost > 0:
            e[j] = full_e / allocated_cost
    return e


def cc_wbh(V_cal, w_cal, Vhat, w_test, q, gamma=1.0, alloc="greedy", g_cal=None, g_test=None,
           *, id_cal=None, id_test=None):
    """Run e-BH on CC-wBH e-values, using permanent IDs for tied screening scores."""
    e = cc_wbh_evalues(V_cal, w_cal, Vhat, w_test, q, gamma, alloc, g_cal, g_test,
                      id_cal=id_cal, id_test=id_test)
    return ebh(e, q)


def clip_scores(y_cal, center_cal, center_test, c):
    """Clip scores for screening H_j: y_j <= c_j (Jin & Candes 2023), with a center fixed given the training fold.

    Calibration: V_i = M 1{y_i > c_i} + c_i 1{y_i <= c_i} - center_i; targets: Vhat_j = c_j - center_j,
    with M larger than every possible value. `c` is a scalar threshold or a pair (c_cal, c_test).
    Returns (V_cal, Vhat)."""
    y_cal = np.asarray(y_cal, float)
    cen_C = np.asarray(center_cal, float); cen_T = np.asarray(center_test, float)
    c_cal, c_test = (c, c) if np.isscalar(c) else (np.asarray(c[0], float), np.asarray(c[1], float))
    max_center = max(np.abs(cen_C).max(), np.abs(cen_T).max())
    M = np.max(np.abs(c_cal)) + 2 * max_center + 1
    V = M * (y_cal > c_cal) + c_cal * (y_cal <= c_cal) - cen_C
    Vhat = c_test - cen_T
    return V, Vhat
