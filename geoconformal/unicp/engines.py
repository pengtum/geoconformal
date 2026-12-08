"""The calibration engine: the exchange-weighted step quantile with the target's atom at +infinity."""
import numpy as np


def quantile(S_cal, w_cal, w_test, alpha, loc=None, level=None, chunk=3000):
    """Per-target threshold q_j = inf{s : F_j(s) >= 1 - alpha}, where F_j puts mass w_i * fac_ij on
    each calibration score S_i and w_j * atom_j on +infinity (normalized). q_j = +inf when the atom
    alone keeps F_j below the level. `loc` is an optional Localizer (see `localizers`); `level`
    overrides 1 - alpha (for example ceil((1 - alpha)(n + 1)) / n to reproduce the published GeoCP,
    which has no atom)."""
    S_cal = np.asarray(S_cal, float); w_cal = np.asarray(w_cal, float); w_test = np.asarray(w_test, float)
    lev = 1 - alpha if level is None else level
    o = np.argsort(S_cal); Ss = S_cal[o]; wc = w_cal[o]
    m = len(w_test); q = np.empty(m)
    if loc is None:
        cs = np.cumsum(wc)
        tot = cs[-1] + w_test
        idx = np.searchsorted(cs, lev * tot - 1e-9 * tot, side="left")
        q = np.full(m, np.inf); ok = idx < len(Ss)
        q[ok] = Ss[idx[ok]]
        return q
    for a in range(0, m, chunk):
        sl = slice(a, min(m, a + chunk))
        Wm = loc.fac(sl)[:, o] * wc[None, :]
        cs = np.cumsum(Wm, axis=1)
        tot = cs[:, -1] + w_test[sl] * loc.atom(sl)
        idx = (cs < (lev * tot)[:, None] - 1e-9 * tot[:, None]).sum(1)
        qq = np.full(len(idx), np.inf)
        ok = (idx < len(Ss)) & (tot > 0)
        qq[ok] = Ss[idx[ok]]
        q[sl] = qq
    return q
