import numpy as np
import pandas as pd
WEBB = np.array([-np.sqrt(1.5), -1, -np.sqrt(0.5), np.sqrt(0.5), 1, np.sqrt(1.5)])

def dummies(codes):
    k = codes.max() + 1
    M = np.zeros((len(codes), k))
    M[np.arange(len(codes)), codes] = 1.0
    return M[:, 1:]

def design(s, xcols, fe):
    parts = [s[xcols].values.astype(float), np.ones((len(s), 1)), dummies(pd.factorize(s.company.values)[0])]
    if fe:
        parts.append(dummies(pd.factorize(s[fe].values)[0]))
    return np.column_stack(parts)

def fit(s, y, xcols, fe):
    X = design(s, xcols, fe)
    try:
        b, *_ = np.linalg.lstsq(X, s[y].values.astype(float), rcond=None)
    except np.linalg.LinAlgError:
        return (np.full(len(xcols), np.nan), X)
    return (b[:len(xcols)], X)

def resid(s, col, fe):
    X = design(s, [], fe)
    b, *_ = np.linalg.lstsq(X, s[col].values.astype(float), rcond=None)
    return s[col].values - X @ b

class Runner:

    def __init__(self, seed=20261115, B_pairs=1000, B_wild=4999):
        self.rng = np.random.default_rng(seed)
        self.Bp, self.Bw = (B_pairs, B_wild)
        self.res = []

    def pairs_ci(self, s, y, xcols, fe, k):
        comps = s.company.unique()
        grp = {c: s[s.company == c] for c in comps}
        out = []
        for _ in range(self.Bp):
            bs = pd.concat([grp[c].assign(company=f'{c}_{i}') for i, c in enumerate(self.rng.choice(comps, len(comps)))])
            out.append(fit(bs, y, xcols, fe)[0][k])
        return np.nanpercentile(out, [2.5, 97.5])

    def wild_p(self, s, y, xcols, fe, k):
        b, X = fit(s, y, xcols, fe)
        yy = s[y].values.astype(float)
        X0 = np.delete(X, k, axis=1)
        b0, *_ = np.linalg.lstsq(X0, yy, rcond=None)
        f0, e0 = (X0 @ b0, yy - X0 @ b0)
        cl = pd.factorize(s.company.values)[0]
        G = cl.max() + 1
        pinv = np.linalg.pinv(X)[k]
        st = np.array([pinv @ (f0 + e0 * self.rng.choice(WEBB, G)[cl]) for _ in range(self.Bw)])
        return float((np.abs(st) >= abs(b[k])).mean())

    def run(self, label, s, y, xcols, k=0, fe='qoy', loo=True, min_n=40, min_g=6, min_per=3, **tags):
        s = s.dropna(subset=[y] + xcols)
        s = s[np.isfinite(s[[y] + xcols].astype(float)).all(axis=1)]
        s = s[s.groupby('company')[y].transform('size') >= min_per]
        G = s.company.nunique()
        r = dict(label=label, outcome=y, x=xcols[k], fe=fe, n=len(s), insurers=G, **tags)
        if len(s) < min_n or G < min_g:
            self.res.append(r)
            return r
        b, _ = fit(s, y, xcols, fe)
        lo, hi = self.pairs_ci(s, y, xcols, fe, k)
        pw = self.wild_p(s, y, xcols, fe, k)
        xv = s[xcols[k]]
        treated = int((xv > 0).sum()) if set(np.unique(xv)) <= {0.0, 1.0} else np.nan
        r.update(coef=b[k], ci_lo=lo, ci_hi=hi, wild_p=pw, treated_obs=treated, mean_y=s[y].mean(), sd_x=xv.std(), other=';'.join((f'{c}={v:.4g}' for c, v in zip(xcols, b) if c != xcols[k])))
        if loo:
            lv = sorted(((c, fit(s[s.company != c], y, xcols, fe)[0][k]) for c in s.company.unique()), key=lambda z: z[1])
            r.update(loo_min=lv[0][1], loo_min_drop=lv[0][0], loo_max=lv[-1][1], loo_max_drop=lv[-1][0])
        self.res.append(r)
        return r

    def frame(self):
        return pd.DataFrame(self.res)
