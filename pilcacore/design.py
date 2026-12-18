"""Chance-constrained NSGA-III, TOPSIS and counterfactual redesign for one gradation (NumPy only)."""
import numpy as np
import pandas as pd
from itertools import combinations

GENES = ["RAP (%)", "RAS (%)", "TRAS", "PGV", "OBC (%)", "PT", "Tp (°C)"]

# ---------- NSGA-III machinery ----------
def das_dennis(m, p):
    pts = []
    for c in combinations(range(p + m - 1), m - 1):
        a = np.diff(np.r_[-1, c, p + m - 1]) - 1; pts.append(a / p)
    return np.array(pts)

def cdom_sort(F, CV):
    """Fronts by constraint domination: feasible before infeasible, infeasible ranked by CV, feasible by Pareto rank."""
    n = len(F); feas = CV <= 0
    dom = [[] for _ in range(n)]; cnt = np.zeros(n, int)
    for i in range(n):
        for j in range(i + 1, n):
            if feas[i] and feas[j]:
                a = np.all(F[i] <= F[j]) and np.any(F[i] < F[j]); b = np.all(F[j] <= F[i]) and np.any(F[j] < F[i])
            elif feas[i] != feas[j]: a, b = feas[i], feas[j]
            else: a, b = CV[i] < CV[j], CV[j] < CV[i]
            if a: dom[i].append(j); cnt[j] += 1
            elif b: dom[j].append(i); cnt[i] += 1
    fronts = []; cur = list(np.where(cnt == 0)[0])
    while cur:
        fronts.append(cur); nxt = []
        for i in cur:
            for j in dom[i]:
                cnt[j] -= 1
                if cnt[j] == 0: nxt.append(j)
        cur = nxt
    return fronts

def niching(F, fronts, N, Z, rng):
    S = []; k = 0
    while len(S) + len(fronts[k]) <= N: S += fronts[k]; k += 1
    if len(S) == N: return np.array(S)
    last = fronts[k]; St = np.array(S + last); Fs = F[St]
    ideal = Fs.min(0); Fn = Fs - ideal; m = F.shape[1]
    ext = []
    for j in range(m):                                                 # extreme points by achievement scalarising function
        w = np.full(m, 1e-6); w[j] = 1; ext.append(Fn[np.argmin(np.max(Fn / w, 1))])
    try:
        a = np.linalg.solve(np.array(ext), np.ones(m)); icp = 1 / a
        if np.any(icp <= 1e-6) or np.any(~np.isfinite(icp)): raise np.linalg.LinAlgError
    except np.linalg.LinAlgError:
        icp = Fn.max(0)
    icp = np.where(icp <= 1e-6, Fn.max(0) + 1e-9, icp)
    Fn = Fn / icp
    Zu = Z / np.linalg.norm(Z, axis=1, keepdims=True)
    d = np.linalg.norm(Fn[:, None, :] - (Fn @ Zu.T)[:, :, None] * Zu[None], axis=2)
    pi = d.argmin(1); dist = d[np.arange(len(St)), pi]
    ns = len(S); rho = np.bincount(pi[:ns], minlength=len(Z))
    cand = list(range(ns, len(St))); chosen = []; active = np.ones(len(Z), bool)
    while len(S) + len(chosen) < N:
        jmin = np.where(active)[0]; jmin = jmin[rho[jmin] == rho[jmin].min()]; j = rng.choice(jmin)
        I = [c for c in cand if pi[c] == j]
        if not I: active[j] = False; continue
        c = min(I, key=lambda c: dist[c]) if rho[j] == 0 else rng.choice(I)
        chosen.append(c); cand.remove(c); rho[j] += 1
    return np.r_[np.array(S), St[chosen]].astype(int)

def sbx_pm(P1, P2, rng, eta_c=30, eta_m=20, pc=1.0):
    n = P1.shape[1]; C1, C2 = P1.copy(), P2.copy()
    for i in range(len(P1)):
        if rng.random() < pc:
            for j in range(n):
                if rng.random() < 0.5 and abs(P1[i, j] - P2[i, j]) > 1e-12:
                    u = rng.random(); b = (2 * u) ** (1 / (eta_c + 1)) if u <= 0.5 else (1 / (2 * (1 - u))) ** (1 / (eta_c + 1))
                    C1[i, j] = 0.5 * ((1 + b) * P1[i, j] + (1 - b) * P2[i, j]); C2[i, j] = 0.5 * ((1 - b) * P1[i, j] + (1 + b) * P2[i, j])
    C = np.vstack([C1, C2]); pm = 1 / n
    M = rng.random(C.shape) < pm; u = rng.random(C.shape)
    dq = np.where(u < 0.5, (2 * u) ** (1 / (eta_m + 1)) - 1, 1 - (2 * (1 - u)) ** (1 / (eta_m + 1)))
    C = np.where(M, C + dq, C)
    return np.clip(C, 0, 1 - 1e-9)


def pareto(F):
    n = len(F); keep = np.ones(n, bool)
    for i in range(n):
        if keep[i]:
            dom = np.all(F <= F[i], 1) & np.any(F < F[i], 1)
            if dom.any(): keep[i] = False
    return np.where(keep)[0]


def topsis(F, w=None):
    w = np.ones(F.shape[1]) / F.shape[1] if w is None else np.asarray(w) / np.sum(w)
    N = F / np.sqrt((F ** 2).sum(0)) * w
    best, worst = N.min(0), N.max(0)
    dp, dm = np.sqrt(((N - best) ** 2).sum(1)), np.sqrt(((N - worst) ** 2).sum(1))
    return dm / (dp + dm + 1e-12)


class Designer:
    """Optimise the recycled contents, binder and production of a mixture with a fixed gradation and volumetrics."""
    def __init__(self, engine, base, crit=None, n_e=200, n_rd=30, seed=0):
        self.eng, self.base, self.crit, self.n_e, self.n_rd, self.seed = engine, dict(base), crit or {}, n_e, n_rd, seed
        m = engine.meta
        self.grades = m["cat_levels"]["PGV"]
        self.obc = m["obc_rng"].get(str(float(base["NMAS (mm)"])), [4.5, 6.6])
        self.tp = m["tp_train"]; self.archive = []

    def decode(self, X):
        rows = []
        for x in X:
            r = dict(self.base)
            r["RAP (%)"] = 5 + 32.5 * x[0]; r["RAS (%)"] = 1.2 + 6.3 * x[1]
            r["TRAS"] = "PC-RAS" if x[2] < 0.5 else "PM-RAS"
            r["PGV"] = self.grades[min(int(x[3] * len(self.grades)), len(self.grades) - 1)]
            r["OBC (%)"] = self.obc[0] + (self.obc[1] - self.obc[0]) * x[4]
            r["PT"] = "HMA" if x[5] < 0.5 else "WMA"
            lo, hi = self.tp[r["PT"]]; r["Tp (°C)"] = lo + (hi - lo) * x[6]
            r["RBR (%)"] = (5 * r["RAP (%)"] + 25 * r["RAS (%)"]) / r["OBC (%)"]
            rows.append(r)
        return pd.DataFrame(rows)

    def evaluate(self, X):
        D, _ = self.eng.evaluate(self.decode(X), self.n_e, self.n_rd, self.seed, self.crit)
        self.archive.append(D)
        return np.column_stack([D["GWP"], D["RD_q90"], -D["E21_q10"]]), D["CV"].values

    def run(self, n_gen=40, p=8, progress=None):
        rng = np.random.default_rng(self.seed); Z = das_dennis(3, p); N = len(Z) + (len(Z) % 2)
        X = rng.random((N, 7)); F, CV = self.evaluate(X); hist = []
        for g in range(n_gen):
            idx = rng.integers(N, size=(N, 2)); win = np.where(CV[idx[:, 0]] <= CV[idx[:, 1]], idx[:, 0], idx[:, 1])
            Pm = X[win]; Off = sbx_pm(Pm[: N // 2], Pm[N // 2:], rng)
            Fo, CVo = self.evaluate(Off)
            XA, FA, CVA = np.vstack([X, Off]), np.vstack([F, Fo]), np.r_[CV, CVo]
            keep = niching(FA, cdom_sort(FA, CVA), N, Z, rng)
            X, F, CV = XA[keep], FA[keep], CVA[keep]
            hist.append(int((CV <= 0).sum()))
            if progress: progress(g + 1, n_gen)
        m = CV <= 0
        idx = np.where(m)[0][pareto(F[m])] if m.any() else np.array([], int)
        front = self.eng.evaluate(self.decode(X[idx]), 1000, 100, self.seed + 9, self.crit)[0] if len(idx) else pd.DataFrame()
        if len(front):
            front = front[front["CV"] <= 0]
            if len(front):
                front = front.iloc[pareto(np.column_stack([front["GWP"], front["RD_q90"], -front["E21_q10"]]))].reset_index(drop=True)
                front["TOPSIS"] = topsis(np.column_stack([front["GWP"], front["RD_q90"], -front["E21_q10"]]))
        return front, pd.concat(self.archive, ignore_index=True), hist


def redesign(archive, x0, sd, tau=0.10):
    """Closest evaluated design that cuts GWP by at least tau without lowering P_meet."""
    A = archive[(archive["GWP"] <= (1 - tau) * x0["GWP"]) & (archive["p_meet"] >= x0["p_meet"]) & (archive["CV"] <= 0)]
    if not len(A): return None
    cont = ["RAP (%)", "RAS (%)", "OBC (%)", "Tp (°C)"]
    dist = sum(np.abs(A[c] - x0[c]) / sd[c] for c in cont) + sum((A[c] != x0[c]).astype(float) for c in ["TRAS", "PGV", "PT"])
    return A.loc[dist.idxmin()], float(dist.min())


def hv3(F, ref):
    """Exact hypervolume of minimisation points F (n x 3) below ref, by slicing on the first objective."""
    F = F[np.all(F < ref, 1)]
    if len(F) == 0: return 0.0
    F = F[np.argsort(F[:, 0])]; hv = 0.0
    for i in range(len(F)):
        x_next = F[i + 1, 0] if i + 1 < len(F) else ref[0]
        if x_next <= F[i, 0]: continue
        P = F[: i + 1, 1:]; P = P[np.argsort(P[:, 0])]; area = 0.0; ymin = ref[2]
        for y1, y2 in P:
            if y2 < ymin: area += (ref[1] - y1) * (ymin - y2); ymin = y2
        hv += area * (x_next - F[i, 0])
    return hv
