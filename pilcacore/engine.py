"""PI-Engression (TSTR) models in portable NumPy form: covariates, predictive sampling, checks, reliability."""
import json, os
import numpy as np
import pandas as pd
from . import physics as ph

OUT = ("E", "RD", "GWP")


class Model:
    def __init__(self, path):
        z = np.load(path)
        self.mx, self.sx, self.my, self.sy = z["mx"], z["sx"], z["my"], z["sy"]
        self.L, self.dn, self.kappa = int(z["L"]), int(z["dn"]), z["kappa"]
        self.P = [(z[f"W{l}"], z[f"b{l}"]) for l in range(self.L + 1)]

    def sample(self, X, n, rng):
        Xs = np.repeat((X - self.mx) / self.sx, n, 0); z = Xs
        for l, (W, b) in enumerate(self.P):
            if l < self.L:
                z = np.maximum(np.concatenate([z, rng.standard_normal((len(z), self.dn))], 1) @ W + b, 0)
            else:
                z = z @ W + b
        return (z[:, 0] * self.sy[0] + self.my[0]).reshape(len(X), n)


class Engine:
    def __init__(self, folder):
        self.meta = json.load(open(os.path.join(folder, "meta.json"), encoding="utf-8"))
        self.models = {o: Model(os.path.join(folder, f"{o}.npz")) for o in OUT}
        self.kappa = self.models["E"].kappa
        m = self.meta; self.avts = {k: tuple(v) for k, v in m["avts"].items()}
        f = m["filter"]; self.mu, self.sd, self.Pm, self.d_max = np.array(f["mu"]), np.array(f["sd"]), np.array(f["P"]), f["d_max"]

    # ---------------------------------------------------------------- features
    def covariates(self, R):
        """R: DataFrame of records (mixture + T (°C), f (Hz), Dh (km), NHWT)."""
        m, cols = self.meta, self.meta["columns"]
        C = pd.DataFrame(index=R.index)
        for c in cols[:15]: C[c] = R[c].astype(float)
        for c, lv in m["cat_levels"].items():
            for l in lv[1:]: C[f"{c}={l}"] = (R[c] == l).astype(float)
        T, f = R["T (°C)"].values.astype(float), R["f (Hz)"].values.astype(float)
        C["T"] = T; C["log f"] = np.log10(f)
        C["log eta_T"] = [ph.log_visc_cP(self.avts, g, t) for g, t in zip(R["PGV"], T)]
        C["VFA"] = 100 * (R["VMA (%)"] - R["Va (%)"]) / R["VMA (%)"]
        C["Vbeff"] = R["VMA (%)"] - R["Va (%)"]
        recs = R.to_dict("records")
        C["logE0"] = [ph.logE0(r, self.avts, np.array([r["T (°C)"]]), np.array([r["f (Hz)"]]))[0] for r in recs]
        C["logEW50"] = [np.log10(ph.E50(r, self.avts)) for r in recs]
        C["lnRD0"] = [ph.lnRD0(r, self.avts, self.kappa, float(r["NHWT"])) for r in recs]
        return C[cols]

    def sample(self, R, out, n, seed=0):
        C = self.covariates(R); rng = np.random.default_rng(seed)
        r = self.models[out].sample(C.values.astype(float), n, rng)
        if out == "E": return 10 ** (C["logE0"].values[:, None] + r)
        if out == "RD": return np.exp(C["lnRD0"].values[:, None] + r)
        return r

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def rbr(m):
        return (5 * m["RAP (%)"] + 25 * m["RAS (%)"]) / m["OBC (%)"]

    def records(self, M, T, f, N=None, Dh=None):
        """Mixtures (DataFrame) x conditions -> records."""
        k = len(T); R = M.loc[M.index.repeat(k)].copy()
        R["T (°C)"] = np.tile(T, len(M)); R["f (Hz)"] = np.tile(f, len(M))
        if N is not None: R["NHWT"] = N
        if Dh is not None: R["Dh (km)"] = Dh
        return R.reset_index(drop=True)

    def mahal(self, M):
        Z = (M[self.meta["design_cont"]].values.astype(float) - self.mu) / self.sd
        return np.sqrt(np.einsum("ij,jk,ik->i", Z, self.Pm, Z))

    def checks(self, m):
        """Engineering checks of one mixture (dict). Returns list of (name, ok, message)."""
        me = self.meta; out = []
        S = [m[s] for s in me["sieves"]]
        out.append(("Gradation", all(a >= b for a, b in zip(S, S[1:])) and S[-1] > 0,
                    "Percent passing must not increase from coarse to fine sieves."))
        rng = me["filter"]["nmas_rng"].get(str(float(m["NMAS (mm)"])))
        ok2 = rng is not None and rng[0] <= m["P19 (%)"] <= rng[1] and rng[2] <= m["P9.5 (%)"] <= rng[3]
        out.append(("NMAS consistency", ok2, "P19 and P9.5 should match the nominal maximum aggregate size."))
        vfa = 100 * (m["VMA (%)"] - m["Va (%)"]) / m["VMA (%)"]
        ok4 = 1.8 <= m["Va (%)"] <= 6.0 and 60 <= vfa <= 88 and m["VMA (%)"] >= me["vmamin"].get(str(float(m["NMAS (mm)"])), 13) - 1.5
        out.append(("Volumetrics", m["VMA (%)"] > m["Va (%)"] and ok4, f"Va 1.8–6.0%, VFA 60–88% (now {vfa:.0f}%), VMA near the Superpave minimum."))
        out.append(("Recycled binder ratio", m["RBR (%)"] <= 70, f"RBR = {m['RBR (%)']:.0f}% (limit 70%)."))
        lo, hi = me["filter"]["tp_rng"][m["PT"]]
        out.append(("Production temperature", lo <= m["Tp (°C)"] <= hi, f"{m['PT']}: {lo:.0f}–{hi:.0f} °C in the database."))
        d = float(self.mahal(pd.DataFrame([m]))[0])
        out.append(("Applicability domain", d <= self.d_max, f"Distance to the database {d:.1f} (limit {self.d_max:.1f})."))
        return out

    # ---------------------------------------------------------------- evaluation of designs
    def evaluate(self, M, n_e=300, n_rd=40, seed=0, crit=None):
        """Objectives, reliability and constraint violation of mixtures M (DataFrame, RBR filled)."""
        c = dict(self.meta["criteria"], **(crit or {})); n = len(M)
        E21 = self.sample(self.records(M, [21.1], [10.0], N=c["N"], Dh=c["Dh"]), "E", n_e, seed)
        E4 = self.sample(self.records(M, [4.4], [10.0], N=c["N"], Dh=c["Dh"]), "E", n_e, seed + 1)
        TT, FF = np.meshgrid(self.meta["T378_T"], self.meta["T378_F"], indexing="ij")
        RD = self.sample(self.records(M, TT.ravel(), FF.ravel(), N=c["N"], Dh=c["Dh"]), "RD", n_rd, seed + 2).reshape(n, -1)
        st = np.array([ph.gwp_stages(r["OBC (%)"], r["RBR (%)"], r["RAP (%)"], r["RAS (%)"], r["Tp (°C)"], c["Dh"], self.meta["lca"])
                       for r in M.to_dict("records")])
        D = M.copy().reset_index(drop=True)
        D["GWP"] = st.sum(1); D["RD_q90"] = np.quantile(RD, 0.9, 1); D["E21_q10"] = np.quantile(E21, 0.1, 1)
        q = 1 - c["beta"]
        D["p_RD"] = (RD <= c["RD_lim"]).mean(1); D["p_E21"] = (E21 >= c["Emin"]).mean(1); D["p_E4"] = (E4 <= c["Emax"]).mean(1)
        D["p_meet"] = D["p_RD"] * D["p_E21"] * D["p_E4"]
        D["CV"] = (np.maximum(0, q - D["p_RD"]) + np.maximum(0, q - D["p_E21"]) + np.maximum(0, q - D["p_E4"])
                   + np.maximum(0, D["RBR (%)"] - 70) / 70 + np.maximum(0, self.mahal(D) - self.d_max) / self.d_max)
        return D, st
