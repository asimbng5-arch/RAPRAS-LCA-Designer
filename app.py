"""RAP–RAS Performance-Integrated LCA Designer (PI-Engression TSTR + chance-constrained NSGA-III).

Predicts the dynamic modulus |E*|, Hamburg rut depth (RD) and cradle-to-site GWP of RAP–RAS asphalt mixtures with
uncertainty, checks reliability against performance criteria, and designs low-carbon mixtures that meet them.
Run locally with:  streamlit run app.py
"""
import io
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from pilcacore import Engine
from pilcacore import design as dz
from pilcacore import physics as ph

HERE = os.path.dirname(os.path.abspath(__file__))
IN_BROWSER = sys.platform == "emscripten"
BLUE, GREEN, PURPLE, ORANGE, RED, GREY, INK = "#0072B2", "#1B9E77", "#6A3D9A", "#D55E00", "#C0392B", "#9a9a9a", "#1f1f1e"
TCOL = {4.4: "#0072B2", 21.1: "#1B9E77", 37.8: "#E69F00", 54.4: "#D55E00"}

st.set_page_config(page_title="RAP–RAS PI-LCA Designer", page_icon="🛣️", layout="wide")
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#52514e",
                     "xtick.color": "#52514e", "ytick.color": "#52514e", "legend.frameon": False})


@st.cache_resource
def load_engine():
    return Engine(os.path.join(HERE, "models"))


ENG = load_engine()
META = ENG.meta
EX = META["example"]
RNG = META["ranges"]
CRIT0 = META["criteria"]


def show(fig):
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=160, bbox_inches="tight"); plt.close(fig)
    st.image(buf.getvalue(), use_container_width=True)


# ------------------------------------------------------------------------------------------------ sidebar inputs
def num(label, key, lo, hi, val, step=0.1, fmt="%.1f", help=None):
    return st.number_input(label, min_value=float(lo), max_value=float(hi), value=float(val), step=step, format=fmt,
                           key=key, help=help)


with st.sidebar:
    st.markdown("### Mixture inputs")
    with st.expander("Gradation (% passing)", expanded=True):
        nmas = st.selectbox("NMAS (mm)", [9.5, 12.5, 19.0], index=[9.5, 12.5, 19.0].index(EX["NMAS (mm)"]))
        P19 = num("19 mm", "P19", 80, 100, EX["P19 (%)"])
        P95 = num("9.5 mm", "P95", 40, 100, EX["P9.5 (%)"])
        P475 = num("4.75 mm", "P475", 20, 100, EX["P4.75 (%)"])
        P236 = num("2.36 mm", "P236", 15, 80, EX["P2.36 (%)"])
        P0075 = num("0.075 mm", "P0075", 2, 12, EX["P0.075 (%)"])
    with st.expander("Recycled materials and binder", expanded=True):
        RAP = num("RAP (%)", "RAP", 0, 40, EX["RAP (%)"])
        RAS = num("RAS (%)", "RAS", 0, 10, EX["RAS (%)"])
        TRAS = st.selectbox("RAS type", META["cat_levels"]["TRAS"], help="PC: post-consumer (tear-off); PM: post-manufacturer")
        PGV = st.selectbox("Virgin binder grade", META["cat_levels"]["PGV"], index=META["cat_levels"]["PGV"].index(EX["PGV"]))
        OBC = num("Binder content, OBC (%)", "OBC", 3.5, 8.0, EX["OBC (%)"])
    with st.expander("Volumetrics and production", expanded=True):
        Va = num("Air voids, Va (%)", "Va", 1.0, 8.0, EX["Va (%)"])
        VMA = num("VMA (%)", "VMA", 10, 22, EX["VMA (%)"])
        PT = st.selectbox("Production type", META["cat_levels"]["PT"])
        Tp = num("Production temperature (°C)", "Tp", 100, 190, EX["Tp (°C)"] if PT == "HMA" else 140.0, step=1.0, fmt="%.0f")
        Dh = num("Haul distance to site (km)", "Dh", 0, 200, EX["Dh (km)"], step=5.0, fmt="%.0f")
    with st.expander("Performance criteria"):
        N = num("Hamburg wheel passes", "N", 5000, 40000, CRIT0["N"], step=1000.0, fmt="%.0f")
        RDlim = num("Rut depth limit (mm)", "RDlim", 4, 20, CRIT0["RD_lim"])
        Emin = num("Minimum |E*| at 21.1 °C, 10 Hz (MPa)", "Emin", 1000, 15000, CRIT0["Emin"], step=100.0, fmt="%.0f")
        Emax = num("Maximum |E*| at 4.4 °C, 10 Hz (MPa)", "Emax", 5000, 40000, CRIT0["Emax"], step=100.0, fmt="%.0f")
        rel = st.select_slider("Required reliability", [0.80, 0.85, 0.90, 0.95], value=0.90)

MIX = {"P19 (%)": P19, "P9.5 (%)": P95, "P4.75 (%)": P475, "P2.36 (%)": P236, "P0.075 (%)": P0075, "RAP (%)": RAP,
       "RAS (%)": RAS, "OBC (%)": OBC, "Va (%)": Va, "VMA (%)": VMA, "Tp (°C)": Tp, "NMAS (mm)": nmas, "NHWT": N,
       "Dh (km)": Dh, "TRAS": TRAS, "PGV": PGV, "PT": PT}
MIX["RBR (%)"] = ENG.rbr(MIX)
CRIT = {"N": N, "RD_lim": RDlim, "Emin": Emin, "Emax": Emax, "beta": round(1 - rel, 2), "Dh": Dh}

st.markdown("## RAP–RAS Performance-Integrated LCA Designer")
st.caption("Physics-informed probabilistic prediction (PI-Engression, trained on real and PI-ForestFlow synthetic data) "
           "and chance-constrained NSGA-III design of low-carbon RAP–RAS asphalt mixtures."
           + (" Runs entirely in your browser; inputs never leave your computer." if IN_BROWSER else ""))

checks = ENG.checks(MIX)
bad = [c for c in checks if not c[1]]
if bad:
    st.warning("**Check the inputs:** " + " ".join(f"{n} – {m}" for n, _, m in bad)
               + " Predictions outside the database are extrapolations.")
else:
    st.success(f"All engineering checks passed; the mixture lies inside the applicability domain of the database "
               f"(RBR = {MIX['RBR (%)']:.0f}%).")

PAGE = st.radio("Module", ["Predict", "Optimize", "Redesign", "About the model"], horizontal=True, key="page", label_visibility="collapsed")

# ------------------------------------------------------------------------------------------------ Predict
if PAGE == "Predict":
    M = pd.DataFrame([MIX])
    with st.spinner("Sampling the predictive distributions…"):
        D, stg = ENG.evaluate(M, 1000, 100, seed=1, crit=CRIT)
        TT, FF = np.meshgrid(META["T378_T"], np.logspace(-1, np.log10(25), 12), indexing="ij")
        Eg = ENG.sample(ENG.records(M, TT.ravel(), FF.ravel(), N=N, Dh=Dh), "E", 400, seed=4)
        RDs = ENG.sample(ENG.records(M, TT.ravel()[::3], FF.ravel()[::3], N=N, Dh=Dh), "RD", 100, seed=5).ravel()
    d = D.iloc[0]; q = 1 - CRIT["beta"]; ok = d["CV"] <= 1e-12 and not bad
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Mean GWP (A1–A4)", f"{d['GWP']:.1f} kg CO₂e/t")
    c2.metric("Rut depth, 90th percentile", f"{d['RD_q90']:.2f} mm", help=f"At {N:,.0f} Hamburg passes")
    c3.metric("|E*| at 21.1 °C, 10 Hz, 10th pct.", f"{d['E21_q10'] / 1000:.2f} GPa")
    c4.metric("P(meets all criteria)", f"{d['p_meet']:.2f}", "PASS" if ok else "FAIL",
              delta_color="normal" if ok else "inverse")
    st.caption(f"Each criterion must hold with probability ≥ {q:.2f}: rut depth {d['p_RD']:.2f}, |E*|₂₁ ≥ E_min {d['p_E21']:.2f}, "
               f"|E*|₄.₄ ≤ E_max {d['p_E4']:.2f}.")
    a, b, c = st.columns(3)
    with a:
        fig, ax = plt.subplots(figsize=(4, 3.2)); E = Eg.reshape(4, 12, -1)
        for i, T in enumerate(META["T378_T"]):
            md = np.median(E[i], 1) / 1000; lo, hi = np.quantile(E[i], [0.05, 0.95], 1) / 1000
            ax.fill_between(FF[i], lo, hi, color=TCOL[T], alpha=0.2, lw=0); ax.plot(FF[i], md, color=TCOL[T], lw=1.6, label=f"{T} °C")
        ub = ph.hirsch_upper(VMA, 100 * (VMA - Va) / VMA) / 1000
        ax.axhline(ub, color=GREY, lw=0.8, ls="--"); ax.text(0.12, ub * 0.8, "Hirsch limit", fontsize=7, color=GREY)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("|E*| (GPa)")
        ax.set_title("Dynamic modulus, median and 90% interval", fontsize=9, loc="left"); ax.legend(fontsize=7, ncol=2)
        show(fig)
    with b:
        fig, ax = plt.subplots(figsize=(4, 3.2))
        ax.hist(RDs, bins=40, color=GREEN, alpha=0.75)
        ax.axvline(RDlim, color=ORANGE, ls="--", lw=1); ax.axvline(d["RD_q90"], color=INK, lw=1)
        ax.text(RDlim, ax.get_ylim()[1] * 0.9, " limit", color=ORANGE, fontsize=7); ax.text(d["RD_q90"], ax.get_ylim()[1] * 0.75, " 90th pct.", fontsize=7)
        ax.set_xlabel(f"Rut depth at {N:,.0f} passes (mm)"); ax.set_ylabel("Predictive samples"); ax.set_yticks([])
        ax.set_title("Hamburg rut depth, predictive distribution", fontsize=9, loc="left"); show(fig)
    with c:
        fig, ax = plt.subplots(figsize=(4, 3.2)); s = stg[0]; bottom = 0
        for lab, v, col in zip(["A1 materials", "A2 transport to plant", "A3 production", "A4 transport to site"], s,
                               ["#0072B2", "#56B4E9", "#E69F00", "#D55E00"]):
            ax.bar([0], [v], bottom=bottom, color=col, width=0.5, label=f"{lab}: {v:.1f}"); bottom += v
        ax.set_xlim(-0.6, 1.8); ax.set_xticks([]); ax.set_ylabel("kg CO₂e/t"); ax.legend(fontsize=7, loc="center right")
        ax.set_title(f"GWP by stage (total {bottom:.1f})", fontsize=9, loc="left"); show(fig)
    out = pd.DataFrame({"Quantity": ["Mean GWP (kg CO2e/t)", "RD median (mm)", "RD 90th percentile (mm)",
                                     "|E*| 21.1 °C 10 Hz median (MPa)", "|E*| 21.1 °C 10 Hz 10th percentile (MPa)",
                                     "P(RD <= limit)", "P(|E*|21 >= Emin)", "P(|E*|4.4 <= Emax)", "P(meets all)"],
                        "Value": [d["GWP"], np.median(RDs), d["RD_q90"], np.median(ENG.sample(ENG.records(M, [21.1], [10.0], N=N, Dh=Dh), "E", 1000, seed=7)), d["E21_q10"],
                                  d["p_RD"], d["p_E21"], d["p_E4"], d["p_meet"]]})
    with st.expander("Engineering checks and results table"):
        st.dataframe(pd.DataFrame([{"Check": n, "Status": "✓" if o else "✗", "Note": m} for n, o, m in checks]),
                     hide_index=True, use_container_width=True)
        st.dataframe(out.round(3), hide_index=True, use_container_width=True)
    st.download_button("Download results (CSV)", out.to_csv(index=False).encode(), "prediction.csv", "text/csv")

# ------------------------------------------------------------------------------------------------ Optimize
SD = {c: float(ENG.sd[META["design_cont"].index(c)]) for c in ["RAP (%)", "RAS (%)", "OBC (%)", "Tp (°C)"]}


def run_opt(n_gen, p):
    bar = st.progress(0.0, text="Running NSGA-III…")
    des = dz.Designer(ENG, MIX, crit=CRIT, n_e=200, n_rd=30, seed=0)
    front, arch, hist = des.run(n_gen=n_gen, p=p, progress=lambda g, n: bar.progress(g / n, text=f"Generation {g} of {n}"))
    bar.empty()
    cur = ENG.evaluate(pd.DataFrame([MIX]), 1000, 100, seed=1, crit=CRIT)[0].iloc[0].to_dict()
    st.session_state["opt"] = dict(front=front, arch=arch, hist=hist, mix=dict(MIX), crit=dict(CRIT), cur=cur)


if PAGE == "Optimize":
    st.markdown("Keeps the entered **gradation and volumetrics** and searches RAP and RAS contents, RAS type, binder grade, "
                "binder content (within the training range of this NMAS), production type and temperature. Objectives: "
                "minimise mean GWP and 90th-percentile rut depth, maximise 10th-percentile |E*| at 21.1 °C; every criterion "
                "must hold with the required reliability.")
    a, b, _ = st.columns([1, 1, 2])
    n_gen = a.slider("Generations", 10, 150, 40, 10)
    pop = b.select_slider("Population", [28, 46, 92], value=46, help="Reference directions + 1 (p = 6, 8, 12)")
    if st.button("Run optimisation", type="primary"):
        run_opt(n_gen, {28: 6, 46: 8, 92: 12}[pop])
    R = st.session_state.get("opt")
    if R and len(R["front"]):
        Fr = R["front"].sort_values("GWP").reset_index(drop=True); rec = Fr["TOPSIS"].idxmax(); cur = R["cur"]
        st.success(f"{len(Fr)} Pareto-optimal mixtures meet all criteria. Recommended (TOPSIS): RAP {Fr.loc[rec, 'RAP (%)']:.1f}%, "
                   f"RAS {Fr.loc[rec, 'RAS (%)']:.1f}% ({Fr.loc[rec, 'TRAS']}), {Fr.loc[rec, 'PGV']}, OBC {Fr.loc[rec, 'OBC (%)']:.2f}%, "
                   f"{Fr.loc[rec, 'PT']} at {Fr.loc[rec, 'Tp (°C)']:.0f} °C → GWP {Fr.loc[rec, 'GWP']:.1f} kg CO₂e/t, "
                   f"P(meet) {Fr.loc[rec, 'p_meet']:.2f}.")
        A = R["arch"]
        figs = [("RD_q90", 1, "Rut depth, 90th pct. (mm)"), ("E21_q10", 1e-3, "|E*| 21.1 °C, 10th pct. (GPa)"), ("p_meet", 1, "P(meets all criteria)")]
        cols = st.columns(3)
        for col, (k, s, lab) in zip(cols, figs):
            with col:
                fig, ax = plt.subplots(figsize=(4, 3.2))
                ax.scatter(A["GWP"], A[k] * s, s=4, color="#dddddd", lw=0, label="Evaluated designs")
                sc = ax.scatter(Fr["GWP"], Fr[k] * s, s=26, c=Fr["p_meet"], cmap="viridis", vmin=0.7, vmax=1, edgecolors="k", linewidths=0.4, label="Pareto front")
                ax.scatter([Fr.loc[rec, "GWP"]], [Fr.loc[rec, k] * s], s=160, marker="*", color="#E9A23B", edgecolors="k", linewidths=0.6, label="Recommended")
                ax.scatter([cur["GWP"]], [cur[k] * s], s=50, marker="s", color=RED, label="Entered mixture")
                ax.set_xlabel("Mean GWP (kg CO₂e/t)"); ax.set_ylabel(lab)
                if k == "RD_q90": ax.legend(fontsize=6.5, loc="upper right")
                show(fig)
        show_cols = ["RAP (%)", "RAS (%)", "TRAS", "PGV", "OBC (%)", "PT", "Tp (°C)", "RBR (%)", "GWP", "RD_q90", "E21_q10", "p_meet", "TOPSIS"]
        st.dataframe(Fr[show_cols].round(2), hide_index=True, use_container_width=True)
        st.download_button("Download Pareto front (CSV)", Fr[show_cols].to_csv(index=False).encode(), "pareto_front.csv", "text/csv")
    elif R:
        st.error("No design met all criteria with the required reliability. Relax the criteria, lower the reliability or "
                 "increase the generations.")
    else:
        st.info("Set the inputs in the sidebar and press **Run optimisation** (about "
                + ("30–90 s in the browser)." if IN_BROWSER else "10 s)."))

# ------------------------------------------------------------------------------------------------ Redesign
if PAGE == "Redesign":
    st.markdown("Finds the **closest** design to the entered mixture (same gradation) that lowers GWP by at least τ "
                "without lowering its probability of meeting the criteria. It searches the designs evaluated by the optimiser.")
    tau = st.slider("Required GWP reduction τ (%)", 5, 30, 10, 5) / 100
    R = st.session_state.get("opt")
    if not R:
        st.info("Run the optimisation first (Optimize).")
    else:
        if R["mix"] != MIX: st.warning("The inputs changed since the last optimisation; run it again for an up-to-date redesign.")
        x0 = dict(R["mix"], GWP=R["cur"]["GWP"], p_meet=R["cur"]["p_meet"])
        r = dz.redesign(R["arch"], x0, SD, tau)
        if r is None:
            st.error("No evaluated design reaches this reduction without losing reliability. Try a smaller τ or more generations.")
        else:
            x1, dist = r
            rows = []
            for c in ["RAP (%)", "RAS (%)", "TRAS", "PGV", "OBC (%)", "PT", "Tp (°C)", "RBR (%)", "GWP", "p_meet"]:
                v0, v1 = x0[c], x1[c]
                ch = f"{v1 - v0:+.2f}" if isinstance(v0, (int, float, np.floating)) else ("changed" if v0 != v1 else "–")
                rows.append({"Variable": c.replace("GWP", "Mean GWP (kg CO2e/t)").replace("p_meet", "P(meets all)"),
                             "Current": v0 if isinstance(v0, str) else round(float(v0), 2),
                             "Redesign": v1 if isinstance(v1, str) else round(float(v1), 2), "Change": ch})
            st.success(f"GWP {x0['GWP']:.1f} → {x1['GWP']:.1f} kg CO₂e/t ({100 * (1 - x1['GWP'] / x0['GWP']):.0f}% lower); "
                       f"P(meet) {x0['p_meet']:.2f} → {x1['p_meet']:.2f}.")
            st.dataframe(pd.DataFrame(rows).astype(str), hide_index=True, use_container_width=True)

# ------------------------------------------------------------------------------------------------ About
if PAGE == "About the model":
    st.markdown(f"""
**Models.** One PI-Engression model per output (|E*|, rut depth, GWP), trained on {META['n_train_mixtures']} real RAP–RAS mixtures
plus 46 PI-ForestFlow synthetic mixtures (TSTR). Each model learns a probabilistic correction to a physical baseline:
the Witczak 1-37A model for |E*|, a rutting power law ln RD = κ₀ + κ₁ ln N − κ₂ ln |E*|₅₀ for RD, and the A1–A4 life-cycle
equation for GWP. Testing R²: 0.934 (|E*|), 0.834 (RD), 0.962 (GWP).

**Reliability.** Probabilities are estimated from the predictive samples; P(meets all) multiplies the three probabilities,
assuming independent model errors. Prediction intervals are not conformally calibrated.

**Optimisation.** Chance-constrained NSGA-III (Das–Dennis reference directions, SBX and polynomial mutation, constraint
domination), followed by TOPSIS with equal weights. The GWP shown is the life-cycle equation with mean inventory factors.

**Applicability.** Valid within the ranges of the database: RAP 5–37.5%, RAS 1.2–7.5%, binder grades PG 58-28 to PG 70-22,
NMAS 9.5–19 mm, HMA and WMA. Designs must be verified by laboratory testing before use.

**Citation.** Abbas, A., Kumar, A., Nehdi, M.L. Performance-integrated life-cycle assessment of RAP–RAS asphalt mixtures:
a physics-informed GenAI and probabilistic ML framework (under review).
""")
