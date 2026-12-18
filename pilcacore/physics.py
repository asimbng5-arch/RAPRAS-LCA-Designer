"""Physical baselines: binder viscosity (MEPDG A-VTS), Witczak 1-37A |E*|, rutting power law, A1-A4 GWP, Hirsch limit."""
import numpy as np


def log_visc_cP(avts, grade, T_C):
    A, V = avts[grade]
    TR = np.asarray(T_C, float) * 1.8 + 32 + 459.67
    return np.minimum(10 ** (A + V * np.log10(TR)), np.log10(2.7e12))


def witczak137(P0075, P475, P95, P19, Va, Vbeff, f, logeta_cP):
    """Witczak 1-37A; log10 |E*| in MPa."""
    r200, r4, r38, r34 = P0075, 100 - P475, 100 - P95, 100 - P19
    le = logeta_cP - 8.0
    logE = (-1.249937 + 0.02923 * r200 - 0.001767 * r200 ** 2 - 0.002841 * r4 - 0.058097 * Va
            - 0.802208 * Vbeff / (Vbeff + Va)
            + (3.871977 - 0.0021 * r4 + 0.003958 * r38 - 0.000017 * r38 ** 2 + 0.00547 * r34)
            / (1 + np.exp(-0.603313 - 0.313351 * np.log10(f) - 0.393532 * le)))
    return logE + 5 + np.log10(0.00689476)


def logE0(m, avts, T, f):
    return witczak137(m["P0.075 (%)"], m["P4.75 (%)"], m["P9.5 (%)"], m["P19 (%)"], m["Va (%)"],
                      m["VMA (%)"] - m["Va (%)"], np.asarray(f, float), log_visc_cP(avts, m["PGV"], T))


def E50(m, avts):
    return 10 ** logE0(m, avts, np.array([50.0]), np.array([1.0]))[0]


def lnRD0(m, avts, kappa, N):
    return kappa[0] + kappa[1] * np.log(N) - kappa[2] * np.log(E50(m, avts))


def gwp_stages(OBC, RBR, RAP, RAS, Tp, Dh, c):
    """Cradle-to-site GWP (kg CO2e/t) by stage A1, A2, A3, A4 (mean inventory factors)."""
    vb = OBC * (1 - RBR / 100)
    mvb, mva, mrap, mras = 10 * vb, 10 * (100 - vb - RAP - RAS), 10 * RAP, 10 * RAS
    A1 = (mvb * c["binder"] + mva * c["agg"] + mrap * c["rap"] + mras * c["ras"]) / 1000
    A2 = (mva * c["d_agg"] + mvb * c["d_bin"] + mrap * c["d_rap"] + mras * c["d_ras"]) / 1000 * c["truck"]
    cprap = (1 - c["fb_rap"]) * c["cp_agg"] + c["fb_rap"] * c["cp_b"]
    cpras = (1 - c["fb_ras"]) * c["cp_agg"] + c["fb_ras"] * c["cp_b"]
    Q = ((mva * c["cp_agg"] + mrap * cprap + mras * cpras) * (Tp - c["Tamb"])
         + (mva * c["w_agg"] + mrap * c["w_rap"] + mras * c["w_ras"]) / 100
         * (c["cw"] * (100 - c["Tamb"]) + c["hfg"] + c["cv"] * np.maximum(Tp - 100, 0))) / 1000
    A3 = Q / c["eta"] * c["ng"] + c["hotoil"] + c["equip"] + c["elec_kwh"] * c["elec"]
    A4 = Dh * c["truck"]
    return A1, A2, A3, A4


def hirsch_upper(VMA, VFA):
    """Upper limit of |E*| (MPa) from the Hirsch model with a glassy binder (|G*| = 1 GPa)."""
    g = 145038.0; x = (3 * g * VFA / VMA) ** 0.58; pc = (20 + x) / (650 + x)
    return 0.00689476 * (pc * (4.2e6 * (1 - VMA / 100) + 3 * g * VFA * VMA / 1e4)
                         + (1 - pc) / ((1 - VMA / 100) / 4.2e6 + VMA / (3 * VFA * g)))
