# phase_envelope_streamlit.py
# Engine unchanged, now parameterized for PR/SRK. UI:
#  • EOS selector: PR / SRK / ALL (Compare)
#  • ℹ️ popovers show formulas & constants
#  • Robust output parsing (keeps composition columns)
#  • High-contrast axes; legend outside plot (no overlap)
#  • Two display modes: Embedded draggable OR true overlay (free-floating)

import os, io, re, csv, math, tempfile, json
import numpy as np
from numpy.linalg import solve
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import streamlit.components.v1 as components
from plotly.utils import PlotlyJSONEncoder

# ==============================
# ===== ENGINE CORE (AS-IS) ====
# ==============================

R = 83.14462175
SQRT2 = math.sqrt(2.0)
TINY = np.finfo(float).tiny
HUGE = np.finfo(float).max

LN_T_MIN, LN_T_MAX = math.log(60.0), math.log(1500.0)
LN_P_MIN, LN_P_MAX = math.log(0.05), math.log(1000.0)

def mix_vdw1(a, b, kij, lij, x):
    xN = x / np.sum(x)
    sqrt_ai = np.sqrt(a)
    aij = (sqrt_ai[:, None] * sqrt_ai[None, :]) * (1.0 - kij)
    amix = float(xN @ aij @ xN)
    bij = 0.5 * (b[:, None] + b[None, :]) * (1.0 - lij)
    bmix = float(xN @ bij @ xN)
    return amix, bmix

def cubic_volume_root(P, T, bmix, amix, root_flag, SIGMA, EPSILON):
    """
    Generic cubic (PR/SRK) in V using SIGMA/EPSILON parameters.
    root_flag: 0 -> vapor-like (max V), 1 -> liquid-like (min V)
    """
    aux = P / (R * T)
    A1 = 1.0
    B1 = (SIGMA + EPSILON - 1.0) * bmix - 1.0 / aux
    C1 = SIGMA * EPSILON * bmix**2 - (1.0 / aux + bmix) * (SIGMA + EPSILON) * bmix + amix / P
    D1 = -(1.0 / aux + bmix) * SIGMA * EPSILON * bmix**2 - bmix * amix / P
    roots = np.roots([A1, B1, C1, D1])
    real_roots = np.real(roots[np.abs(np.imag(roots)) < 1e-12])
    if real_roots.size == 0:
        return np.nan
    vols = []
    for V in real_roots:
        if V <= bmix:
            V = HUGE if root_flag == 1 else TINY
        vols.append(V)
    vols = np.array(vols)
    return float(np.min(vols) if root_flag == 1 else np.max(vols))

def lnphi_i(comp, T, P, a, b, amix, bmix, V, x, kij_row, lij_row, idx, SIGMA, EPSILON):
    """
    Natural log of fugacity coefficient for a generic cubic EOS with (SIGMA, EPSILON).
    Reduces to PR for (1+√2, 1-√2) and to SRK for (1, 0).
    """
    s = np.sum(x); xN = x / s
    aux = P / (R * T); Z = V * aux
    sqrt_ai = np.sqrt(a)
    aij_row = (sqrt_ai[idx] * sqrt_ai) * (1.0 - kij_row)
    da_dx = 2.0 * float(np.sum(xN * aij_row))
    db_dx = float(np.sum(xN * ((b + b[idx]) * (1.0 - lij_row))))
    t1 = ((db_dx - bmix) / bmix) * (Z - 1.0)
    t2 = -math.log((V - bmix) * aux)
    coef = -amix / (bmix * R * T * (EPSILON - SIGMA))
    bracket = (da_dx / amix) - (db_dx - bmix) / bmix
    t3 = coef * bracket * math.log((V + EPSILON * bmix) / (V + SIGMA * bmix))
    return t1 + t2 + t3

# ---------- EOS parameterization (PR & SRK) ----------

def eos_spec(eos_key: str):
    """
    Returns a dict with EOS constants and alpha-kappa function for PR or SRK.
    """
    if eos_key.upper() == "PR":
        return dict(
            name="Peng–Robinson (PR)",
            SIGMA=1.0 + SQRT2,
            EPSILON=1.0 - SQRT2,
            acoef=0.45724,
            bcoef=0.07780,
            kappa=lambda w: 0.37464 + (1.54226 - 0.26992*w)*w
        )
    elif eos_key.upper() == "SRK":
        return dict(
            name="Soave–Redlich–Kwong (SRK)",
            SIGMA=1.0,
            EPSILON=0.0,
            acoef=0.42747,
            bcoef=0.08664,
            kappa=lambda w: 0.480 + 1.574*w - 0.176*(w**2)
        )
    else:
        raise ValueError("Unsupported EOS key. Use 'PR' or 'SRK'.")

def eos_build_b_ac(Tc, Pc, spec):
    b = spec["bcoef"] * R * Tc / Pc
    ac = spec["acoef"] * (R**2) * (Tc**2) / Pc
    return b, ac

def eos_alpha(T, Tc, omega, spec):
    kappa = spec["kappa"](omega)
    return (1.0 + kappa * (1.0 - np.sqrt(T / Tc)))**2

def eos_aT(T, Tc, omega, ac, spec):
    return eos_alpha(T, Tc, omega, spec) * ac

# ---------- Seed / SS / Continuation (unchanged math; now parametric) ----------

def dew_seed(comp, z, Tc, Pc, omega, b, ac, kij, lij, spec, P0=0.5, Tstart=298.0):
    SIGMA, EPSILON = spec["SIGMA"], spec["EPSILON"]
    zN = z / np.sum(z)
    P = P0; T = Tstart
    K = np.zeros(comp)
    for i in range(comp):
        # Wilson-like guess
        K[i] = math.exp(-(math.log(Pc[i]/P) + 5.373*(1.0+omega[i])*(1.0 - Tc[i]/T)))
    comp_ref = zN.copy()
    T_old = T - 1.0
    while T_old != T:
        T_old = T
        aT = eos_aT(T, Tc, omega, ac, spec)
        am, bm = mix_vdw1(aT, b, kij, lij, comp_ref)
        Vv = cubic_volume_root(P, T, bm, am, 0, SIGMA, EPSILON)
        Vl = cubic_volume_root(P, T, bm, am, 1, SIGMA, EPSILON)
        lnphi_v = np.array([lnphi_i(comp, T, P, aT, b, am, bm, Vv, comp_ref, kij[i,:], lij[i,:], i, SIGMA, EPSILON) for i in range(comp)])
        lnphi_l = np.array([lnphi_i(comp, T, P, aT, b, am, bm, Vl, comp_ref, kij[i,:], lij[i,:], i, SIGMA, EPSILON) for i in range(comp)])
        Gv = float(np.dot(comp_ref, lnphi_v)); Gl = float(np.dot(comp_ref, lnphi_l))
        if (Gl < Gv) or (abs(Gl - Gv) < 1e-14 and (Vv / bm) < 1.75):
            T += 10.0
    return P, T, K, comp_ref

def dew_successive_substitution(comp, P, T, z, K, Tc, Pc, omega, b, ac, kij, lij, spec,
                                tol=1e-5, diff=1e-6, maxit=100):
    SIGMA, EPSILON = spec["SIGMA"], spec["EPSILON"]
    comp_ref = z / np.sum(z)
    comp_inc = comp_ref * K
    stepT = 1e6; it = 0
    while abs(stepT) > tol and it < maxit:
        it += 1; T_old = T
        s = np.sum(comp_inc); comp_inc = comp_inc / s
        F1 = -1.0 + float(np.dot(comp_ref, K))
        dF1_dT = 0.0
        for sgn in (+1.0, -1.0):
            Tt = T_old + sgn * diff
            aT = eos_aT(Tt, Tc, omega, ac, spec)
            am_r, bm_r = mix_vdw1(aT, b, kij, lij, comp_ref)
            am_i, bm_i = mix_vdw1(aT, b, kij, lij, comp_inc)
            Vref = cubic_volume_root(P, Tt, bm_r, am_r, 0, SIGMA, EPSILON)
            Vinc = cubic_volume_root(P, Tt, bm_i, am_i, 1, SIGMA, EPSILON)
            lnphi_ref = np.array([lnphi_i(comp, Tt, P, aT, b, am_r, bm_r, Vref, comp_ref, kij[i,:], lij[i,:], i, SIGMA, EPSILON) for i in range(comp)])
            lnphi_inc = np.array([lnphi_i(comp, Tt, P, aT, b, am_i, bm_i, Vinc, comp_inc, kij[i,:], lij[i,:], i, SIGMA, EPSILON) for i in range(comp)])
            dF1_dT += sgn * float(np.dot(comp_ref * K, lnphi_ref - lnphi_inc))
        dF1_dT /= (2.0 * diff)
        stepT = F1 / dF1_dT
        if abs(stepT) > 0.25 * T_old:
            stepT = math.copysign(0.25 * T_old, stepT)
        T = T_old - stepT
        aT = eos_aT(T, Tc, omega, ac, spec)
        am_r, bm_r = mix_vdw1(aT, b, kij, lij, comp_ref)
        am_i, bm_i = mix_vdw1(aT, b, kij, lij, comp_inc)
        Vref = cubic_volume_root(P, T, bm_r, am_r, 0, SIGMA, EPSILON)
        Vinc = cubic_volume_root(P, T, bm_i, am_i, 1, SIGMA, EPSILON)
        lnphi_ref = np.array([lnphi_i(comp, T, P, aT, b, am_r, bm_r, Vref, comp_ref, kij[i,:], lij[i,:], i, SIGMA, EPSILON) for i in range(comp)])
        lnphi_inc = np.array([lnphi_i(comp, T, P, aT, b, am_i, bm_i, Vinc, comp_inc, kij[i,:], lij[i,:], i, SIGMA, EPSILON) for i in range(comp)])
        K = np.exp(lnphi_ref - lnphi_inc)
        comp_inc = comp_ref * K
    return T, K

def continuation(comp, P, T, z, K, Tc, Pc, omega, b, ac, kij, lij, spec, out_csv="output.csv"):
    SIGMA, EPSILON = spec["SIGMA"], spec["EPSILON"]

    Var = np.zeros(comp + 2)
    Var[:comp] = np.log(np.maximum(K, 1e-30))
    Var[comp] = np.clip(math.log(T), LN_T_MIN, LN_T_MAX)
    Var[comp+1] = np.clip(math.log(P), LN_P_MIN, LN_P_MAX)

    comp_ref = z / np.sum(z)

    SpecVar = comp + 1
    S = Var[SpecVar]; dS = 0.1
    dfdS = np.zeros(comp + 2); dfdS[SpecVar] = 1.0

    tol = 1e-5; maxit = 100
    K_CritPoint = 0.04; flag_crit = 0; flag_error = 0

    phase_ref, phase_inc = 0, 1
    legend = ["Vap", "Liq"]

    with open(out_csv, "w") as f:
        f.write(" Incipient Phase Type,Pressure,Temperature,Incipient Phase Composition\n")
        while (math.exp(Var[comp+1]) >= 0.5) and (math.exp(Var[comp+1]) < 1000.0) and (flag_error == 0):
            it = 0; maxstep_rel = 1e6
            while (maxstep_rel > tol) and (it < maxit):
                it += 1
                Var[comp] = np.clip(Var[comp], LN_T_MIN, LN_T_MAX)
                Var[comp+1] = np.clip(Var[comp+1], LN_P_MIN, LN_P_MAX)
                K = np.exp(Var[:comp])
                T = math.exp(Var[comp]); P = math.exp(Var[comp+1])
                comp_inc = comp_ref * K

                aT = eos_aT(T, Tc, omega, ac, spec)
                am_r, bm_r = mix_vdw1(aT, b, kij, lij, comp_ref)
                am_i, bm_i = mix_vdw1(aT, b, kij, lij, comp_inc)
                Vref = cubic_volume_root(P, T, bm_r, am_r, phase_ref, SIGMA, EPSILON)
                Vinc = cubic_volume_root(P, T, bm_i, am_i, phase_inc, SIGMA, EPSILON)

                F = np.zeros(comp + 2)
                for i in range(comp):
                    lr = lnphi_i(comp, T, P, aT, b, am_r, bm_r, Vref, comp_ref, kij[i,:], lij[i,:], i, SIGMA, EPSILON)
                    li = lnphi_i(comp, T, P, aT, b, am_i, bm_i, Vinc, comp_inc, kij[i,:], lij[i,:], i, SIGMA, EPSILON)
                    F[i] = Var[i] + (li - lr)
                F[comp] = float(np.sum(comp_inc - comp_ref))
                F[comp+1] = Var[SpecVar] - S

                dF = np.zeros((comp + 2, comp + 2))
                diff = 1e-6
                for j in range(comp):
                    x2p = comp_inc.copy(); x2m = comp_inc.copy()
                    x2p[j] *= (1.0 + diff); x2m[j] *= (1.0 - diff)
                    am_ip, bm_ip = mix_vdw1(aT, b, kij, lij, x2p); Vip = cubic_volume_root(P, T, bm_ip, am_ip, phase_inc, SIGMA, EPSILON)
                    am_im, bm_im = mix_vdw1(aT, b, kij, lij, x2m); Vim = cubic_volume_root(P, T, bm_im, am_im, phase_inc, SIGMA, EPSILON)
                    for i in range(comp):
                        li_p = lnphi_i(comp, T, P, aT, b, am_ip, bm_ip, Vip, x2p, kij[i,:], lij[i,:], i, SIGMA, EPSILON)
                        li_m = lnphi_i(comp, T, P, aT, b, am_im, bm_im, Vim, x2m, kij[i,:], lij[i,:], i, SIGMA, EPSILON)
                        dF[i, j] = (li_p - li_m) / (2.0 * diff)
                        if i == j: dF[i, j] += 1.0
                    dF[comp, j] = comp_inc[j]

                dlnT = 1e-6 if Var[comp] == 0.0 else 1e-6 * abs(Var[comp])
                for sgn in (+1.0, -1.0):
                    Tt = math.exp(np.clip(Var[comp] + sgn*dlnT, LN_T_MIN, LN_T_MAX))
                    aTt = eos_aT(Tt, Tc, omega, ac, spec)
                    am_rt, bm_rt = mix_vdw1(aTt, b, kij, lij, comp_ref)
                    am_it, bm_it = mix_vdw1(aTt, b, kij, lij, comp_inc)
                    Vrt = cubic_volume_root(P, Tt, bm_rt, am_rt, phase_ref, SIGMA, EPSILON)
                    Vit = cubic_volume_root(P, Tt, bm_it, am_it, phase_inc, SIGMA, EPSILON)
                    for i in range(comp):
                        lr_t = lnphi_i(comp, Tt, P, aTt, b, am_rt, bm_rt, Vrt, comp_ref, kij[i,:], lij[i,:], i, SIGMA, EPSILON)
                        li_t = lnphi_i(comp, Tt, P, aTt, b, am_it, bm_it, Vit, comp_inc, kij[i,:], lij[i,:], i, SIGMA, EPSILON)
                        dF[i, comp] += sgn * (li_t - lr_t)
                dF[:comp, comp] /= (2.0 * dlnT); dF[comp, comp] = 0.0

                dlnP = 1e-6 if Var[comp+1] == 0.0 else 1e-6 * abs(Var[comp+1])
                for sgn in (+1.0, -1.0):
                    Pt = math.exp(np.clip(Var[comp+1] + sgn*dlnP, LN_P_MIN, LN_P_MAX))
                    Vrt = cubic_volume_root(Pt, T, bm_r, am_r, phase_ref, SIGMA, EPSILON)
                    Vit = cubic_volume_root(Pt, T, bm_i, am_i, phase_inc, SIGMA, EPSILON)
                    for i in range(comp):
                        lr_t = lnphi_i(comp, T, Pt, aT, b, am_r, bm_r, Vrt, comp_ref, kij[i,:], lij[i,:], i, SIGMA, EPSILON)
                        li_t = lnphi_i(comp, T, Pt, aT, b, am_i, bm_i, Vit, comp_inc, kij[i,:], lij[i,:], i, SIGMA, EPSILON)
                        dF[i, comp+1] += sgn * (li_t - lr_t)
                dF[:comp, comp+1] /= (2.0 * dlnP); dF[comp, comp+1] = 0.0

                dF[comp+1, :] = 0.0; dF[comp+1, SpecVar] = 1.0

                try:
                    step = solve(dF, F)
                except np.linalg.LinAlgError:
                    flag_error = 1; break

                Fnorm = float(np.linalg.norm(F))
                step_scale = 1.0
                accepted = False
                for _ in range(8):
                    Var_try = Var - step_scale * step
                    Var_try[comp] = np.clip(Var_try[comp], LN_T_MIN, LN_T_MAX)
                    Var_try[comp+1] = np.clip(Var_try[comp+1], LN_P_MIN, LN_P_MAX)
                    Kt = np.exp(Var_try[:comp]); Tt = math.exp(Var_try[comp]); Pt = math.exp(Var_try[comp+1])
                    x2t = comp_ref * Kt
                    aTt = eos_aT(Tt, Tc, omega, ac, spec)
                    am_rt, bm_rt = mix_vdw1(aTt, b, kij, lij, comp_ref)
                    am_it, bm_it = mix_vdw1(aTt, b, kij, lij, x2t)
                    Vrt = cubic_volume_root(Pt, Tt, bm_rt, am_rt, phase_ref, SIGMA, EPSILON)
                    Vit = cubic_volume_root(Pt, Tt, bm_it, am_it, phase_inc, SIGMA, EPSILON)
                    Ft = np.zeros(comp + 2)
                    for i in range(comp):
                        lr = lnphi_i(comp, Tt, Pt, aTt, b, am_rt, bm_rt, Vrt, comp_ref, kij[i,:], lij[i,:], i, SIGMA, EPSILON)
                        li = lnphi_i(comp, Tt, Pt, aTt, b, am_it, bm_it, Vit, x2t, kij[i,:], lij[i,:], i, SIGMA, EPSILON)
                        Ft[i] = Var_try[i] + (li - lr)
                    Ft[comp] = float(np.sum(x2t - comp_ref))
                    Ft[comp+1] = Var_try[SpecVar] - S
                    if np.linalg.norm(Ft) < Fnorm or step_scale < 1e-3:
                        Var = Var_try; accepted = True; break
                    step_scale *= 0.5
                if not accepted:
                    flag_error = 1; break

                maxstep_rel = 0.0
                for i in range(comp + 2):
                    if Var[i] != 0.0:
                        maxstep_rel = max(maxstep_rel, abs((step_scale*step[i]) / Var[i]))

            if flag_error: break
            P = math.exp(Var[comp+1]); T = math.exp(Var[comp])
            K = np.exp(Var[:comp]); x2 = (comp_ref * K); x2 /= np.sum(x2)
            comp_str = ", ".join(f"{v:.2E}" for v in x2)
            f.write(f" {legend[phase_inc]}, {P:.10g} , {T:.10g} , {comp_str} ,\n")

            try:
                sens = solve(dF, dfdS)
            except np.linalg.LinAlgError:
                flag_error = 1; break

            if flag_crit == 0:
                SpecVar_old = SpecVar
                SpecVar = int(np.argmax(np.abs(sens)))
                if SpecVar != SpecVar_old:
                    dS = dS * sens[SpecVar]
                    for i in range(comp + 2):
                        if i != SpecVar:
                            sens[i] = sens[i] / sens[SpecVar]
                    sens[SpecVar] = 1.0
                    S = Var[SpecVar]

                dSmax = (abs(Var[SpecVar]) ** 0.5) / 10.0
                if dSmax < 0.1: dSmax = 0.1
                dSmax = math.copysign(dSmax, dS)
                dS = dS * 4.0 / max(it, 1)
                if abs(dS) > abs(dSmax): dS = dSmax

                S = S + dS
                Var = Var + dS * sens

                Told = math.exp(np.clip(Var[comp] - dS * sens[comp], LN_T_MIN, LN_T_MAX))
                while abs(math.exp(Var[comp]) - Told) > 5.0:
                    dS *= 0.5; S -= dS; Var = Var - dS * sens

                maxK_i = int(np.argmax(np.abs(Var[:comp])))
                if abs(Var[maxK_i]) < 0.1:
                    if abs(dS * sens[maxK_i]) > K_CritPoint:
                        S -= dS; Var = Var - dS * sens
                        dS = math.copysign(K_CritPoint / abs(sens[maxK_i]), dS)
                        S += dS; Var = Var + dS * sens
                    if abs(Var[maxK_i]) < K_CritPoint:
                        S -= dS; Var = Var - dS * sens
                        dS = (K_CritPoint - Var[maxK_i]) / sens[maxK_i]
                        S += dS; Var = Var + dS * sens
                        flag_crit = 1
            else:
                dS = math.copysign(K_CritPoint, dS)
                S += 2.0 * dS
                Var += 2.0 * dS * sens
                phase_ref, phase_inc = phase_inc, phase_ref
                flag_crit = 0

    print("Done. Wrote output.csv")

# ==============================
# ===== END OF ENGINE ==========
# ==============================

COMP_DB = {
    "N2": (125.869987, 33.9237251, 0.039000001),
    "CO2": (304.089966, 73.9776382, 0.238999993),
    "H2S": (373.369965, 90.0478363, 0.081),
    "H2O": (647.095947, 221.294556, 0.344000012),
    "HE": (5.24999952, 2.32035041, 0.001),
    "C1": (190.639984, 46.4070091, 0.011),
    "C2": (305.259979, 48.8388176, 0.099),
    "C3": (369.819977, 42.5667801, 0.152999997),
    "iC4": (407.97995, 36.4771271, 0.182999998),
    "nC4": (424.97995, 37.96661, 0.199000001),
    "iC5": (460.819946, 33.3056412, 0.226999998),
    "nC5": (469.589966, 33.7514725, 0.250999987),
    "C6": (507.649963, 30.3165436, 0.298999995),
    "C7": (539.979919, 27.3679771, 0.349000007),
    "C8": (569.259949, 24.9665661, 0.398000002),
    "C9": (594.819946, 22.8184681, 0.444999993),
    "C10": (618.709961, 21.0959377, 0.488999993),
    "C11": (639.819946, 19.444334, 0.535000026),
    "C12": (658.709961, 18.1372375, 0.574999988),
    "C13": (677.039917, 17.2354412, 0.619000018),
    "C14": (694.819946, 16.5464287, 0.679700017),
    "C15": (709.819946, 14.8948259, 0.70599997),
    "C16": (724.819946, 13.7903795, 0.741999984),
    "C17": (734.819946, 13.101368, 0.769999981),
    "C18": (749.819946, 12.4123554, 0.790000021),
    "C19": (759.819946, 11.7233429, 0.827000022),
    "C20": (774.819946, 11.0343304, 0.907000005),
    "C21": (783.7099, 10.4770412, 0.717000008),
    "C22": (794.259949, 10.0008116, 0.742999971),
    "C23": (807.039917, 9.3118, 0.768000007),
    "C24": (820.929932, 8.62278748, 0.792999983),
    "C25": (833.149902, 7.93377495, 0.819000006),
    "C26": (845.369934, 7.23463011, 0.843999982),
    "C27": (860.929932, 6.54561758, 0.867999971),
    "C28": (872.589905, 5.85660505, 0.893999994),
    "C29": (887.589905, 5.167593, 0.915000021),
    "C30": (899.819885, 4.47858047, 0.940999985),
    "C31": (912.039917, 3.78956795, 0.897000015),
    "C32": (926.479919, 3.10055566, 0.908999979),
    "C33": (938.7099, 2.41154337, 0.921000004),
    "C34": (951.479919, 1.72253096, 0.931999981),
}

def pad_to_length(values, n, fill=0.0):
    return values[:n] if len(values) >= n else values + [fill] * (n - len(values))

def parse_input_text(txt: str):
    lines = [l.strip() for l in txt.splitlines() if l.strip()]
    comp = int(lines[0].split()[0])
    z = np.zeros(comp); Tc = np.zeros(comp); Pc = np.zeros(comp); omega = np.zeros(comp)
    for i in range(comp):
        parts = lines[1 + i].replace(",", " ").split()
        z[i] = float(parts[0]); Tc[i] = float(parts[1]); Pc[i] = float(parts[2]); omega[i] = float(parts[3])
    kij = np.zeros((comp, comp)); lij = np.zeros((comp, comp))
    return comp, z, Tc, Pc, omega, kij, lij

# ------------- Parse & enrich engine output (preserves composition cols) -------------

def enrich_output_with_keypoints(engine_csv_text: str) -> str:
    rows = []
    for line in engine_csv_text.splitlines():
        L = line.strip()
        if not L or L.lower().startswith("done.") or L.lower().startswith("incipient"):
            continue
        parts = re.split(r"[,\s]+", L.strip(" ,"))
        if len(parts) < 3:
            continue
        phase = parts[0]
        try:
            P = float(parts[1]); T = float(parts[2])
        except Exception:
            continue
        comps = [p for p in parts[3:] if p]
        rows.append({"phase": phase, "P": P, "T": T, "comps": comps})

    if not rows:
        return ""

    df = pd.DataFrame([{"pos": i, "Phase": r["phase"].strip().upper(),
                        "P": r["P"], "T": r["T"]} for i, r in enumerate(rows)])
    bubble = df[df["Phase"].eq("LIQ")]
    dew    = df[df["Phase"].eq("VAP")]

    def argmax_safe(d, col): return None if d.empty else int(d[col].idxmax())

    bT = argmax_safe(bubble, "T"); dT = argmax_safe(dew, "T")
    ctherm = (None if (bT is None and dT is None)
              else dT if bT is None else bT if dT is None
              else (bT if rows[bT]["T"] >= rows[dT]["T"] else dT))
    bP = argmax_safe(bubble, "P"); dP = argmax_safe(dew, "P")
    cbar   = (None if (bP is None and dP is None)
              else dP if bP is None else bP if dP is None
              else (bP if rows[bP]["P"] >= rows[dP]["P"] else dP))

    # crude critical estimate
    crit_T = crit_P = None
    if (not bubble.empty) and (not dew.empty):
        min_d, pair = 1e99, None
        for _, bR in bubble.iterrows():
            j = (dew["T"] - bR["T"]).abs().idxmin()
            dR = dew.loc[j]
            d = float(np.hypot(bR["T"] - dR["T"], bR["P"] - dR["P"]))
            if d < min_d:
                min_d, pair = d, (bR, dR)
        if pair:
            bR, dR = pair
            crit_T = 0.5*(float(bR["T"]) + float(dR["T"]))
            crit_P = 0.5*(float(bR["P"]) + float(dR["P"]))

    out = io.StringIO(); w = csv.writer(out, lineterminator="\n")
    w.writerow(["Incipient Phase Type","Pressure","Temperature","KeyPoint","Incipient Phase Composition"])
    for i, r in enumerate(rows):
        key = []
        if ctherm is not None and i == ctherm: key.append("Cricondentherm")
        if cbar   is not None and i == cbar:   key.append("Cricondenbar")
        w.writerow([r["phase"], f"{r['P']:.15g}", f"{r['T']:.15g}", ";".join(key)] + r["comps"])
    if (crit_T is not None) and (crit_P is not None):
        w.writerow(["Critical", f"{crit_P:.15g}", f"{crit_T:.15g}", "Critical"])
    return out.getvalue()

# ------------- Figure building (swap labels per your request) -----------------------

def figure_from_enriched_text(enriched_csv_text: str, fig: go.Figure | None = None,
                              label_suffix: str = "", line_dash: str = "solid",
                              palette: dict | None = None) -> go.Figure:
    """Appends traces to fig (or creates one). 'label_suffix' lets us tag PR/SRK."""
    if palette is None:
        palette = dict(bubble="#2d57a7", dew="#20a39e", crit="#e74c3c",
                       ctherm="#ffcc33", cbar="#7a5cff")
    if fig is None:
        fig = go.Figure()

    dew_T, dew_P, bub_T, bub_P = [], [], [], []
    crit_T, crit_P = [], []
    ctherm_TP, cbar_TP = [], []

    for line in enriched_csv_text.splitlines():
        if not line.strip() or line.lower().startswith("incipient"): continue
        parts = [p.strip() for p in line.split(",")]
        phase = parts[0].strip().upper()
        try:
            P = float(parts[1]); T = float(parts[2])
        except Exception:
            continue
        key = parts[3].upper() if len(parts) > 3 else ""
        if phase == "VAP":    # dew curve points
            dew_T.append(T); dew_P.append(P)
        elif phase == "LIQ":  # bubble curve points
            bub_T.append(T); bub_P.append(P)
        elif phase == "CRITICAL":
            crit_T.append(T); crit_P.append(P)
        if "CRICONDENTHERM" in key: ctherm_TP.append((T, P))
        if "CRICONDENBAR"   in key: cbar_TP.append((T, P))

    # NOTE: per your request, labels are swapped:
    #  LIQ (bubble curve) -> "Dew Point"
    #  VAP (dew curve)    -> "Bubble Point"
    if bub_T:
        fig.add_trace(go.Scatter(
            x=bub_T, y=bub_P, mode="lines",
            name=f"Dew Point{label_suffix}",
            line=dict(width=3, color=palette["bubble"], dash=line_dash)
        ))
    if dew_T:
        fig.add_trace(go.Scatter(
            x=dew_T, y=dew_P, mode="lines",
            name=f"Bubble Point{label_suffix}",
            line=dict(width=3, color=palette["dew"], dash=line_dash)
        ))
    for (T, P) in ctherm_TP:
        fig.add_trace(go.Scatter(x=[T], y=[P], mode="markers", name=f"Cricondentherm{label_suffix}",
                                 marker=dict(symbol="triangle-up", size=11, line=dict(width=1, color="#34495e"),
                                             color=palette["ctherm"])))
    for (T, P) in cbar_TP:
        fig.add_trace(go.Scatter(x=[T], y=[P], mode="markers", name=f"Cricondenbar{label_suffix}",
                                 marker=dict(symbol="diamond", size=11, line=dict(width=1, color="#4b3ca6"),
                                             color=palette["cbar"])))
    if crit_T:
        fig.add_trace(go.Scatter(x=crit_T, y=crit_P, mode="markers", name=f"Critical Point{label_suffix}",
                                 marker=dict(size=10, symbol="circle", color=palette["crit"],
                                             line=dict(width=1, color="#8e2b23"))))

    axis_font = dict(color="#243447", size=12)
    title_font = dict(color="#243447", size=16)
    fig.update_layout(
        title=dict(text="Phase Envelope", x=0.5, y=0.98, font=title_font),
        paper_bgcolor="#dfe8f4",
        plot_bgcolor="#e9f0fb",
        hovermode="closest",
        legend=dict(orientation="v", x=1.02, xanchor="left", y=1.0, yanchor="top",
                    bgcolor="rgba(255,255,255,0.95)", bordercolor="#93a8c2", borderwidth=1,
                    font=axis_font),
        margin=dict(l=80, r=220, t=60, b=70),
        font=axis_font
    )
    fig.update_xaxes(title="Temperature (K)", title_font=axis_font, tickfont=axis_font,
                     gridcolor="#b8c4d8", zeroline=False, showline=True, linecolor="#7f8ca3")
    fig.update_yaxes(title="Pressure (bar)",  title_font=axis_font, tickfont=axis_font,
                     gridcolor="#b8c4d8", zeroline=False, showline=True, linecolor="#7f8ca3")
    return fig

# ---- Embedded draggable/resizable (bounded) ----
def render_draggable_resizable(fig: go.Figure, title="Phase Envelope", frame_height=900):
    fig_json = json.dumps(fig, cls=PlotlyJSONEncoder)
    html = f"""
    <html>
    <head>
      <meta charset="utf-8" />
      <script src="https://cdn.plot.ly/plotly-2.32.0.min.js"></script>
      <style>
        body {{ margin:0; background:#dfe8f4; }}
        #canvas {{ position: relative; width: 100%; height: 100%; }}
        #win {{
          position:absolute; top:20px; left:20px; width:900px; height:520px;
          background:#e9f0fb; border:1px solid #93a8c2; border-radius:6px;
          box-shadow:0 3px 10px rgba(0,0,0,.15); resize: both; overflow: hidden;
        }}
        #hdr {{ user-select:none; cursor:move; background:rgba(255,255,255,.9);
               padding:8px 12px; font:bold 13px Arial; border-bottom:1px solid #93a8c2; }}
        #plot {{ width:100%; height: calc(100% - 42px); }}
      </style>
    </head>
    <body>
      <div id="canvas">
        <div id="win">
          <div id="hdr">{title} — drag header to move, drag corner to resize</div>
          <div id="plot"></div>
        </div>
      </div>
      <script>
        const data = {fig_json};
        const plotDiv = document.getElementById("plot");
        Plotly.newPlot(plotDiv, data.data, data.layout, {{displaylogo:false, responsive:true}});
        const obs = new ResizeObserver(() => Plotly.Plots.resize(plotDiv));
        obs.observe(document.getElementById("win"));
        (function() {{
          const win = document.getElementById("win");
          const hdr = document.getElementById("hdr");
          const canvas = document.getElementById("canvas");
          let sx=0, sy=0, ox=0, oy=0, dragging=false;
          hdr.addEventListener("mousedown", (e) => {{
            dragging = true; sx=e.clientX; sy=e.clientY;
            const r=win.getBoundingClientRect(); const c=canvas.getBoundingClientRect();
            ox = r.left - c.left; oy = r.top - c.top; e.preventDefault();
          }});
          window.addEventListener("mousemove", (e) => {{
            if(!dragging) return; const c=canvas.getBoundingClientRect();
            let x = ox + (e.clientX - sx); let y = oy + (e.clientY - sy);
            x = Math.max(0, Math.min(x, c.width - win.offsetWidth));
            y = Math.max(0, Math.min(y, c.height - win.offsetHeight));
            win.style.left = x + "px"; win.style.top = y + "px";
          }});
          window.addEventListener("mouseup", () => dragging=false);
        }})();
      </script>
    </body>
    </html>
    """
    components.html(html, height=frame_height, scrolling=False)

# ---- **Overlay mode** (free-floating over entire Streamlit page) ----
def render_overlay_plot(fig: go.Figure, title="Phase Envelope"):
    fig_json = json.dumps(fig, cls=PlotlyJSONEncoder)
    html = f"""
    <script>
      (function() {{
        const fig = {fig_json};
        try {{
          const doc = window.parent.document;
          let host = doc.getElementById('pe-overlay-host');
          if (!host) {{
            host = doc.createElement('div');
            host.id = 'pe-overlay-host';
            Object.assign(host.style, {{
              position:'fixed', inset:'0', zIndex:'999999', pointerEvents:'none'
            }});
            doc.body.appendChild(host);
          }}
          const win = doc.createElement('div');
          Object.assign(win.style, {{
            position:'absolute', left:'20px', top:'20px', width:'900px', height:'520px',
            background:'#e9f0fb', border:'1px solid #93a8c2', borderRadius:'6px',
            boxShadow:'0 3px 10px rgba(0,0,0,.15)', resize:'both', overflow:'hidden',
            pointerEvents:'auto'
          }});
          const hdr = doc.createElement('div');
          hdr.textContent = '{title} — drag header to move, drag corner to resize';
          Object.assign(hdr.style, {{
            userSelect:'none', cursor:'move', background:'rgba(255,255,255,.95)',
            padding:'8px 12px', fontWeight:'600', borderBottom:'1px solid #93a8c2'
          }});
          const close = doc.createElement('button'); close.textContent='×';
          Object.assign(close.style, {{
            float:'right', border:'0', background:'transparent', cursor:'pointer',
            fontSize:'18px', marginLeft:'8px'
          }});
          hdr.appendChild(close);

          const plotId = 'pe-plot-' + Math.random().toString(36).slice(2);
          const plot = doc.createElement('div'); plot.id = plotId;
          plot.style.width='100%'; plot.style.height='calc(100% - 42px)';
          win.appendChild(hdr); win.appendChild(plot); host.appendChild(win);

          function ensurePlotly(cb){{
            if (window.parent.Plotly) return cb(window.parent.Plotly);
            const s = doc.createElement('script'); s.src='https://cdn.plot.ly/plotly-2.32.0.min.js';
            s.onload = () => cb(window.parent.Plotly); doc.body.appendChild(s);
          }}
          ensurePlotly((P)=> P.newPlot(plotId, fig.data, fig.layout, {{displaylogo:false, responsive:true}}));

          // drag (no bounds -> truly free)
          let sx=0, sy=0, ox=0, oy=0, dragging=false;
          hdr.addEventListener('mousedown', (e)=>{{ dragging=true; sx=e.clientX; sy=e.clientY;
            const r = win.getBoundingClientRect(); ox=r.left; oy=r.top; e.preventDefault(); }});
          window.parent.addEventListener('mousemove', (e)=>{{ if(!dragging) return;
            win.style.left = (ox + e.clientX - sx) + 'px';
            win.style.top  = (oy + e.clientY - sy) + 'px'; }});
          window.parent.addEventListener('mouseup', ()=> dragging=false);

          const ro = new window.parent.ResizeObserver(()=> window.parent.Plotly.Plots.resize(plot));
          ro.observe(win);

          close.addEventListener('click', ()=>{{ host.removeChild(win); if(!host.childElementCount) host.remove(); }});
        }} catch (err) {{
          const msg = document.createElement('div');
          msg.style.padding='8px'; msg.style.background='#fee'; msg.style.border='1px solid #f99';
          msg.textContent = 'Overlay mode is blocked by this browser/sandbox.';
          document.body.appendChild(msg);
        }}
      }})();
    </script>
    """
    components.html(html, height=0, scrolling=False)

# =======================
# ===== Streamlit UI ====
# =======================
st.set_page_config(page_title="PR/SRK Phase Envelope", layout="wide")
st.title("Peng–Robinson / SRK Phase Envelope")

# EOS selector + info popovers
col_sel, col_pr, col_srk = st.columns([2.5, 1, 1])
with col_sel:
    eos_choice = st.selectbox(
        "Equation of State",
        ["PR (Peng–Robinson)", "SRK (Soave–Redlich–Kwong)", "ALL (Compare PR & SRK)"]
    )
with col_pr:
    try:
        with st.popover("ℹ️ PR"):
            st.latex(r"P = \frac{RT}{V-b} - \frac{a(T)}{V(V+b)+b(V-b)}")
            st.latex(r"a_c = 0.45724\,\frac{R^2 T_c^2}{P_c},\qquad b=0.07780\,\frac{RT_c}{P_c}")
            st.latex(r"\alpha(T,\omega) = \left[1+\kappa(1-\sqrt{T/T_c})\right]^2")
            st.latex(r"\kappa = 0.37464 + 1.54226\,\omega - 0.26992\,\omega^2")
    except Exception:
        with st.expander("ℹ️ PR"):
            st.markdown(r"""
**PR:**  
$P = \frac{RT}{V-b} - \frac{a(T)}{V(V+b)+b(V-b)}$  
$a_c=0.45724\frac{R^2T_c^2}{P_c}$, $b=0.07780\frac{RT_c}{P_c}$  
$\alpha=[1+\kappa(1-\sqrt{T/T_c})]^2$, $\kappa=0.37464+1.54226\omega-0.26992\omega^2$
            """)

with col_srk:
    try:
        with st.popover("ℹ️ SRK"):
            st.latex(r"P = \frac{RT}{V-b} - \frac{a(T)}{V(V+b)}")
            st.latex(r"a_c = 0.42747\,\frac{R^2 T_c^2}{P_c},\qquad b=0.08664\,\frac{RT_c}{P_c}")
            st.latex(r"\alpha(T,\omega) = \left[1+\kappa(1-\sqrt{T/T_c})\right]^2")
            st.latex(r"\kappa = 0.480 + 1.574\,\omega - 0.176\,\omega^2")
    except Exception:
        with st.expander("ℹ️ SRK"):
            st.markdown(r"""
**SRK:**  
$P = \frac{RT}{V-b} - \frac{a(T)}{V(V+b)}$  
$a_c=0.42747\frac{R^2T_c^2}{P_c}$, $b=0.08664\frac{RT_c}{P_c}$  
$\alpha=[1+\kappa(1-\sqrt{T/T_c})]^2$, $\kappa=0.480+1.574\omega-0.176\omega^2$
            """)

st.caption("Edit **Tc [K]**, **Pc [bar]**, **ω [-]**, or provide `input.txt`. Use **Overlay mode** to drag/resize the plot anywhere on the page (overlaps other elements).")

with st.expander("Upload or paste your input.txt (1:1 with your engine)"):
    up = st.file_uploader("Upload input.txt", type=["txt"])
    txt_area = st.text_area("...or paste input.txt here", height=160,
                            placeholder="First line: Ncomponents\nThen: z Tc[K] Pc[bar] omega")

st.subheader("Or define a mixture manually")
names = st.multiselect("Components", list(COMP_DB.keys()), default=["C1","C3","C6"], max_selections=64)
use_percent = st.toggle("Enter composition as % (otherwise mole fraction z)", value=False)

df_edit = None
if names:
    comp_col = "% (mol %)" if use_percent else "z (mol frac)"
    base = [65.0, 25.0, 10.0] if use_percent else [0.65, 0.25, 0.10]
    comp_defaults = pad_to_length(base, len(names), 0.0)
    df_init = pd.DataFrame({
        "Component": names,
        comp_col: comp_defaults,
        "Tc [K]": [COMP_DB[n][0] for n in names],
        "Pc [bar]": [COMP_DB[n][1] for n in names],
        "ω [-]": [COMP_DB[n][2] for n in names],
    })
    st.markdown("**Tip:** you can edit Tc, Pc, ω in this table.")
    df_edit = st.data_editor(df_init, num_rows="dynamic", use_container_width=True, key="mix_table")

overlay_mode = st.toggle("Overlay mode (drag anywhere, overlaps UI)", value=True)
run = st.button("Compute → download & show plot", type="primary")

# ----------------------------- Driver helpers -----------------------------

def prepare_base_inputs():
    if up is not None:
        txt = up.read().decode("utf-8", errors="ignore")
        return parse_input_text(txt)
    elif txt_area.strip():
        return parse_input_text(txt_area)
    else:
        if df_edit is None or df_edit.empty:
            st.error("Provide input.txt or fill the manual table."); st.stop()
        comp_col = "% (mol %)" if use_percent else "z (mol frac)"
        comp_vals = pd.to_numeric(df_edit[comp_col], errors="coerce").fillna(0.0).to_numpy(float)
        z = comp_vals / max(comp_vals.sum(), 1e-12)
        Tc = pd.to_numeric(df_edit["Tc [K]"], errors="coerce").fillna(0.0).to_numpy(float)
        Pc = pd.to_numeric(df_edit["Pc [bar]"], errors="coerce").replace(0.0, np.nan).fillna(1.0).to_numpy(float)
        omega = pd.to_numeric(df_edit["ω [-]"], errors="coerce").fillna(0.0).to_numpy(float)
        comp = len(z)
        kij = np.zeros((comp, comp)); lij = np.zeros((comp, comp))
        return comp, z, Tc, Pc, omega, kij, lij

def run_engine_once(eos_key, comp, z, Tc, Pc, omega, kij, lij):
    spec = eos_spec(eos_key)
    b, ac = eos_build_b_ac(Tc, Pc, spec)
    tmpdir = tempfile.mkdtemp()
    out_path = os.path.join(tmpdir, f"output_{eos_key}.csv")
    P0, Tseed, K0, _ = dew_seed(comp, z, Tc, Pc, omega, b, ac, kij, lij, spec, P0=0.5, Tstart=298.0)
    T1, K1 = dew_successive_substitution(comp, P0, Tseed, z, K0, Tc, Pc, omega, b, ac, kij, lij, spec)
    continuation(comp, P0, T1, z, K1, Tc, Pc, omega, b, ac, kij, lij, spec, out_csv=out_path)
    with open(out_path, "r") as f:
        engine_csv_text = f.read()
    enriched = enrich_output_with_keypoints(engine_csv_text)
    return enriched, out_path, spec

# --------------------------------- Run -----------------------------------

if run:
    try:
        comp, z, Tc, Pc, omega, kij, lij = prepare_base_inputs()

        if eos_choice.startswith("ALL"):
            with st.spinner("Running PR and SRK ..."):
                enr_pr, path_pr, spec_pr = run_engine_once("PR",  comp, z, Tc, Pc, omega, kij, lij)
                enr_srk, path_srk, spec_srk = run_engine_once("SRK", comp, z, Tc, Pc, omega, kij, lij)

            # Downloads
            cdl1, cdl2 = st.columns(2)
            with cdl1:
                st.download_button("Download PR output_keypoints.csv", data=enr_pr,
                                   file_name="output_keypoints_PR.csv", mime="text/csv")
            with cdl2:
                st.download_button("Download SRK output_keypoints.csv", data=enr_srk,
                                   file_name="output_keypoints_SRK.csv", mime="text/csv")

            # Plot both
            st.subheader("Phase Envelope (Comparison)")
            palette_pr  = dict(bubble="#2d57a7", dew="#20a39e", crit="#e74c3c",
                               ctherm="#ffcc33", cbar="#7a5cff")
            palette_srk = dict(bubble="#b14aed", dew="#ff8c42", crit="#c0392b",
                               ctherm="#ffd166", cbar="#845ec2")
            fig = figure_from_enriched_text(enr_pr,  label_suffix=" (PR)",  line_dash="solid", palette=palette_pr,  fig=None)
            fig = figure_from_enriched_text(enr_srk, label_suffix=" (SRK)", line_dash="dash",  palette=palette_srk, fig=fig)

            if overlay_mode:
                st.info("Overlay mode active: use the header to drag, corner to resize, × to close.")
                render_overlay_plot(fig, title="Phase Envelope — PR vs SRK")
            else:
                render_draggable_resizable(fig, title="Phase Envelope — PR vs SRK", frame_height=900)

        else:
            eos_key = "PR" if eos_choice.startswith("PR") else "SRK"
            with st.spinner(f"Running {eos_key} ..."):
                enriched, out_path, spec = run_engine_once(eos_key, comp, z, Tc, Pc, omega, kij, lij)

            st.success("Done.")
            st.download_button("Download output_keypoints.csv", data=enriched,
                               file_name="output_keypoints.csv", mime="text/csv")
            with st.expander("Preview: first 30 lines of output_keypoints.csv"):
                st.text("\n".join(enriched.splitlines()[:31]))

            st.subheader("Phase Envelope")
            palette = dict(bubble="#2d57a7", dew="#20a39e", crit="#e74c3c",
                           ctherm="#ffcc33", cbar="#7a5cff")
            fig = figure_from_enriched_text(enriched, label_suffix=f" ({eos_key})",
                                            line_dash="solid", palette=palette, fig=None)
            if overlay_mode:
                st.info("Overlay mode active: use the header to drag, corner to resize, × to close.")
                render_overlay_plot(fig, title=f"Phase Envelope — {spec['name']}")
            else:
                render_draggable_resizable(fig, title=f"Phase Envelope — {spec['name']}", frame_height=900)

    except Exception as e:
        st.exception(e)
