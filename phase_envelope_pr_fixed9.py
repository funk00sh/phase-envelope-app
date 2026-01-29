# phase_envelope_pr_fixed.py
import math
import numpy as np
from numpy.linalg import solve

R = 83.14462175  # cm^3·bar/(mol·K)
SQRT2 = math.sqrt(2.0)
SIGMA = 1.0 + SQRT2
EPSILON = 1.0 - SQRT2
TINY = np.finfo(float).tiny
HUGE = np.finfo(float).max

# Safety bounds (very conservative)
LN_T_MIN, LN_T_MAX = math.log(60.0), math.log(1500.0)
LN_P_MIN, LN_P_MAX = math.log(0.05), math.log(1000.0)

def read_input_txt(path="input.txt"):
    with open(path, "r") as f:
        lines = [l.strip() for l in f if l.strip()]
    comp = int(lines[0].split()[0])
    z = np.zeros(comp); Tc = np.zeros(comp); Pc = np.zeros(comp); omega = np.zeros(comp)
    for i in range(comp):
        parts = lines[1 + i].replace(",", " ").split()
        z[i] = float(parts[0]); Tc[i] = float(parts[1]); Pc[i] = float(parts[2]); omega[i] = float(parts[3])
    b = 0.07780 * R * Tc / Pc
    ac = 0.45724 * (R ** 2) * (Tc ** 2) / Pc
    kij = np.zeros((comp, comp)); lij = np.zeros((comp, comp))
    return comp, z, Tc, Pc, omega, b, ac, kij, lij

def pr_alpha(T, Tc, omega):
    kappa = 0.37464 + (1.54226 - 0.26992 * omega) * omega
    return (1.0 + kappa * (1.0 - np.sqrt(T / Tc))) ** 2

def EoS_param(omega, Tc, ac, T):
    return pr_alpha(T, Tc, omega) * ac

def mix_vdw1(a, b, kij, lij, x):
    xN = x / np.sum(x)
    sqrt_ai = np.sqrt(a)
    aij = (sqrt_ai[:, None] * sqrt_ai[None, :]) * (1.0 - kij)
    amix = float(xN @ aij @ xN)
    bij = 0.5 * (b[:, None] + b[None, :]) * (1.0 - lij)
    bmix = float(xN @ bij @ xN)
    return amix, bmix

def pr_volume_root(P, T, bmix, amix, root_flag):
    # root_flag: 0 -> vapor (largest root), 1 -> liquid (smallest root)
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

def lnphi_i(comp, T, P, a, b, amix, bmix, V, x, kij_row, lij_row, idx):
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

def dew_seed(comp, z, Tc, Pc, omega, b, ac, kij, lij, P0=0.5, Tstart=298.0):
    zN = z / np.sum(z)
    P = P0; T = Tstart
    K = np.zeros(comp)
    for i in range(comp):
        K[i] = math.exp(-(math.log(Pc[i]/P) + 5.373*(1.0+omega[i])*(1.0 - Tc[i]/T)))
    comp_ref = zN.copy()
    T_old = T - 1.0
    while T_old != T:
        T_old = T
        aT = EoS_param(omega, Tc, ac, T)
        am, bm = mix_vdw1(aT, b, kij, lij, comp_ref)
        Vv = pr_volume_root(P, T, bm, am, 0)
        Vl = pr_volume_root(P, T, bm, am, 1)
        lnphi_v = np.array([lnphi_i(comp, T, P, aT, b, am, bm, Vv, comp_ref, kij[i,:], lij[i,:], i) for i in range(comp)])
        lnphi_l = np.array([lnphi_i(comp, T, P, aT, b, am, bm, Vl, comp_ref, kij[i,:], lij[i,:], i) for i in range(comp)])
        Gv = float(np.dot(comp_ref, lnphi_v)); Gl = float(np.dot(comp_ref, lnphi_l))
        if (Gl < Gv) or (abs(Gl - Gv) < 1e-14 and (Vv / bm) < 1.75):
            T += 10.0
    return P, T, K, comp_ref

def dew_successive_substitution(comp, P, T, z, K, Tc, Pc, omega, b, ac, kij, lij,
                                tol=1e-5, diff=1e-6, maxit=100):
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
            aT = EoS_param(omega, Tc, ac, Tt)
            am_r, bm_r = mix_vdw1(aT, b, kij, lij, comp_ref)
            am_i, bm_i = mix_vdw1(aT, b, kij, lij, comp_inc)
            Vref = pr_volume_root(P, Tt, bm_r, am_r, 0)
            Vinc = pr_volume_root(P, Tt, bm_i, am_i, 1)
            lnphi_ref = np.array([lnphi_i(comp, Tt, P, aT, b, am_r, bm_r, Vref, comp_ref, kij[i,:], lij[i,:], i) for i in range(comp)])
            lnphi_inc = np.array([lnphi_i(comp, Tt, P, aT, b, am_i, bm_i, Vinc, comp_inc, kij[i,:], lij[i,:], i) for i in range(comp)])
            dF1_dT += sgn * float(np.dot(comp_ref * K, lnphi_ref - lnphi_inc))
        dF1_dT /= (2.0 * diff)
        stepT = F1 / dF1_dT
        if abs(stepT) > 0.25 * T_old:
            stepT = math.copysign(0.25 * T_old, stepT)
        T = T_old - stepT
        aT = EoS_param(omega, Tc, ac, T)
        am_r, bm_r = mix_vdw1(aT, b, kij, lij, comp_ref)
        am_i, bm_i = mix_vdw1(aT, b, kij, lij, comp_inc)
        Vref = pr_volume_root(P, T, bm_r, am_r, 0)
        Vinc = pr_volume_root(P, T, bm_i, am_i, 1)
        lnphi_ref = np.array([lnphi_i(comp, T, P, aT, b, am_r, bm_r, Vref, comp_ref, kij[i,:], lij[i,:], i) for i in range(comp)])
        lnphi_inc = np.array([lnphi_i(comp, T, P, aT, b, am_i, bm_i, Vinc, comp_inc, kij[i,:], lij[i,:], i) for i in range(comp)])
        K = np.exp(lnphi_ref - lnphi_inc)
        comp_inc = comp_ref * K
    return T, K

def continuation(comp, P, T, z, K, Tc, Pc, omega, b, ac, kij, lij, out_csv="output.csv"):
    Var = np.zeros(comp + 2)
    Var[:comp] = np.log(np.maximum(K, 1e-30))
    Var[comp] = np.clip(math.log(T), LN_T_MIN, LN_T_MAX)
    Var[comp+1] = np.clip(math.log(P), LN_P_MIN, LN_P_MAX)

    comp_ref = z / np.sum(z)

    SpecVar = comp + 1  # ln P (0-based)
    S = Var[SpecVar]; dS = 0.1
    dfdS = np.zeros(comp + 2); dfdS[SpecVar] = 1.0

    tol = 1e-5; maxit = 100; maxTstep = 5.0
    K_CritPoint = 0.04; flag_crit = 0; flag_error = 0

    # start on dew side: ref=vapor(0), inc=liquid(1)
    phase_ref, phase_inc = 0, 1
    legend = ["Vap", "Liq"]

    with open(out_csv, "w") as f:
        f.write(" Incipient Phase Type,Pressure,Temperature,Incipient Phase Composition\n")

        while (math.exp(Var[comp+1]) >= 0.5) and (math.exp(Var[comp+1]) < 1000.0) and (flag_error == 0):
            it = 0; maxstep_rel = 1e6

            # Newton loop
            while (maxstep_rel > tol) and (it < maxit):
                it += 1
                # naturals with clamps
                Var[comp] = np.clip(Var[comp], LN_T_MIN, LN_T_MAX)
                Var[comp+1] = np.clip(Var[comp+1], LN_P_MIN, LN_P_MAX)
                K = np.exp(Var[:comp])
                T = math.exp(Var[comp]); P = math.exp(Var[comp+1])
                comp_inc = comp_ref * K

                aT = EoS_param(omega, Tc, ac, T)
                am_r, bm_r = mix_vdw1(aT, b, kij, lij, comp_ref)
                am_i, bm_i = mix_vdw1(aT, b, kij, lij, comp_inc)
                Vref = pr_volume_root(P, T, bm_r, am_r, phase_ref)
                Vinc = pr_volume_root(P, T, bm_i, am_i, phase_inc)

                # residuals
                F = np.zeros(comp + 2)
                for i in range(comp):
                    lr = lnphi_i(comp, T, P, aT, b, am_r, bm_r, Vref, comp_ref, kij[i,:], lij[i,:], i)
                    li = lnphi_i(comp, T, P, aT, b, am_i, bm_i, Vinc, comp_inc, kij[i,:], lij[i,:], i)
                    F[i] = Var[i] + (li - lr)
                F[comp] = float(np.sum(comp_inc - comp_ref))
                F[comp+1] = Var[SpecVar] - S

                # Jacobian
                dF = np.zeros((comp + 2, comp + 2))
                diff = 1e-6
                for j in range(comp):
                    x2p = comp_inc.copy(); x2m = comp_inc.copy()
                    x2p[j] *= (1.0 + diff); x2m[j] *= (1.0 - diff)
                    am_ip, bm_ip = mix_vdw1(aT, b, kij, lij, x2p); Vip = pr_volume_root(P, T, bm_ip, am_ip, phase_inc)
                    am_im, bm_im = mix_vdw1(aT, b, kij, lij, x2m); Vim = pr_volume_root(P, T, bm_im, am_im, phase_inc)
                    for i in range(comp):
                        li_p = lnphi_i(comp, T, P, aT, b, am_ip, bm_ip, Vip, x2p, kij[i,:], lij[i,:], i)
                        li_m = lnphi_i(comp, T, P, aT, b, am_im, bm_im, Vim, x2m, kij[i,:], lij[i,:], i)
                        dF[i, j] = (li_p - li_m) / (2.0 * diff)  # d lnφ_inc / d lnK_j
                        if i == j:
                            dF[i, j] += 1.0
                    dF[comp, j] = comp_inc[j]

                # wrt ln T
                dlnT = 1e-6 if Var[comp] == 0.0 else 1e-6 * abs(Var[comp])
                for sgn in (+1.0, -1.0):
                    Tt = math.exp(np.clip(Var[comp] + sgn*dlnT, LN_T_MIN, LN_T_MAX))
                    aTt = EoS_param(omega, Tc, ac, Tt)
                    am_rt, bm_rt = mix_vdw1(aTt, b, kij, lij, comp_ref)
                    am_it, bm_it = mix_vdw1(aTt, b, kij, lij, comp_inc)
                    Vrt = pr_volume_root(P, Tt, bm_rt, am_rt, phase_ref)
                    Vit = pr_volume_root(P, Tt, bm_it, am_it, phase_inc)
                    for i in range(comp):
                        lr_t = lnphi_i(comp, Tt, P, aTt, b, am_rt, bm_rt, Vrt, comp_ref, kij[i,:], lij[i,:], i)
                        li_t = lnphi_i(comp, Tt, P, aTt, b, am_it, bm_it, Vit, comp_inc, kij[i,:], lij[i,:], i)
                        dF[i, comp] += sgn * (li_t - lr_t)
                dF[:comp, comp] /= (2.0 * dlnT); dF[comp, comp] = 0.0

                # wrt ln P
                dlnP = 1e-6 if Var[comp+1] == 0.0 else 1e-6 * abs(Var[comp+1])
                for sgn in (+1.0, -1.0):
                    Pt = math.exp(np.clip(Var[comp+1] + sgn*dlnP, LN_P_MIN, LN_P_MAX))
                    Vrt = pr_volume_root(Pt, T, bm_r, am_r, phase_ref)
                    Vit = pr_volume_root(Pt, T, bm_i, am_i, phase_inc)
                    for i in range(comp):
                        lr_t = lnphi_i(comp, T, Pt, aT, b, am_r, bm_r, Vrt, comp_ref, kij[i,:], lij[i,:], i)
                        li_t = lnphi_i(comp, T, Pt, aT, b, am_i, bm_i, Vit, comp_inc, kij[i,:], lij[i,:], i)
                        dF[i, comp+1] += sgn * (li_t - lr_t)
                dF[:comp, comp+1] /= (2.0 * dlnP); dF[comp, comp+1] = 0.0

                dF[comp+1, :] = 0.0; dF[comp+1, SpecVar] = 1.0

                # Solve with damping (backtracking if residual grows)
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
                    # quick residual check
                    Kt = np.exp(Var_try[:comp]); Tt = math.exp(Var_try[comp]); Pt = math.exp(Var_try[comp+1])
                    x2t = comp_ref * Kt
                    aTt = EoS_param(omega, Tc, ac, Tt)
                    am_rt, bm_rt = mix_vdw1(aTt, b, kij, lij, comp_ref)
                    am_it, bm_it = mix_vdw1(aTt, b, kij, lij, x2t)
                    Vrt = pr_volume_root(Pt, Tt, bm_rt, am_rt, phase_ref)
                    Vit = pr_volume_root(Pt, Tt, bm_it, am_it, phase_inc)
                    Ft = np.zeros(comp + 2)
                    for i in range(comp):
                        lr = lnphi_i(comp, Tt, Pt, aTt, b, am_rt, bm_rt, Vrt, comp_ref, kij[i,:], lij[i,:], i)
                        li = lnphi_i(comp, Tt, Pt, aTt, b, am_it, bm_it, Vit, x2t, kij[i,:], lij[i,:], i)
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

            # write point (Fortran-like: E-notation for composition)
            if flag_error: break
            P = math.exp(Var[comp+1]); T = math.exp(Var[comp])
            K = np.exp(Var[:comp]); x2 = (comp_ref * K); x2 /= np.sum(x2)
            f.write(
                f" {legend[phase_inc]}, {P:.10g} , {T:.10g} , " +
                ", ".join(f"{v:.2E}" for v in x2) + " ,\n"
            )

            # sensitivity & next SpecVar
            try:
                sens = solve(dF, dfdS)
            except np.linalg.LinAlgError:
                flag_error = 1; break

            # --------- CRITICAL HANDLING (FIXED) ----------
            if flag_crit == 0:
                # choose best SpecVar and normalize sensitivity
                SpecVar_old = SpecVar
                SpecVar = int(np.argmax(np.abs(sens)))
                if SpecVar != SpecVar_old:
                    dS = dS * sens[SpecVar]
                    for i in range(comp + 2):
                        if i != SpecVar:
                            sens[i] = sens[i] / sens[SpecVar]
                    sens[SpecVar] = 1.0
                    S = Var[SpecVar]

                # step size control
                dSmax = (abs(Var[SpecVar]) ** 0.5) / 10.0
                if dSmax < 0.1: dSmax = 0.1
                dSmax = math.copysign(dSmax, dS)
                dS = dS * 4.0 / max(it, 1)
                if abs(dS) > abs(dSmax): dS = dSmax

                # predictor
                S = S + dS
                Var = Var + dS * sens
                # cap temperature moves
                Told = math.exp(np.clip(Var[comp] - dS * sens[comp], LN_T_MIN, LN_T_MAX))
                while abs(math.exp(Var[comp]) - Told) > 5.0:
                    dS *= 0.5; S -= dS; Var = Var - dS * sens

                # arm the one-time jump when K ~ 1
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
                        flag_crit = 1  # arm once
            elif flag_crit == 1:
                # one-time jump across the critical and swap phases, then RESET
                dS = math.copysign(K_CritPoint, dS)
                S += 2.0 * dS
                Var += 2.0 * dS * sens
                phase_ref, phase_inc = phase_inc, phase_ref  # swap like Fortran
                flag_crit = 0  # RESET so we don't keep swapping
            # ----------------------------------------------

    print("Done. Wrote output.csv")

def main():
    comp, z, Tc, Pc, omega, b, ac, kij, lij = read_input_txt("input.txt")
    P0, Tseed, K0, comp_ref = dew_seed(comp, z, Tc, Pc, omega, b, ac, kij, lij, P0=0.5, Tstart=298.0)
    T1, K1 = dew_successive_substitution(comp, P0, Tseed, z, K0, Tc, Pc, omega, b, ac, kij, lij)
    continuation(comp, P0, T1, z, K1, Tc, Pc, omega, b, ac, kij, lij, out_csv="output.csv")

if __name__ == "__main__":
    main()
