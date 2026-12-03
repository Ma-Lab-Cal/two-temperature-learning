"""Analysis of the reduced-chain FSS scan (results/fss/*.json) -> results/fss_summary.json and a markdown table.

Every quantity is exact for the chain (no sampling error); the quoted intervals are systematic: the spread of the
fitted value over the fit windows N_* >= 125, 1000, 10^4 and over the correction models (N^-1/2 alone, N^-1/2 + N^-1).
"""
import glob, json, math, sys
import numpy as np
from scipy import optimize
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import rc

R = "e4-mf-class/results"
NMINS = [125, 1000, 10000]


def fit_limit(N, y, nmin, order):
    """y = y_inf + a N^-1/2 (+ b N^-1); returns y_inf, a."""
    N = np.asarray(N, float); y = np.asarray(y, float); k = N >= nmin
    cols = [np.ones(k.sum()), N[k] ** -0.5] + ([N[k] ** -1.0] if order == 2 else [])
    c, *_ = np.linalg.lstsq(np.array(cols).T, y[k], rcond=None)
    return float(c[0]), float(c[1])


def fit_power(N, y, nmin, order):
    """ln y = ln A + p ln N + ln(1 + B N^-1/2 (+ C N^-1)); returns p."""
    N = np.asarray(N, float); y = np.abs(np.asarray(y, float)); k = (N >= nmin) & np.isfinite(y)
    if k.sum() < 3 + order:
        return float("nan")
    def res(th):
        A, p, B = th[:3]; C = th[3] if order == 2 else 0.0
        return np.log(A) + p * np.log(N[k]) + np.log(np.abs(1 + B * N[k] ** -0.5 + C * N[k] ** -1.0)) - np.log(y[k])
    p0 = np.polyfit(np.log(N[k]), np.log(y[k]), 1)
    th0 = [math.exp(p0[1]), p0[0], 0.0] + ([0.0] if order == 2 else [])
    s = optimize.least_squares(res, th0, bounds=([1e-12, -5, -50] + ([-500] if order == 2 else []), [1e12, 5, 50] + ([500] if order == 2 else [])))
    return float(s.x[1])


def band(vals):
    v = [x for x in vals if np.isfinite(x)]
    return dict(value=float(v[0]) if v else float("nan"), lo=float(min(v)) if v else float("nan"), hi=float(max(v)) if v else float("nan"))


def analyze(path):
    d = json.load(open(path)); law, tau, r = d["law"], d["tau"], d["r"]
    rows = d["rows"]
    N = [x["N"] for x in rows]
    c = rc.CUBIC[law]
    S = dict(law=law, tau=tau, r=r, N=N, Nv=[x["Nv"] for x in rows], Nh=[x["Nh"] for x in rows])
    S["U_v"] = [x["crit"]["v"]["U"] for x in rows]; S["U_h"] = [x["crit"]["h"]["U"] for x in rows]
    S["cross_U_v"] = [x.get("cross_prev", {}).get("v", {}).get("U", float("nan")) for x in rows]
    S["cross_U_h"] = [x.get("cross_prev", {}).get("h", {}).get("U", float("nan")) for x in rows]
    S["cross_g_v"] = [x.get("cross_prev", {}).get("v", {}).get("g", float("nan")) for x in rows]
    S["peak_v"] = [x["peak_v"]["chiabs"] for x in rows]; S["peak_h"] = [x["peak_h"]["chiabs"] for x in rows]
    S["ratio_at_vpeak"] = [x["peak_v"]["ratio_h_over_v_at_vpeak"] for x in rows]
    S["ratio_of_peaks"] = [x["peak_h"]["chiabs"] / x["peak_v"]["chiabs"] for x in rows]
    S["X_peak_v"] = [x["peak_v"]["X"] for x in rows]
    S["shift_v"] = [x["peak_v"]["g"] - 1 for x in rows]
    S["width_v"] = [x["width_v"]["g"] for x in rows]
    S["mabs_v"] = [x["crit"]["v"]["mabs"] for x in rows]; S["mabs_h"] = [x["crit"]["h"]["mabs"] for x in rows]
    S["tau_int_v"] = [x["crit"]["tau_int_v"] for x in rows]; S["tau_int_absv"] = [x["crit"]["tau_int_absv"] for x in rows]
    # Landau amplitude of the visible connected peak: 0.2102 N_v sqrt(v_v / c_v) at g = 1
    S["peak_v_over_landau"] = [x["peak_v"]["chiabs"] / (0.2102 * x["Nv"] * math.sqrt(x["landau"]["v_v"] / x["landau"]["c_v"])) for x in rows]
    # collapse variable y = m sqrt(N_l) / N_l,eff^(1/4), N_v,eff = N_* / tau, N_h,eff = N_* tau: theory exp(-c y^4 / 2), <y^4> = 1 / (2c)
    S["c_fit_v"] = [1.0 / (2 * x["crit"]["v"]["m4"] * x["Nv"] ** 2 * tau / x["N"]) for x in rows]
    S["c_fit_h"] = [1.0 / (2 * x["crit"]["h"]["m4"] * x["Nh"] ** 2 / (tau * x["N"])) for x in rows]
    S["c_theory"] = c
    fits = {}
    for key in ["U_v", "U_h", "cross_U_v", "cross_U_h"]:
        vals = [fit_limit([n for n, y in zip(N, S[key]) if np.isfinite(y)], [y for y in S[key] if np.isfinite(y)], nm, o)[0] for nm in NMINS for o in (1, 2)]
        fits[key + "_inf"] = band(vals)
    for key, nm_ in [("ratio_at_vpeak", None)]:
        vals = [fit_limit(N, np.array(S[key]) / tau, nm, o) for nm in NMINS for o in (1, 2)]
        fits["ratio_over_tau_inf"] = band([v[0] for v in vals]); fits["ratio_over_tau_coef_Nm12"] = band([v[1] for v in vals])
    for key, expect in [("peak_v", 0.5), ("peak_h", 0.5), ("mabs_v", -0.25), ("mabs_h", -0.25), ("shift_v", -0.5), ("width_v", -0.5), ("tau_int_v", 0.5), ("tau_int_absv", 0.5)]:
        vals = [fit_power(N, S[key], nm, o) for nm in NMINS for o in (1, 2)]
        local = [math.log(S[key][i + 1] / S[key][i]) / math.log(N[i + 1] / N[i]) for i in range(len(N) - 1)]
        fits["exp_" + key] = dict(band(vals), expected=expect, local_last=local[-1] if local else float("nan"), local=local)
    for key in ["c_fit_v", "c_fit_h", "peak_v_over_landau"]:
        fits[key + "_inf"] = band([fit_limit(N, S[key], nm, o)[0] for nm in NMINS for o in (1, 2)])
    # Binder minimum over the scans (a first-order transition shows a negative dip)
    S["U_min_over_scans"] = float(min(min(p["v"]["U"], p["h"]["U"]) for x in rows for p in x["scan"]))
    S["kappa"] = [x["crit"]["tau_int_v"] * math.sqrt(x["landau"]["c_v"] * x["landau"]["v_v"]) for x in rows]
    S["kappa_abs"] = [x["crit"]["tau_int_absv"] * math.sqrt(x["landau"]["c_v"] * x["landau"]["v_v"]) for x in rows]
    fits["kappa_inf"] = band([fit_limit(N, S["kappa"], nm, o)[0] for nm in NMINS for o in (1, 2)])
    # Binder crossing shift |g_x - 1| ~ N^-1 (mean-field: the N^-1/2 correction of U shifts the crossing by N^-1)
    cg = [abs(x) - 0 for x in (np.array(S["cross_g_v"]) - 1)]
    k = [i for i in range(len(N)) if np.isfinite(cg[i]) and cg[i] > 0]
    fits["exp_cross_shift_v"] = dict(band([fit_power([N[i] for i in k], [cg[i] for i in k], nm, 1) for nm in NMINS]), expected=-1.0) if len(k) >= 4 else {}
    # the hidden-layer ratio at the visible peak: tau (1 + a N^-1/2): a from the largest sizes
    S["fits"] = fits
    return S


def main():
    out = [analyze(p) for p in sorted(glob.glob(R + "/fss/fss_*.json"))]
    json.dump(out, open(R + "/fss_summary.json", "w"), indent=1)
    L = ["| law | tau | r | N_* max | U_v(g_c) at max N | U_v inf | U_h inf | U at crossing inf | chi peak exp | <|m|> exp | shift exp | width exp | tau_int exp | ratio/tau at max N | ratio/tau inf | coef of N^-1/2 | c_fit_v / c | U min |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda b, k=4: f"{b['value']:.{k}f} [{b['lo']:.{k}f}, {b['hi']:.{k}f}]"
    for S in out:
        F = S["fits"]
        L.append(f"| {S['law']} | {S['tau']:g} | {S['r']:g} | {S['N'][-1]:.0e} | {S['U_v'][-1]:.5f} | {f(F['U_v_inf'])} | {f(F['U_h_inf'])} | {f(F['cross_U_v_inf'])} | "
                 f"{f(F['exp_peak_v'], 3)} | {f(F['exp_mabs_v'], 3)} | {f(F['exp_shift_v'], 3)} | {f(F['exp_width_v'], 3)} | {f(F['exp_tau_int_v'], 3)} | "
                 f"{S['ratio_at_vpeak'][-1] / S['tau']:.4f} | {f(F['ratio_over_tau_inf'])} | {F['ratio_over_tau_coef_Nm12']['value']:.3f} | {S['c_fit_v'][-1] / S['c_theory']:.4f} | {S['U_min_over_scans']:.3f} |")
    open(R + "/fss_summary.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
