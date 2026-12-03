"""Finite-size scan of the exact reduced chain (rank-one couplings, no bulk unless --bulk).

For each noise law, tau and r, and each shared size N_* (N_v, N_h from sizes(N, r, 'star', tau)):
  * at the critical coupling g = K_h K_v = 1: Binder U, <|m|>, <m^2>, connected and full chi of both layers,
    integrated autocorrelation times of m_v and |m_v|, the critical distribution P(m_v) on x = m_v N_v^(1/4);
  * a scan in the scaling variable X = (g - 1) / sqrt(c_v v_v) (Landau scale at g = 1), the connected-chi peaks of
    both layers (position, height), the visible half-maximum width, and the mode energies;
  * the Binder crossing g_x of consecutive sizes and U there.
Exact lattice operator for max(N_v, N_h) <= LAT, Nystrom operator above.
Usage: python fss_scan.py OUT.json law tau r [--sizes ...]
"""
import argparse, json, math, sys, time
import numpy as np
from scipy import optimize
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import rc

LAT = 2000
SIZES = [125, 250, 500, 1000, 2000, 4000, 10000, 30000, 100000, 300000, 1000000, 3000000, 10000000]


def make_solver(law, tau, r, N, dh=0.0, dv=0.0):
    Nv, Nh = rc.sizes(N, r, "star", tau)
    cache = {}
    def solve(g):
        key = round(g, 12)
        if key not in cache:
            Kh, Kv = rc.gains(g, tau, r)
            if dh == 0 and dv == 0 and max(Nv, Nh) <= LAT:
                cache[key] = rc.lattice_to(Nv, Nh, Kh, Kv, law)
            else:
                cache[key] = rc.TO(Nv, Nh, Kh, Kv, law, dh, dv)
        return cache[key]
    return Nv, Nh, solve


def slim(o):
    return dict(v=o["v"], h=o["h"], tau_int_v=o["tau_int_v"], tau_int_absv=o["tau_int_absv"], e_same=o["e_same"], e_prev=o["e_prev"])


def one_size(law, tau, r, N, dh=0.0, dv=0.0):
    t0 = time.time()
    Nv, Nh, solve = make_solver(law, tau, r, N, dh, dv)
    Kh, Kv = rc.gains(1.0, tau, r)
    L = rc.landau(Nv, Nh, Kh, Kv, law, dh, dv)
    g_c = 1.0 / L["G"] * 1.0 if (dh or dv) else 1.0     # with an annealed bulk the critical bare g is 1 / (slope_h slope_v)
    s = math.sqrt(L["c_v"] * L["v_v"]) / (L["G"])         # Landau scale of g around g_c
    o = solve(g_c)
    x = o["mv"] * Nv ** 0.25
    dens = o["pv"] / (x[1] - x[0])
    xg = np.linspace(-4, 4, 161)
    crit = dict(slim(o), P_x=np.interp(xg, x, dens, left=0, right=0).tolist(), x_grid=xg.tolist())
    Xs = np.arange(-3.0, 7.01, 0.5)
    scan = []
    for X in Xs:
        oo = solve(g_c + X * s)
        scan.append(dict(X=float(X), g=g_c + X * s, **slim(oo)))
    def peak(layer):
        vals = [p[layer]["chiabs"] for p in scan]
        i = int(np.argmax(vals)); lo = Xs[max(i - 1, 0)]; hi = Xs[min(i + 1, len(Xs) - 1)]
        res = optimize.minimize_scalar(lambda X: -solve(g_c + X * s)[layer]["chiabs"], bounds=(lo, hi), method="bounded", options=dict(xatol=1e-3))
        return float(res.x), float(-res.fun)
    Xv, pv = peak("v"); Xh, ph = peak("h")
    # half-maximum width of the visible connected chi
    fv = lambda X: solve(g_c + X * s)["v"]["chiabs"] - pv / 2
    try:
        xl = optimize.brentq(fv, -6, Xv, xtol=1e-3); xr = optimize.brentq(fv, Xv, 40, xtol=1e-3)
        width = (xr - xl) * s
    except ValueError:
        xl = xr = width = float("nan")
    return dict(N=N, Nv=Nv, Nh=Nh, g_c=g_c, s=s, landau=L, crit=crit, scan=scan,
                peak_v=dict(X=Xv, g=g_c + Xv * s, chiabs=pv, ratio_h_over_v_at_vpeak=solve(g_c + Xv * s)["h"]["chiabs"] / pv),
                peak_h=dict(X=Xh, g=g_c + Xh * s, chiabs=ph), width_v=dict(g=width, X_left=xl, X_right=xr), seconds=time.time() - t0), solve


def crossing(solveA, solveB, g_c, s, layer="v"):
    f = lambda g: solveA(g)[layer]["U"] - solveB(g)[layer]["U"]
    lo, hi = g_c - 3 * s, g_c + 3 * s
    try:
        gx = optimize.brentq(f, lo, hi, xtol=1e-10 + 1e-5 * s)
        return dict(g=gx, U=solveB(gx)[layer]["U"])
    except ValueError:
        return dict(g=float("nan"), U=float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("law"); ap.add_argument("tau", type=float); ap.add_argument("r", type=float)
    ap.add_argument("--sizes", type=float, nargs="*", default=SIZES)
    ap.add_argument("--dh", type=float, default=0.0); ap.add_argument("--dv", type=float, default=0.0)
    a = ap.parse_args()
    rows = []; prev = None
    for N in a.sizes:
        try:
            row, solve = one_size(a.law, a.tau, a.r, int(N), a.dh, a.dv)
        except MemoryError as e:
            print("skip", N, e, flush=True); break
        if prev is not None:
            row["cross_prev"] = dict(v=crossing(prev[1], solve, row["g_c"], prev[0]["s"], "v"), h=crossing(prev[1], solve, row["g_c"], prev[0]["s"], "h"))
        rows.append(row); prev = (row, solve)
        print(a.law, a.tau, a.r, int(N), row["Nv"], row["Nh"], "U_v %.4f U_h %.4f" % (row["crit"]["v"]["U"], row["crit"]["h"]["U"]),
              "peak_v %.3f at X %.2f ratio %.3f" % (row["peak_v"]["chiabs"], row["peak_v"]["X"], row["peak_h"]["chiabs"] / row["peak_v"]["chiabs"]),
              "tau_int %.1f" % row["crit"]["tau_int_v"], "cross", row.get("cross_prev", {}).get("v"), "%.0fs" % row["seconds"], flush=True)
        json.dump(dict(law=a.law, tau=a.tau, r=a.r, dh=a.dh, dv=a.dv, U_star=rc.U_STAR, rows=rows), open(a.out, "w"))


if __name__ == "__main__":
    main()
