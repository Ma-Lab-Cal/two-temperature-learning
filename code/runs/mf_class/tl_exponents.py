"""Thermodynamic-limit exponents from the exact binomial chain at N_* = 1e9 (|g - 1| >> N^-1/2 = 3e-5):
ordered side <|m|> ~ (g - 1)^beta and connected chi ~ (g - 1)^-gamma'; disordered side chi ~ (1 - g)^-gamma.
Also the deterministic fixed point of the composed map (the exact N = infinity order parameter)."""
import json, math, sys
import numpy as np
from scipy import optimize
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import rc
N = 1e9
EPS = [1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2, 1e-1]
out = []
for law in ["probit", "logistic"]:
    for tau, r in [(1, 1), (4, 1), (0.25, 1), (2, 4), (16, 0.25), (0.25, 4)]:
        Nv, Nh = rc.sizes(N, r, "star", tau)
        f = rc.f_law(law)
        rows = []
        for side in ["ordered", "disordered"]:
            for e in EPS:
                g = 1 + e if side == "ordered" else 1 - e
                Kh, Kv = rc.gains(g, tau, r)
                L = rc.landau(Nv, Nh, Kh, Kv, law)
                if side == "ordered":
                    mstar = optimize.brentq(lambda m: f(Kv * f(Kh * m)) - m, 1e-9, 1.0)
                    m0 = mstar
                else:
                    mstar = 0.0; m0 = 0.0
                ns = int(60 / e); burn = int(10 / e)
                Mv, Mh = rc.mc_chain(Nv, Nh, Kh, Kv, law, 64, ns, burn=burn, m0=m0, seed=int(1e6 * e) + (0 if side == "ordered" else 7), thin=max(1, int(0.5 / e)))
                per = []
                for k in range(8):
                    sv = Mv[:, k::8]; sh = Mh[:, k::8]
                    per.append([np.abs(sv).mean(), Nv * (np.mean(sv ** 2) - np.abs(sv).mean() ** 2), np.abs(sh).mean(), Nh * (np.mean(sh ** 2) - np.abs(sh).mean() ** 2), Nv * np.var(sv)])
                per = np.array(per)
                mean = per.mean(0); se = per.std(0, ddof=1) / math.sqrt(8)
                rows.append(dict(side=side, eps=e, g=g, mabs_v=mean[0], mabs_v_se=se[0], chic_v=mean[1], chic_v_se=se[1], mabs_h=mean[2], chic_h=mean[3], chic_h_se=se[3], chi_v=mean[4], chi_v_se=se[4],
                                 m_fixed_point=mstar, m_landau=math.sqrt(max(L["G"] - 1, 0) / L["c_v"])))
        def slope(side, key, lo, hi):
            rr = [x for x in rows if x["side"] == side and lo <= x["eps"] <= hi]
            return float(np.polyfit(np.log([x["eps"] for x in rr]), np.log([x[key] for x in rr]), 1)[0])
        o = dict(law=law, tau=tau, r=r, Nv=Nv, Nh=Nh, rows=rows,
                 beta_fit=slope("ordered", "mabs_v", 1e-3, 1e-2), beta_fit_wide=slope("ordered", "mabs_v", 1e-3, 1e-1),
                 beta_fixed_point=slope("ordered", "m_fixed_point", 1e-3, 1e-2),
                 gamma_fit=-slope("disordered", "chi_v", 1e-3, 1e-2), gamma_prime_fit=-slope("ordered", "chic_v", 1e-3, 1e-2),
                 amplitude_ratio_at_1em3=[x for x in rows if x["side"] == "disordered" and x["eps"] == 1e-3][0]["chi_v"] / [x for x in rows if x["side"] == "ordered" and x["eps"] == 1e-3][0]["chic_v"])
        print(law, tau, r, "beta %.4f (fp %.4f) gamma %.4f gamma' %.4f ratio %.3f" % (o["beta_fit"], o["beta_fixed_point"], o["gamma_fit"], o["gamma_prime_fit"], o["amplitude_ratio_at_1em3"]), flush=True)
        out.append(o)
        json.dump(out, open(sys.argv[1], "w"), indent=1)
