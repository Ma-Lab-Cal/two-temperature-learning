"""Bias of the draft's chain protocols on the connected susceptibility peak, in the exact binomial chain (no bulk):
'bachtis' = 128 chains x 300 sweeps from m0 = 0.68, first 75 discarded; 'stationary' = 128 x 900 from random, first 300
discarded. 20 independent repetitions per coupling; the peak of each repetition's curve against the exact
(transfer-operator) peak."""
import json, math, sys
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import rc, fss_scan as FS
PROTO = dict(bachtis=(300, 75, 0.68), stationary=(900, 300, None), long3000=(3000, 750, 0.68))
out = []
for law, tau in [("probit", 1.0), ("probit", 2.0), ("probit", 4.0)]:
    for N in [500, 1000, 2000, 4000, 8000]:
        row, solve = FS.one_size(law, tau, 1.0, N)
        Xs = np.arange(-1.0, 4.01, 0.25); gs = row["g_c"] + Xs * row["s"]
        exact_v = [solve(g)["v"]["chiabs"] for g in gs]; exact_h = [solve(g)["h"]["chiabs"] for g in gs]
        o = dict(law=law, tau=tau, N=N, X=Xs.tolist(), exact_v=exact_v, exact_h=exact_h, exact_peak_v=row["peak_v"]["chiabs"], exact_peak_h=row["peak_h"]["chiabs"],
                 tau_int_v=row["crit"]["tau_int_v"], tau_int_absv=row["crit"]["tau_int_absv"])
        for name, (ns, burn, m0) in PROTO.items():
            pk_v, pk_h, curves = [], [], []
            for rep in range(20):
                cv, ch = [], []
                for gi, g in enumerate(gs):
                    Kh, Kv = rc.gains(g, tau, 1.0)
                    Mv, Mh = rc.mc_chain(N, N, Kh, Kv, law, 128, ns, burn=burn, m0=m0, seed=1000 * rep + gi + 17 * N)
                    cv.append(rc.moments(Mv, N)["chiabs"]); ch.append(rc.moments(Mh, N)["chiabs"])
                i = int(np.argmax(cv)); pk_v.append(max(cv)); pk_h.append(ch[i]); curves.append(cv)
            o[name] = dict(peak_v_mean=float(np.mean(pk_v)), peak_v_se=float(np.std(pk_v, ddof=1) / math.sqrt(20)),
                           ratio_mean=float(np.mean(np.array(pk_h) / np.array(pk_v))), ratio_se=float(np.std(np.array(pk_h) / np.array(pk_v), ddof=1) / math.sqrt(20)),
                           curve_mean=np.mean(curves, 0).tolist())
        print(law, tau, N, "exact %.3f ratio %.3f | " % (o["exact_peak_v"], row["peak_v"]["ratio_h_over_v_at_vpeak"]) +
              " ".join("%s %.3f+-%.3f r %.3f" % (k, o[k]["peak_v_mean"], o[k]["peak_v_se"], o[k]["ratio_mean"]) for k in PROTO), "tau_int %.1f" % o["tau_int_v"], flush=True)
        out.append(o); json.dump(out, open(sys.argv[1], "w"), indent=1)
