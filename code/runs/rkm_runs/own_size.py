"""Every RKM-line machine's connected first-transition peaks on binarized MNIST, with the two-temperature RBM at the same temperatures.

Sources (all connected within-well peaks, N_l chiabs, geometric mean over realizations):
  dense first-transition protocol (0.1x rate, chi at every update through the rise):
    (196, 784)            clln-edges results/e4_fss_mnist28_pair/analysis.json table (Part AS)
    (784, 196), (784, 3136) clln-edges results/e4_fss_mnist28_dense/analysis.json table (Parts AM, AR)
    (196, 196), (196, 3136) this task's rows (runs_root/e4_rkm_part3_fss), read by the dense scout's own reader (realizations_of, layer_reading)
  the general grid's protocol (sized rate, chi on a schedule): results/running_example.json (7x7 r 1, 4, 16; 14x14 r 1, 4)
Fits: on the dense RKM points, log chi = log c + a log N_own (free a) and c with a = 1/2.
Run with CLLN_EDGES_RESULTS pointing at the task's runs_root. Output results/own_size.json"""
import json, math, os, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parents[1]
CODE = Path("context/code")
sys.path.insert(0, str(CODE))
REC = Path("clln-edges/results")
out = dict(machines={}, sources={})


def put(key, machine, protocol, nv, nh, cv, ch, n, src, w=None, extra=None):
    out["machines"][key] = dict(machine=machine, protocol=protocol, n_v=nv, n_h=nh, tau=math.sqrt(nh / nv), chi_v=cv, chi_h=ch, n=n,
                                c_v=cv / math.sqrt(nv), c_h=ch / math.sqrt(nh), ratio=ch / cv, w_at_peak=w, source=src, **(extra or {}))


for exp, keys in (("e4_fss_mnist28_pair", ["mnist14_paper_nh784", "mnist14_rbm_t_nh784"]),
                  ("e4_fss_mnist28_dense", ["mnist28_paper_nh196", "mnist28_rbm_t_nh196", "mnist28_paper_nh3136", "mnist28_rbm_t_nh3136"])):
    t = json.load(open(REC / exp / "analysis.json"))["table"]
    for k in keys:
        e = t[k]; nv = 196 if k.startswith("mnist14") else 784; nh = int(k.split("_nh")[1])
        put(f"dense|{nv}_{nh}|{'rkm' if '_paper_' in k else '2t'}", "rkm" if "_paper_" in k else "2t", "dense", nv, nh, e["chiabs_v"]["gmean"], e["chiabs_h"]["gmean"],
            e["n_resolved"], f"clln-edges results/{exp}/analysis.json table.{k}", w=e.get("w_v_mean"),
            extra=dict(log_se_v=e["chiabs_v"]["log_se"], log_se_h=e["chiabs_h"]["log_se"]))

# this task's dense rows
if os.environ.get("CLLN_EDGES_RESULTS"):
    from experiments import e4_rkm_part3_fss as P3
    P3.install()
    from experiments import e4_fss_mnist28_dense as DN
    rows = DN.realizations_of(P3.P.ROOT, "this_task")
    by = {}
    for r in rows:
        if r["tag"] != "ftd":
            continue
        lr = DN.layer_reading(r)
        if lr and lr.get("chiabs_h"):
            by.setdefault((r["arm"], r["n_v"], r["nh"]), []).append(dict(seed=r["seed"], chiabs_v=lr["chiabs_v"], chiabs_h=lr["chiabs_h"], w=lr["w_abs_v"],
                                                                        under_resolved=lr.get("under_resolved"), n_points_in_rise=lr.get("n_points_in_rise"), id=r["id"]))
    out["new_rows"] = {f"{a}_{nv}_{nh}": v for (a, nv, nh), v in by.items()}
    for (arm, nv, nh), rs in by.items():
        g = lambda q: float(np.exp(np.mean([math.log(x[q]) for x in rs])))
        lse = lambda q: float(np.std([math.log(x[q]) for x in rs], ddof=1) / math.sqrt(len(rs))) if len(rs) > 1 else 0.0
        mach = "rkm" if arm == "paper" else "2t"
        put(f"dense|{nv}_{nh}|{mach}", mach, "dense", nv, nh, g("chiabs_v"), g("chiabs_h"), len(rs), "this task: runs_root/e4_rkm_part3_fss/runs/*_ftd (copied to results/fss_series/runs)",
            w=float(np.mean([x["w"] for x in rs])), extra=dict(log_se_v=lse("chiabs_v"), log_se_h=lse("chiabs_h"), ratio_per_seed=[x["chiabs_h"] / x["chiabs_v"] for x in rs]))

RE = json.load(open(HERE / "results" / "running_example.json"))
for key, (nv, nh) in {"m7_h49": (49, 49), "m7_h196": (49, 196), "m7_h784": (49, 784), "m14_h196": (196, 196), "m14_h784": (196, 784)}.items():
    for arm, mach in (("paper", "rkm"), ("rbm_y1", "2t")):
        a = RE[f"{key}|{arm}"]["agg"]
        put(f"grid|{nv}_{nh}|{mach}", mach, "grid", nv, nh, a["chi_v"]["mean"], a["chi_h"]["mean"], a["chi_v"]["n"], f"results/running_example.json {key}|{arm}", w=a["w_at_peak"]["mean"])

for proto in ("dense", "grid"):
    for mach in ("rkm", "2t"):
        X = []; Y = []
        for v in out["machines"].values():
            if v["machine"] == mach and v["protocol"] == proto:
                X += [v["n_v"], v["n_h"]]; Y += [v["chi_v"], v["chi_h"]]
        if len(X) >= 3:
            lx, ly = np.log(X), np.log(Y); A = np.vstack([np.ones_like(lx), lx]).T; (b0, a), res, *_ = np.linalg.lstsq(A, ly, rcond=None)
            resid = ly - A @ np.array([b0, a]); se_a = math.sqrt((resid ** 2).sum() / max(len(X) - 2, 1) / ((lx - lx.mean()) ** 2).sum())
            c_half = float(np.exp(np.mean(ly - 0.5 * lx))); rms = float(np.sqrt(np.mean((ly - 0.5 * lx - math.log(c_half)) ** 2)))
            out[f"fit_{proto}_{mach}"] = dict(n_layers=len(X), exponent=float(a), exponent_se=se_a, prefactor=float(np.exp(b0)), c_half=c_half, rms_log_scatter_at_half=rms)
json.dump(out, open(HERE / "results" / "own_size.json", "w"), indent=1)
for k, v in sorted(out["machines"].items()):
    print(f"{k:24s} chi_v {v['chi_v']:6.2f} chi_h {v['chi_h']:6.2f} ratio {v['ratio']:5.2f} (tau {v['tau']:.2f}) c_v {v['c_v']:.3f} c_h {v['c_h']:.3f} n {v['n']} w {v['w_at_peak']}")
for k in [k for k in out if k.startswith("fit_")]:
    print(k, out[k])
