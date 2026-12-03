"""The RKM's temperature ratio read from its update rule (the conductance sums), at the init and through training.

The circuit's link argument for hidden node j is sqrt(beta N_v) (v W + b)_j / M_j with M_j = sum_i |w_ij| + |b_j| + g_leak (rkm_noneq.CircuitChain),
so against the network energy -v W h the hidden layer's inverse temperature at node j is proportional to g_h,j = sqrt(beta N_v) / M_j and the
visible one's to g_v,i = sqrt(beta N_h) / M_i. With M_j about N_v <|w|> and M_i about N_h <|w|>, tau = T_v / T_h = g_h / g_v = sqrt(N_h / N_v).
Two readings per W snapshot of the general-2t circuit rows (branch worktree snaps, W, a, b):
  tau_mean  <g_h> / <g_v> over nodes (the rows' own gain_h_mean / gain_v_mean)
  tau_mode  (sum_j v1_j^2 g_h,j) / (sum_i u1_i^2 g_v,i): the gains weighted by the ordering mode (top singular pair of W), the ratio that
            enters the mode's two linear responses K_h and K_v
plus the init value for shapes without snapshots (fresh circuit draws: W ~ N(0, sigma0^2), sigma0 1e-3 S, a = b = 0, g_leak 1e-4 S).
Output results/wired_tau.json"""
import json, math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parents[1]
SNAPS = Path("results/e4_general_2t/runs")
BETA, GL, S0 = 0.1, 1e-4, 1e-3


def taus(W, a, b):
    nv, nh = W.shape
    Mh = np.abs(W).sum(0) + np.abs(b) + GL; Mv = np.abs(W).sum(1) + np.abs(a) + GL
    gh = math.sqrt(BETA * nv) / Mh; gv = math.sqrt(BETA * nh) / Mv
    U, S, Vt = np.linalg.svd(W, full_matrices=False); u1, v1 = U[:, 0], Vt[0]
    return dict(tau_mean=float(gh.mean() / gv.mean()), tau_mode=float((v1 ** 2 @ gh) / (u1 ** 2 @ gv)),
                cv_h=float(gh.std() / gh.mean()), cv_v=float(gv.std() / gv.mean()), sv1=float(S[0]))


out = dict(snapshots={}, init_draws={})
for d in sorted(SNAPS.glob("mnist*_paper_nh*_s*")):
    rows = []
    for f in sorted((d / "snaps").glob("W_*.npz")):
        z = np.load(f); r = taus(z["W"].astype(np.float64), z["a"].astype(np.float64), z["b"].astype(np.float64)); r["step"] = int(z["step"]); rows.append(r)
    nv, nh = np.load(next((d / "snaps").glob("W_*.npz")))["W"].shape
    out["snapshots"][d.name] = dict(n_v=int(nv), n_h=int(nh), sqrt_r=math.sqrt(nh / nv), rows=rows)
rng = np.random.default_rng(0)
for nv, nh in [(784, 196), (196, 196), (196, 784), (784, 3136), (196, 3136), (49, 49), (49, 196), (49, 784), (784, 784)]:
    rs = [taus(rng.normal(0, S0, (nv, nh)), np.zeros(nv), np.zeros(nh)) for _ in range(3)]
    out["init_draws"][f"{nv}_{nh}"] = dict(n_v=nv, n_h=nh, sqrt_r=math.sqrt(nh / nv), tau_mean=float(np.mean([r["tau_mean"] for r in rs])),
                                          tau_mode=float(np.mean([r["tau_mode"] for r in rs])), cv_h=float(np.mean([r["cv_h"] for r in rs])), cv_v=float(np.mean([r["cv_v"] for r in rs])))
json.dump(out, open(HERE / "results" / "wired_tau.json", "w"), indent=1)
for k, v in out["init_draws"].items():
    print("init", k, "sqrt r %.3f mean %.4f mode %.4f" % (v["sqrt_r"], v["tau_mean"], v["tau_mode"]))
for k, v in out["snapshots"].items():
    r = v["rows"]; pick = [x for x in r if x["step"] in (0, 300, 3000, 30000, 120000)]
    print(k, "sqrt r %.2f" % v["sqrt_r"], " ".join("%d: %.3f/%.3f" % (x["step"], x["tau_mean"], x["tau_mode"]) for x in pick))
