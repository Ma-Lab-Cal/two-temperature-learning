"""Kink of sigma against mode0_weff on the 66 general-grid MNIST machines (curves.json): continuous two-segment fit, the connected
susceptibility peak, and the predicted bulk-renormalized critical coupling w_c = ((1 + pi V_h / 2)(1 + pi V_v / 2))^(1/4), V_h = 0.1 y, V_v = 0.1 / y."""
import json, math, sys
import numpy as np
P = "papers/data/src/results/e4_general_2t/curves.json"
d = json.load(open(P))["runs"]
NV = {"mnist7": 49, "mnist14": 196}; Y = {"paper": 1.0, "rbm_y0p25": 0.25, "rbm_y1": 1.0, "rbm_y4": 4.0}

def two_seg(x, y, grid):
    best = None
    for xb in grid:
        A = np.stack([np.ones_like(x), np.minimum(x - xb, 0), np.maximum(x - xb, 0)], 1)
        c, *_ = np.linalg.lstsq(A, y, rcond=None); sse = float(((A @ c - y) ** 2).sum())
        if best is None or sse < best[0]:
            best = (sse, xb, c)
    return best

rows = []
for k, x in d.items():
    ds, rest = k.split("_", 1); arm, nh, s = rest.rsplit("_", 2); nh = int(nh[2:]); nv = NV[ds]; r = nh / nv
    y = Y.get(arm, math.sqrt(nv / nh)); tau = math.sqrt(r) * y
    if abs(tau - 1) < 1e-6:
        continue
    w = np.array(x["mode0_weff"]); sig = np.array(x["sig_sigma"]); chi = np.array(x["chiabs_u1"]) * nv
    s0 = sig[:5].mean(); yrel = sig / s0
    # window: from w = 0.85 (or the start) to the first point where sigma has fallen to 0.75 of its start
    i_end = int(np.argmax(yrel < 0.75)) if (yrel < 0.75).any() else len(w) - 1
    sel = np.arange(len(w)) <= i_end; sel &= w >= min(0.85, w[i_end] - 0.3)
    xs, ys = w[sel], yrel[sel]
    if xs.size < 8:
        continue
    grid = np.linspace(xs.min() + 0.02, xs.max() - 0.02, 400)
    sse, wb, c = two_seg(xs, ys, grid)
    # chi peak (connected, visible) before the window end + margin
    j = int(np.argmax(np.where(np.arange(len(w)) <= i_end + 20, chi, -np.inf)))
    Vh, Vv = 0.1 * y, 0.1 / y
    if arm == "paper":
        Vh = Vv = 0.1
    wc = ((1 + math.pi * Vh / 2) * (1 + math.pi * Vv / 2)) ** 0.25
    rows.append(dict(key=k, nv=nv, nh=nh, arm=arm, tau=tau, y=y, kink=float(wb), slope_before=float(c[1]), slope_after=float(c[2]), chi_peak_w=float(w[j]), w_c_pred=wc))
cells = {}
for r_ in rows:
    cells.setdefault((r_["nv"], r_["nh"], r_["arm"]), []).append(r_)
print(" nv  nh arm        tau    w_c pred | kink (seeds)            | chi peak w   | slope before/after")
for kk in sorted(cells, key=lambda t: (t[0], t[1], cells[t][0]["tau"])):
    rs = cells[kk]
    print(f"{kk[0]:3d} {kk[1]:4d} {kk[2]:10s} {rs[0]['tau']:5.2f}  {rs[0]['w_c_pred']:.3f} | " + " ".join(f"{q['kink']:.3f}" for q in rs) +
          f" | " + " ".join(f"{q['chi_peak_w']:.3f}" for q in rs) + " | " + " ".join(f"{q['slope_before']:.2f}/{q['slope_after']:.2f}" for q in rs))
json.dump(rows, open(sys.argv[1], "w"), indent=1)
k = np.array([q["kink"] - q["w_c_pred"] for q in rows]); p = np.array([q["chi_peak_w"] - q["kink"] for q in rows])
print(f"kink - w_c(pred): mean {k.mean():+.4f} sd {k.std(ddof=1):.4f} n {k.size};  chi peak - kink: mean {p.mean():+.4f} sd {p.std(ddof=1):.4f}, positive in {int((p > 0).sum())} of {p.size}")
for yy in (0.25, 1.0, 4.0):
    kk_ = np.array([q["kink"] for q in rows if q["y"] == yy]); pp = np.array([q["w_c_pred"] for q in rows if q["y"] == yy])
    print(f"  y={yy}: kink mean {kk_.mean():.4f} sd {kk_.std(ddof=1):.4f} (n {kk_.size}); predicted {pp.mean():.4f}")
