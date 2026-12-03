import json, math, sys
import numpy as np
def two_seg(x, y, grid):
    best = None
    for xb in grid:
        A = np.stack([np.ones_like(x), np.minimum(x - xb, 0), np.maximum(x - xb, 0)], 1)
        c, *_ = np.linalg.lstsq(A, y, rcond=None); sse = float(((A @ c - y) ** 2).sum())
        if best is None or sse < best[0]:
            best = (sse, xb, c)
    return best
out = {}
for f in sys.argv[1:]:
    rs = json.load(open(f)); p = rs[0]; nv, nh = p["nv"], p["nh"]
    wc = 1 / math.sqrt(p["slh"] * p["slv"])
    w = np.array([o["w_eff"] for o in rs[1:]]); Qr = np.array([o["Q"] / p["Q"] for o in rs[1:]]); chi = np.array([o["chi_v_conn"] for o in rs[1:]])
    m2 = np.array([o["m2_v"] for o in rs[1:]]); sg = np.array([o["sigma"] / p["sigma"] for o in rs[1:]])
    sel = Qr >= 0.70
    sse, wb, c = two_seg(w[sel], Qr[sel], np.linspace(w[sel].min() + 0.01, w[sel].max() - 0.01, 600))
    j = int(np.argmax(chi))
    drop_wc = 1 - float(np.interp(wc, w, Qr))
    # heat drop against the instantaneous second moment of the visible overlap near the onset (Q/Q0 = 1 - k_m <m_v^2>)
    ok = (m2 < 0.15) & (m2 > 2.0 / nv)
    km = float(((1 - Qr[ok]) * m2[ok]).sum() / (m2[ok] ** 2).sum()) if ok.sum() >= 2 else float("nan")
    out[f"{nv}x{nh}"] = dict(nv=nv, nh=nh, w_c_LG=wc, kink=float(wb), slope_before=float(c[1]), slope_after=float(c[2]), chi_peak_w=float(w[j]), chi_peak=float(chi[j]),
                              drop_at_wc=drop_wc, k_m=km, sl_h=p["slh"], sl_v=p["slv"])
    print(f"({nv},{nh}): w_c (LG, measured slopes) {wc:.4f}  kink {wb:.4f}  slope before {c[1]:+.3f} after {c[2]:+.3f}  chi peak at w {w[j]:.3f} (chi {chi[j]:.2f})  "
          f"peak - w_c {w[j] - wc:+.4f}  heat drop at w_c {drop_wc:.4f}  k_m {km:.3f}")
json.dump(out, open("kink_summary.json", "w"), indent=1)
