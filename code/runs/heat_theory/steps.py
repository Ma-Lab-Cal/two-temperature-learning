"""Staircase check: two and three orthogonal planted Gaussian modes at the running-example shape (probit, tau = 2 and logistic, tau = 2);
the heat against the total frozen fractions, and the closed theory (which depends on the frozen fractions only)."""
import json, math, sys, time
import numpy as np
import torch
sys.path.insert(0, "heat_theory")
import sim, theory_lg as T

nv, nh = 196, 784
Z = sim.bulk(nv, nh, 11)
g = torch.Generator().manual_seed(77)
U = torch.linalg.qr(torch.randn(nv, 3, generator=g))[0].T; X = torch.linalg.qr(torch.randn(nh, 3, generator=g))[0].T
y = 1.0; bh = math.sqrt(0.1 * y / nv); bv = math.sqrt(0.1 / (y * nh))
lam2_bulk = (torch.linalg.svdvals(Z) ** 2).numpy()
# protocol: mode 1 at w 1.5, then mode 2 grown 0 -> 1.4 with mode 1 fixed, then mode 3 grown 0 -> 1.3 with modes 1, 2 fixed
path = [(0, 0, 0), (1.5, 0, 0)] + [(1.5, w2, 0) for w2 in (1.5, 1.6, 1.7, 1.8, 1.9, 2.05, 2.2, 2.4)] + [(1.5, 2.4, w3) for w3 in (1.8, 2.0, 2.2, 2.4, 2.6, 2.8)]
res = []; t0 = time.time()
for law in ("probit", "logistic"):
    Q0 = None
    for ws in path:
        W = Z.clone()
        for k, w in enumerate(ws):
            if w > 0:
                W = W + (w / math.sqrt(bh * bv)) * torch.outer(U[k], X[k])
        m = sim.Machine(W, law, bh, bv)
        gen = torch.Generator().manual_seed(900 + len(res))
        v0 = torch.sign(sum(U[k] for k in range(3) if ws[k] > 0) + 1e-9 * torch.randn(nv, generator=gen)).repeat(128, 1) if any(ws) else torch.where(torch.rand(128, nv, generator=gen) < 0.5, 1.0, -1.0)
        o = m.run(v0, 400, 130, gen, u=U[0], xi=X[0]); o.pop("v"); o.pop("h")
        if Q0 is None:
            Q0 = o["Q"]
        qv, qh = max(o["q_v_split"], 0), max(o["q_h_split"], 0)
        th = T.heat(law, bh, bv, lam2_bulk, nv, nh, q_v=qv, q_h=qh, kind="gauss")
        th0 = T.heat(law, bh, bv, lam2_bulk, nv, nh, kind="gauss")
        o.update(law=law, ws=ws, Qrel=o["Q"] / Q0, Qrel_th=th["Q"] / th0["Q"], q_v=qv, q_h=qh)
        res.append(o)
        print(f"{law:8s} w={ws}  q_v {qv:.3f} q_h {qh:.3f}  Q/Q0 sim {o['Qrel']:.4f} closed theory {o['Qrel_th']:.4f}  sigma {o['sigma']:.3f} [{time.time() - t0:.0f}s]", flush=True)
        json.dump(res, open("steps2.json", "w"))
