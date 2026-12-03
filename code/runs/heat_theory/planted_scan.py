"""Planted static scans at the running-example shape: heat Q, sigma, frozen fractions against the planted mode's coupling.
usage: planted_scan.py OUT.json [nv nh] [laws] [ys] [kinds]"""
import json, math, sys, time
import numpy as np
import torch
sys.path.insert(0, "heat_theory")
import sim

out_path = sys.argv[1]
nv = int(sys.argv[2]) if len(sys.argv) > 2 else 196
nh = int(sys.argv[3]) if len(sys.argv) > 3 else 784
laws = sys.argv[4].split(",") if len(sys.argv) > 4 else ["logistic", "probit"]
ys = [float(x) for x in sys.argv[5].split(",")] if len(sys.argv) > 5 else [0.25, 1.0, 4.0]
kinds = sys.argv[6].split(",") if len(sys.argv) > 6 else ["uniform", "gauss"]
WB = [float(x) for x in sys.argv[7].split(",")] if len(sys.argv) > 7 else [0.0, 0.9, 1.0, 1.05, 1.1, 1.15, 1.2, 1.3, 1.45, 1.6, 1.8, 2.1, 2.5]
B = int(sys.argv[8]) if len(sys.argv) > 8 else 128
SW = int(sys.argv[9]) if len(sys.argv) > 9 else 300
r = nh / nv
Z = sim.bulk(nv, nh, 11)
res = []
t0 = time.time()
for kind in kinds:
    u = sim.unit_mode(nv, kind, 21); xi = sim.unit_mode(nh, kind, 22)
    for law in laws:
        for y in ys:
            # unit-slope field variances V_h = bh^2 N_v = 0.1 y, V_v = bv^2 N_h = 0.1 / y (bulk sigma = 1)
            bh = math.sqrt(0.1 * y / nv); bv = math.sqrt(0.1 / (y * nh)); tau = bh / bv
            for wb in WB:
                theta = wb / math.sqrt(bh * bv)
                W = Z + theta * torch.outer(u, xi)
                sv = torch.linalg.svdvals(W)
                m = sim.Machine(W, law, bh, bv)
                gen = torch.Generator().manual_seed(1000 + int(100 * wb))
                v0 = torch.where(u >= 0, 1.0, -1.0).repeat(B, 1) if wb > 0 else torch.where(torch.rand(B, nv, generator=gen) < 0.5, 1.0, -1.0)
                o = m.run(v0, SW, SW // 3, gen, u=u, xi=xi)
                o.pop("v"); o.pop("h")
                o.update(kind=kind, law=law, y=y, tau=tau, r=r, nv=nv, nh=nh, w_bare=wb, w_eff=float(math.sqrt(bh * bv) * sv[0]), bh=bh, bv=bv,
                         sv_bulk=sv[1:].tolist() if wb > 0 else sv.tolist())
                res.append(o)
                print(f"{kind:7s} {law:8s} tau={tau:5.2f} w_eff={o['w_eff']:.3f} Q={o['Q']:+.4f}+-{o['Q_se']:.4f} sigma={o['sigma']:.4f} lin={o['sigma_lin']:.4f} "
                      f"q_v={o['q_v']:.3f} q_h={o['q_h']:.3f} e={o.get('e', 0):.3f} n_v={o['n_v']:.3f} n_h={o['n_h']:.3f} sl_v={o['slv']:.3f} sl_h={o['slh']:.3f}  [{time.time() - t0:.0f}s]", flush=True)
                json.dump(res, open(out_path, "w"))
