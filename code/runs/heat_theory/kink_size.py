"""Finite-size series of the heat kink at r = 4 on the tau = sqrt(r) line (probit, y = 1) and at y = 4: shapes (49,196), (196,784), (784,3136)
(the 7x7, 14x14 and 28x28 visible sizes of the running example). Planted Gaussian mode on a unit-variance bulk; dense scan of the mode coupling.
usage: kink_size.py OUT.json nv nh law y B sweeps"""
import json, math, sys, time
import torch
sys.path.insert(0, "heat_theory")
import sim

out, nv, nh, law, y, B, SW = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], float(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7])
WB = [0.0, 0.9, 0.96, 1.0, 1.03, 1.06, 1.09, 1.12, 1.15, 1.18, 1.21, 1.25, 1.3, 1.36, 1.43, 1.5, 1.6]
Z = sim.bulk(nv, nh, 11); u = sim.unit_mode(nv, "gauss", 21); xi = sim.unit_mode(nh, "gauss", 22)
bh = math.sqrt(0.1 * y / nv); bv = math.sqrt(0.1 / (y * nh))
res = []; t0 = time.time()
for wb in WB:
    W = Z + (wb / math.sqrt(bh * bv)) * torch.outer(u, xi)
    sv = torch.linalg.svdvals(W)
    m = sim.Machine(W, law, bh, bv)
    gen = torch.Generator().manual_seed(500 + int(100 * wb))
    v0 = torch.where(u >= 0, 1.0, -1.0).repeat(B, 1) if wb > 0 else torch.where(torch.rand(B, nv, generator=gen) < 0.5, 1.0, -1.0)
    o = m.run(v0, SW, SW // 3, gen, u=u, xi=xi); o.pop("v"); o.pop("h")
    o.update(nv=nv, nh=nh, law=law, y=y, tau=bh / bv, w_bare=wb, w_eff=float(math.sqrt(bh * bv) * sv[0]), bh=bh, bv=bv, sv_bulk=(sv[1:] if wb > 0 else sv).tolist())
    res.append(o)
    print(f"({nv},{nh}) w_eff {o['w_eff']:.3f} Q/spin {o['Q'] / (nv + nh):+.4f} sigma/spin {o['sigma'] / (nv + nh):.5f} chi_v {o.get('chi_v_conn', 0):.2f} e {o.get('e_split', 0):.4f} "
          f"m2v {o.get('m2_v', 0):.4f} [{time.time() - t0:.0f}s]", flush=True)
    json.dump(res, open(out, "w"))
