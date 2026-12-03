"""One training row of Part AU's protocol on the SG13G2 latch (or its chain twin), written under $E4CF_RESULTS/<group>/runs/<id>/.

    python run_row.py --arm phys_latch --shape 24x8 --seed 0 [--steps 3000] [--mm-seed 17] [--view hand] [--corner tt] [--temp 27] [--group t32]

The rate: Part AU's rate times (1 V / v0)^2, so that the squared-drop rule at v0 = 1.2 V takes the same steps in W as Part AU's rows at
1 V (the binarized dynamics are scale free in v0 except for this factor); the chain twin then reproduces Part AU's landed chain row.
--mm-seed draws one frozen local-mismatch set per latch (draw i from numpy default_rng([mm_seed, i]), the hidden latches first, then the
visible: the draws whose node-referred offsets calib_sg13.py offsets --seed mm_seed measured).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RES = Path(os.environ.get("E4CF_RESULTS", "results/e4cf"))
os.environ["CLLN_EDGES_RESULTS"] = str(RES)
sys.path.insert(0, str(HERE))
import phys_sg13 as PS  # noqa: E402
import sg13  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True); ap.add_argument("--shape", required=True); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int); ap.add_argument("--tag", default=""); ap.add_argument("--group", default="t32")
    ap.add_argument("--view", default="hand"); ap.add_argument("--corner", default="tt"); ap.add_argument("--temp", type=float, default=27.0)
    ap.add_argument("--mm-seed", type=int, help="frozen mismatch: draw i = sg13.draw_mismatch(default_rng([mm_seed, i])), hidden nodes first (the draws of calib_sg13.py offsets --seed mm_seed)")
    ap.add_argument("--rate-mult", type=float)
    ap.add_argument("--set", nargs="*", default=[], help="setting overrides k=v")
    a = ap.parse_args(argv)
    import torch
    torch.set_num_threads(1)
    P = PS.install(view=a.view, corner=a.corner, temp=a.temp)
    P.ROOT = RES / a.group; P.ROOT.mkdir(parents=True, exist_ok=True)
    S = dict(P.SETTING)
    for kv in a.set:
        k, v = kv.split("="); S[k] = type(S[k])(float(v)) if isinstance(S[k], (int, float)) and not isinstance(S[k], bool) else v
    rm = a.rate_mult if a.rate_mult is not None else P.RATE_MULT.get(a.shape, 1.0) / S["v0"] ** 2
    tag = a.tag or "_".join(x for x in ([f"mm{a.mm_seed}"] if a.mm_seed is not None else []) + ([a.view] if a.view != "hand" else []) +
                            ([f"{a.corner}{a.temp:g}"] if (a.corner, a.temp) != ("tt", 27.0) else []))
    rid = P.run_id(a.arm, a.shape, a.seed, tag)
    d = P.ROOT / "runs" / rid
    if (d / "log.txt").exists() and "done " in open(d / "log.txt").read():
        print("exists", rid); return
    r = P.Row(a.arm, a.shape, a.seed, S, steps=a.steps, tag=tag, rate_mult=rm)
    if a.mm_seed is not None:
        draws = [sg13.draw_mismatch(np.random.default_rng([a.mm_seed, i])) for i in range(r.n_h + r.n_v)]
        mh = np.array(draws[:r.n_h], dtype=object); mv = np.array(draws[r.n_h:], dtype=object)
        r.phys.mismatch = dict(h=mh, v=mv)
        r.config["mm_seed"] = a.mm_seed
    r.config.update(view=a.view, corner=a.corner, temp=a.temp, rate_mult_vs_part_au=rm, device="IHP SG13G2 sg13_lv_nmos/pmos PSP 103, ngspice 47")
    P.jdump(r.config, r.dir / "config.json")
    r.train()


if __name__ == "__main__":
    main()
