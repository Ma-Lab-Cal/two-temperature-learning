"""Task clln-e4-general-2t (effort 4): the GENERAL two-temperature RBM, layer temperatures set independently of the layer shape.

The RKM (Guzman et al., PNAS 2026) fixes each layer's temperature by the other layer's size: in rkm.ProbitRBM's gains g_h = sqrt(beta_h N_v) / c_h,
g_v = sqrt(beta_v N_h) / c_v with c_h = N_v s0 sqrt(2/pi), c_v = N_h s0 sqrt(2/pi), the matched RBM (beta_h = beta_v = beta, arm rbm_t of the disorder
scout) has g_h / g_v = sqrt(N_h / N_v) = sqrt(r): one curve in the (aspect ratio r, gain ratio rho = g_h / g_v) plane. This driver moves OFF that curve:
(beta_h, beta_v) = (beta y, beta / y), so beta_h beta_v = beta^2 (every direction's two-sweep loop gain at the init stays the matched RBM's and the
circuit's) and rho = sqrt(r) y. y = 1 is the RKM curve (the matched RBM), y = r^(-1/2) is the one-temperature control (rho = 1, arm rbm_1t of Part AF).
The temperature of a layer is its comparator noise, T_layer ~ 1 / g_layer, so rho > 1 is a hidden layer COLDER than the visible one.

Machinery reused unchanged: task clln-e4-layer-asymmetry's driver (training row, snapshots, evaluation: ridge probe on E[h|v], reconstruction,
generation and mixing through a digital classifier, entropy production) on Part AF's binarized MNIST 6000-image subset, itself on the collapse /
non-equilibrium scouts' machinery. Added here: arms rbm_y<tag> (tag from the y list), the chain rebuilt from the row's own betas, the row list,
the lanes and the analysis (e4_general_2t_analysis.py).

Commands: setup (data check), declare is written by hand (results/e4_general_2t/declared.json), rows, job (train + evaluate one row), analyze,
figures, coord.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clln_edges import rkm  # noqa: E402
from clln_edges import rkm_noneq as Q  # noqa: E402
from clln_edges.paths import results_dir  # noqa: E402
from experiments import e4_layer_asymmetry as LA  # noqa: E402
from experiments import e4_rkm_collapse as C  # noqa: E402
from experiments import e4_rkm_mnist_law as ML  # noqa: E402

EXP = "e4_general_2t"
ROOT = results_dir(EXP)
COORD = Path("coord/clln_edges_e4_general_2t.json")
utcnow, jdump, jload, log = LA.utcnow, LA.jdump, LA.jload, LA.log

YS = {"rbm_y0p25": 0.25, "rbm_y1": 1.0, "rbm_y4": 4.0}          # beta_h = beta y, beta_v = beta / y ; rho = sqrt(r) y
NEW_ARMS = {a: dict(model="rbm_t", rule="local", tshift=y) for a, y in YS.items()}
SEEDS = (0, 1, 2)
# shape -> (dataset, N_h); ratios r = N_h / N_v: 1, 4, 16 on 7x7 (N_v 49), 1, 4 on 14x14 (N_v 196)
SHAPES = {"m7_h49": 1, "m7_h196": 4, "m7_h784": 16, "m14_h196": 1, "m14_h784": 4}
ONE_TEMP_SHAPES = ("m7_h196", "m14_h784")          # rbm_1t is a separate row where it is not already y = 1 (r 1) or y = 1/4 (r 16)


def betas_of(arm, n_v, nh, beta):
    """(beta_h, beta_v) of an arm of this task."""
    if arm == "rbm_1t":
        return ML.one_temp_betas(n_v, nh, beta)
    y = C.ARMS[arm]["tshift"]
    return beta * y, beta / y


def install():
    LA.ROOT = ROOT; LA.COORD = COORD
    LA.SHAPES["m14_h784"] = ("mnist14", 784)
    LA.install()
    for k, v in NEW_ARMS.items():
        C.ARMS[k] = v
    LA.Run = Run; LA.build_chain = build_chain; LA.get_rates = get_rates
    import experiments.e4_layer_asymmetry_analysis as AN
    AN.ROOT = ROOT


def get_rates(mult=1.0):
    r = ML.get_rates()
    arms = ("paper", "rbm_1t") + tuple(YS)
    return {ds: {arm: r[ds]["paper"] * mult for arm in arms} for ds in r}


class Run(LA.Run):
    """The layer-asymmetry row with the two layers' temperatures set from the arm (arms rbm_y*)."""

    def __init__(self, dataset, arm, nh, seed, device, setting, rates, **kw):
        super().__init__(dataset, arm, nh, seed, device, setting, rates, **kw)
        if "tshift" in self.spec:
            bh, bv = betas_of(arm, self.n_v, nh, setting["beta_paper"])
            self.model.set_betas(bh, bv); m = self.model
            self.config["probit"].update(g_h=m.g_h, g_v=m.g_v, beta_h=bh, beta_v=bv)
        if arm in ("rbm_1t",) or "tshift" in self.spec:
            m = self.model
            self.config["general_2t"] = dict(y=(self.spec.get("tshift") if "tshift" in self.spec else self.n_v ** 0.5 / nh ** 0.5), ratio=nh / self.n_v,
                                              rho=m.g_h / m.g_v, g_h=m.g_h, g_v=m.g_v)
        else:
            self.config["general_2t"] = dict(y=1.0, ratio=nh / self.n_v, rho=math.sqrt(nh / self.n_v), circuit=True)
        jdump(self.config, self.dir / "config.json")


def build_chain(cfg, z):
    ds, arm, nh, seed = cfg["dataset"], cfg["arm"], cfg["nh"], cfg["seed"]; S = cfg["setting"]; n_v = cfg["n_v"]
    if arm == "paper":
        m = C.make_rkm(n_v, nh, seed, "cpu", S)
    else:
        m = rkm.ProbitRBM(n_v, nh, S["sigma0"], seed, S["beta_paper"], device="cpu")
        bh, bv = betas_of(arm, n_v, nh, S["beta_paper"]); m.set_betas(bh, bv)
    with torch.no_grad():
        for k in ("W", "a", "b"):
            getattr(m, k).copy_(torch.tensor(z[k], dtype=getattr(m, k).dtype))
    return Q.chain_of(m, S["beta_paper"])


def row_list():
    rows = []
    for s in SEEDS:
        for shape in ("m7_h196", "m7_h784", "m7_h49", "m14_h784", "m14_h196"):
            arms = ["paper", "rbm_y0p25", "rbm_y1", "rbm_y4"] + (["rbm_1t"] if shape in ONE_TEMP_SHAPES else [])
            for arm in arms:
                rows.append(f"job --shape {shape} --arm {arm} --seed {s}")
    return rows


def cmd_rows(a):
    (ROOT / "rows.txt").write_text("\n".join(row_list()) + "\n"); print(len(row_list()), "rows")


def cmd_coord(a):
    st = dict(agent="clln_edges_e4_general_2t", task="clln-e4-general-2t (effort 4, two-temperature RBM grid, CPU only, single-thread lanes niced)",
              proc_pattern="e4_general_2t", updated=utcnow(), using=dict(cpu_cores=a.cores, gpu_procs=0, gpu_note="none"),
              granted_to_peer=dict(cpu_cores=0, gpu_procs=0), requests_to_peer=[], marginal_utility=a.note)
    COORD.write_text(json.dumps(st, indent=1))


def cmd_job(a):
    LA.setup()
    LA.cmd_job(a)


def main(argv=None):
    install()
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("rows").set_defaults(f=cmd_rows)
    sp.add_parser("data").set_defaults(f=lambda a: LA.cmd_data(a)); sp.add_parser("classifier").set_defaults(f=lambda a: LA.cmd_classifier(a))
    p = sp.add_parser("job"); p.add_argument("--shape", required=True); p.add_argument("--arm", required=True); p.add_argument("--seed", type=int, required=True)
    p.add_argument("--tag", default=""); p.add_argument("--steps", type=int, default=None); p.set_defaults(f=cmd_job)
    p = sp.add_parser("coord"); p.add_argument("--cores", type=int, default=0); p.add_argument("--note", default=""); p.set_defaults(f=cmd_coord)
    try:
        import experiments.e4_general_2t_analysis as AN2
        AN2.register(sp)
    except ImportError:
        pass
    a = ap.parse_args(argv); a.f(a)


if __name__ == "__main__":
    main()
