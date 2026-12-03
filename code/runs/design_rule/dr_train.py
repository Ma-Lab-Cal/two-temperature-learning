"""Task e4-design-rule: one training row of a circuit machine at a design (c, y) and a fixed rate.

The row is the heat-control row (htc_train.HRow over pred_train.Row over e4_general_2t.Run, the landed circuit trainer, PCD-1 product rule,
minibatch 64, clip) at a constant rate multiplier m (htc_ctrl.Fixed), with the comparator noise of each layer set by the design:
    beta_h = c * 0.1 * y,  beta_v = c * 0.1 / y        (c: loop-gain scale at fixed temperature ratio; y: split at fixed product beta_h beta_v / c^2)
so the temperature ratio read from the conductance gains is tau = y sqrt(r) and the loop-gain product scales as c.  c = 1, y = 1 is the landed circuit.
Readings: htc_train's (held-out and training reconstruction log-likelihood per spin, features, onsets from the 25-update tracker of the effective
couplings, flips), plus the heavy checkpoint (entropy production sigma_lin, ordered energy, basis-free count) at a dense early grid.
Usage: python dr_train.py --machine E1 --c 1 --y 1 --m 300 --seed 0 --steps 3000 --out ROOT
"""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
os.environ.setdefault("HTC_MACHINES", "dr_machines.json")
import htc_train as HT  # noqa: E402
import htc_ctrl as HC  # noqa: E402
import dr_patch as DP  # noqa: E402
from experiments import e4_layer_asymmetry as LA  # noqa: E402
from experiments import pred_train as BT  # noqa: E402

BETA = 0.1
CHK_EARLY = (0, 25, 50, 100, 150, 200, 300, 400, 600, 800, 1000, 1500, 2000, 3000, 4000, 5000, 6000, 8000)


LL_AT = (100, 200, 300, 500, 700, 1000, 1500, 2000, 3000, 4000, 5000, 6000, 8000)


class DRow(HT.HRow):
    """HRow plus held-out readings at LL_AT updates (log-likelihood, features, top effective couplings, cumulative flips) inside one row."""
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._n = 0; self.marks = {}

    def update(self):
        super().update()
        self._n += 1
        if self._n in LL_AT and self._n <= self.steps:
            ll, err = self.recon_ll(self.Xho); Ws = -__import__("numpy").sort(-__import__("numpy").array(self.read_weff()))
            self.marks[self._n] = dict(ll_ho=ll, err_ho=err, n_feat=int((Ws >= HT.W_ON).sum()), weff=Ws[:4].tolist(), flips=self.flips_total + float(sum(self.win["fv"]) * 0))

    def checkpoint(self, step):
        """On a CUDA row the heavy (chain) checkpoint has no CUDA path: skipped, the row keeps the rate/ll/features/flips readings only."""
        if str(self.device).startswith("cuda"):
            return dict(weff_u1=float("nan"), sig_sigma_per_spin=float("nan"))
        return super().checkpoint(step)

    def finish(self, wall):
        super().finish(wall)
        d = json.load(open(self.dir / "htc.json")); d["marks"] = self.marks
        json.dump(d, open(self.dir / "htc.json", "w"))


def untrained_top_weff(name, mach, seed, machines):
    """The loop amplitude w_eff of the leading singular pair of the machine's own untrained couplings at the landed noise (beta 0.1 both layers):
    the one number the gain rule reads off the hardware (the random-coupling edge of Eq. onset: w_eff = 1 is the onset of a random mode)."""
    import numpy as np
    DP.install(BETA, BETA)
    S = LA.run_setting(mach["dataset"], mach["n_h"], 1000)
    mod = DP.make_rkm(mach["n_v"], mach["n_h"], seed, "cpu", S)
    W = mod.W.detach().double().numpy(); U = np.linalg.svd(W, full_matrices=False)[0][:, :1]
    return float(DP.effective_coupling(mod, torch.tensor(U), 1, False, BETA)[0])


def tag_of(machine, c, y, m, steps):
    return f"{machine}_c{c:g}_y{y:.4g}_m{m:g}_T{steps}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", required=True); ap.add_argument("--c", default="1"); ap.add_argument("--y", default="1"); ap.add_argument("--wt", type=float, default=0.95); ap.add_argument("--arm", default="")
    ap.add_argument("--m", type=float, default=300.0); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--device", default="cpu"); ap.add_argument("--chk", default="")
    a = ap.parse_args()
    torch.set_num_threads(1)
    machines = HT.load_machines(); HT.install(machines)
    mach = machines[a.machine]; r_ratio = mach["n_h"] / mach["n_v"]
    w_edge1 = None
    if a.c == "auto" or a.y == "eq":
        w_edge1 = untrained_top_weff(a.machine, mach, a.seed, machines)
    c = (a.wt / w_edge1) ** 2 if a.c == "auto" else float(a.c)
    y = r_ratio ** -0.5 if a.y == "eq" else float(a.y)
    a.c, a.y = c, y
    DP.install(BETA * a.c * a.y, BETA * a.c / a.y)
    if a.device.startswith("cuda"):          # the heavy chain checkpoint has no CUDA path: the row keeps the ll / feature / flip readings only
        BT.Row.checkpoint = lambda self, step: dict(weff_u1=float("nan"), sig_sigma_per_spin=float("nan"))
    HT.CHK = tuple(int(x) for x in a.chk.split(",")) if a.chk else CHK_EARLY
    S = LA.run_setting(mach["dataset"], mach["n_h"], a.steps)
    rates = {mach["dataset"]: {mach["arm"]: BT.RATE}}
    ctrl = HC.make("fixed", m=a.m)
    tag = tag_of(a.machine, a.c, a.y, a.m, a.steps) + ("_auto" if w_edge1 else "")
    row = DRow(mach["dataset"], mach["arm"], mach["n_h"], a.seed, a.device, S, rates, steps=a.steps, tag=tag[:80], every=25, ctrl=ctrl, ctag=tag)
    row.machine_name = a.machine
    row.config["design"] = dict(arm=a.arm, c=a.c, y=a.y, m=a.m, auto=bool(w_edge1), w_edge1=w_edge1, wt=a.wt, beta_h=BETA * a.c * a.y, beta_v=BETA * a.c / a.y, tau=a.y * (mach["n_h"] / mach["n_v"]) ** 0.5)
    LA.jdump(row.config, row.dir / "config.json")
    if (row.dir / "htc.json").exists():
        print("exists", row.id); return
    row.train()
    print("done", row.id, flush=True)


if __name__ == "__main__":
    main()
