"""Task e4-cascade: one long training row of a cascade machine, by the held-out rounds' driver (pred_train.Row: the landed general
two-temperature row experiments/e4_general_2t.Run, its update rule, recording chain and readings unchanged) with a cascade protocol:
  cadence  a chi checkpoint (128 chains from data rows, 300 sweeps, 75 discarded) every CHI_EVERY updates for the whole row
  stop     at the cap --steps only (no first-transition stop)
  records  W, a, b every --snap-every updates (snaps/W_<step>.npz), for the unit-level checks of the learning flow
Machines: e4c_machines.json (keys as pred_machines.json). Data: ../../data/<name>.npz built by e4c_data.build.
Usage: python experiments/e4c_train.py --machine NAME --seed K --steps N [--device cpu|cuda] [--chi-every 20] [--snap-every 250]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import pred_train as BT  # noqa: E402
from experiments import e4_rkm_collapse as C  # noqa: E402
from experiments import e4_layer_asymmetry as LA  # noqa: E402
from experiments import e4c_data as CD  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("E4C_DATA", HERE.parents[1] / "data"))
MACHINES = json.load(open(HERE / os.environ.get("E4C_MACHINES", "e4c_machines.json")))


def install():
    BT.EXP = os.environ.get("E4C_EXP", "e4_cascade")
    BT.MACHINES = MACHINES
    BT.install()
    _bd = C.build_dataset

    def build_dataset(name):
        if name in CD.SPECS:
            z = np.load(DATA / f"{name}.npz")
            return dict(spins=z["spins"], indices=z["indices"], labels=z["labels"])
        return _bd(name)
    C.build_dataset = build_dataset
    for name, spec in CD.SPECS.items():
        C.DATASETS[name] = dict(kind="fashion" if "fashion" in name else "digits", pool=1, n_v=spec["n_v"])
    for name, m in MACHINES.items():
        if m["arm"] != "paper":
            C.ARMS[m["arm"]] = dict(model="rbm_t", rule="local", tshift=m["y"], law=m["law"])
        LA.SHAPES[m["shape"]] = (m["dataset"], m["n_h"])


class CRow(BT.Row):
    CHI_EVERY = 20
    SNAP_EVERY = 250

    def chi_due(self, step):
        return step == 0 or step == self.steps or step % self.CHI_EVERY == 0

    def checkpoint(self, step):
        r = super().checkpoint(step)
        self._stop = False
        return r

    def update(self):
        super().update()
        self._ct = getattr(self, "_ct", 0) + 1
        if self.SNAP_EVERY and self._ct % self.SNAP_EVERY == 0:
            self.snap(self._ct)


def make_row(name, seed, steps, device):
    m = MACHINES[name]
    S = LA.run_setting(m["dataset"], m["n_h"], steps)
    rates = {m["dataset"]: {m["arm"]: BT.RATE * m.get("rate_factor", 1.0)}}
    return CRow(m["dataset"], m["arm"], m["n_h"], seed, device, S, rates, steps=steps, tag=m.get("tag", "c"), every=25)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--machine", required=True); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, default=12000); ap.add_argument("--device", default="cpu")
    ap.add_argument("--chi-every", type=int, default=20); ap.add_argument("--snap-every", type=int, default=250); ap.add_argument("--init-only", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(1)
    CRow.CHI_EVERY = a.chi_every; CRow.SNAP_EVERY = a.snap_every
    install()
    row = make_row(a.machine, a.seed, a.steps, a.device)
    if a.init_only:
        return row
    if (row.dir / "log.txt").exists() and "done " in open(row.dir / "log.txt").read():
        print("exists", row.id); return
    row.config["cascade"] = dict(chi_every=a.chi_every, snap_every=a.snap_every, cap=a.steps, device=a.device, machine=a.machine)
    LA.jdump(row.config, row.dir / "config.json")
    row.train()
    print("done", row.id, flush=True)


if __name__ == "__main__":
    main()
