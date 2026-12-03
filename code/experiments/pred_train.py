"""Task e4-held-out-predict: one training row of a held-out machine with the landed general two-temperature trainer, unchanged.

The row is experiments/e4_general_2t.Run (branch scout/clln-e4-general-2t: the layer-asymmetry, mnist-law, non-equilibrium, disorder, Bachtis and
collapse rows under it): the PCD-1 product rule with minibatch 64, the clip, the recording chain at every chi checkpoint (128 chains from data
rows, 300 sweeps, 75 discarded; rkm_noneq.run_chain) with the entropy production, heat, ordered energies, frozen fractions and both layers'
connected susceptibilities along the top singular pairs. What this driver sets:
  data     the held-out sets of pred_data (mnist10, mnist20, fashion14) registered as collapse-scout datasets
  machine  arm p<y>: rkm.ProbitRBM with set_betas(0.1 y, 0.1 / y) (the general grid's parametrization, tau = y sqrt(r), V_h = 0.1 y, V_v = 0.1 / y);
           arm l<y>: the same machine with the logistic law of the same linear response (P(+1) = sigmoid(2 sqrt(2/pi) u) where the probit has
           Phi(u); its chain is rkm_noneq.LogisticChain at the unit-slope inverse temperatures sqrt(2/pi) g_l); arm paper: the circuit (rkm.TwinRKM)
  rate     the dense first-transition protocol's rate, 0.1 x the collapse scout's sized rate (1.275e-6)
  cadence  chi every 10 updates until the top direction's w_eff reaches 0.90, then at every update; the row stops once e_tot >= 0.30 and the
           update is at least 1.6 x the update of the visible connected maximum (hard cap --steps)
Extra columns (no random number drawn): the fourth moments of the top singular vectors (kurt_v1, kurt_h1) and u1's overlap with the a-priori
visible pattern (align_xi).
Usage: python experiments/pred_train.py --machine NAME --seed K [--steps 8000]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clln_edges import rkm  # noqa: E402
from clln_edges import rkm_noneq as Q  # noqa: E402
from clln_edges.paths import results_dir  # noqa: E402
from experiments import e4_general_2t as G  # noqa: E402
from experiments import e4_layer_asymmetry as LA  # noqa: E402
from experiments import e4_rkm_collapse as C  # noqa: E402
from experiments import e4_rkm_mnist_law as ML  # noqa: E402
from experiments import pred_data as BD  # noqa: E402

EXP = "e4_blind_predict"
RATE = 1.2750000000000002e-05 * 0.1
W_ON = 0.90
E_STOP = 0.30
# amendment 1 (2026-11-26T12:40Z, before the rows it governs finished; no prediction or reader changed): on many held-out machines the first
# feature's ordered energy plateaus below 0.30, so the declared stop never fires. The row now stops once the visible connected maximum is
# behind it by 1.6 x its update, the first-transition window has closed (chi below half its running maximum) and e_tot has reached 0.2
# (the k_e reading), or, if e_tot has not reached 0.2, once the update is past 3 x the peak update and e_tot rose by less than 0.005 over the
# last 500 updates (k_e then undefined, as declared). After the window has closed and the update is past 1.5 x the peak update the chi cadence
# returns to every 10 updates (no declared reading uses those checkpoints except the first one with e_tot >= 0.2).
AMEND1 = True
MACHINES = json.load(open(Path(__file__).resolve().parent / "pred_machines.json"))


class LogisticRBM(rkm.ProbitRBM):
    """rkm.ProbitRBM with the logistic law of the same linear response: <s | u> = tanh(sqrt(2/pi) u) instead of erf(u / sqrt 2)."""
    K = math.sqrt(2 / math.pi)

    def phi(self, u):
        return torch.sigmoid(2.0 * self.K * u)

    def mean_h(self, x):
        return torch.tanh(self.K * self.field_h(x))

    def mean_v(self, y):
        return torch.tanh(self.K * self.field_v(y))


_chain_of = Q.chain_of


def chain_of(model, beta_paper=0.1):
    if isinstance(model, LogisticRBM):
        return Q.LogisticChain(model.W, model.a, model.b, beta_h=LogisticRBM.K * model.g_h, beta_v=LogisticRBM.K * model.g_v)
    return _chain_of(model, beta_paper)


def install():
    G.ROOT = results_dir(EXP)
    G.COORD = Path("/dev/null")
    G.install()
    Q.chain_of = chain_of
    _bd = C.build_dataset

    def build_dataset(name):
        if name in BD.SPECS:
            return BD.build(name)
        return _bd(name)
    C.build_dataset = build_dataset
    for name, spec in BD.SPECS.items():
        C.DATASETS[name] = dict(kind=spec["kind"], pool=spec["pool"], n_v=spec["n_v"])
    for name, m in MACHINES.items():
        if m["arm"] != "paper":
            C.ARMS[m["arm"]] = dict(model="rbm_t", rule="local", tshift=m["y"], law=m["law"])
        LA.SHAPES[m["shape"]] = (m["dataset"], m["n_h"])


class Row(G.Run):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        if self.spec.get("law") == "logistic":
            self.model.__class__ = LogisticRBM
        xi, u = BD.visible_pattern(self.D["spins"]); self.u_xi = u
        self._dense = False; self._vmax = (-1.0, 0); self._stop = False; self._closed = False; self._e02 = False; self._ehist = []
        self.config["blind_predict"] = dict(law=self.spec.get("law", "probit" if self.arm != "paper" else "probit (circuit)"), rate=self.rate, w_on=W_ON, e_stop=E_STOP,
                                            model_class=type(self.model).__name__)
        LA.jdump(self.config, self.dir / "config.json")

    def chi_due(self, step):
        late = AMEND1 and self._closed and step > 1.5 * self._vmax[1]
        return step == 0 or step == self.steps or (self._dense and not late) or step % 10 == 0

    def chi_and_tau(self, U, k, V=None):
        out = super().chi_and_tau(U, k, V)
        u1 = U[:, 0] * math.sqrt(U.shape[0]); v1 = V[:, 0] * math.sqrt(V.shape[0])
        self._extra.update(kurt_v1=float((u1 ** 4).mean()), kurt_h1=float((v1 ** 4).mean()), align_xi=float(abs(U[:, 0] @ self.u_xi)))
        return out

    def checkpoint(self, step):
        r = super().checkpoint(step)
        if "chiabs_u1" in r:
            if not self._dense and r["weff_u1"] >= W_ON:
                self._dense = True
            cv = r["chiabs_u1"] * self.n_v
            if cv > self._vmax[0]:
                self._vmax = (cv, step)
            if self._dense and r.get("e_tot", 0) >= E_STOP and step >= 1.6 * self._vmax[1]:
                self._stop = True
            if AMEND1:
                e = r.get("e_tot", 0.0); self._ehist.append((step, e)); self._e02 = self._e02 or e >= 0.2
                if self._vmax[0] > 0 and cv < 0.5 * self._vmax[0] and self._vmax[0] > 3 * 0.4:
                    self._closed = True
                past = step >= 1.6 * self._vmax[1] and self._closed
                if past and self._e02:
                    self._stop = True
                old = [ee for ss, ee in self._ehist if ss <= step - 500]
                if past and not self._e02 and step >= 3 * self._vmax[1] and old and e - old[-1] < 0.005:
                    self._stop = True
        return r

    def train(self):
        self._fdr_pending = False
        self.t0 = time.time()
        LA.log(self.dir, f"start {self.id} rate {self.rate:.4g} cap {self.steps} arm {self.arm} model {type(self.model).__name__}")
        self.snap(0)
        r = self.checkpoint(0)
        LA.log(self.dir, f"step 0 weff1 {r['weff_u1']:.3g} sigma {r.get('sig_sigma_per_spin', float('nan')):.4g} t_rec {r.get('t_rec', float('nan')):.2f}s")
        step = 0
        for step in range(1, self.steps + 1):
            self.update()
            if step % self.every == 0 or self.chi_due(step):
                r = self.checkpoint(step)
                if step % 100 == 0:
                    LA.log(self.dir, f"step {step} weff {r['weff_u1']:.4f} chi_v {r.get('chiabs_u1', float('nan')) * self.n_v:.3f} e_tot {r.get('e_tot', float('nan')):.3f} "
                                     f"sigma {r.get('sig_sigma_per_spin', float('nan')):.4g} dense {self._dense} {time.time() - self.t0:.0f}s")
                    self.save()
                if self._stop:
                    break
        self.snap(step)
        self.save()
        LA.log(self.dir, f"done {self.id} at step {step} stop {self._stop} {time.time() - self.t0:.0f}s")


def make_row(name, seed, steps):
    m = MACHINES[name]
    S = LA.run_setting(m["dataset"], m["n_h"], steps)
    rates = {m["dataset"]: {m["arm"]: RATE}}
    return Row(m["dataset"], m["arm"], m["n_h"], seed, "cpu", S, rates, steps=steps, tag="bp", every=25)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--machine", required=True); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, default=8000); ap.add_argument("--init-only", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(1)
    install()
    row = make_row(a.machine, a.seed, a.steps)
    if a.init_only:
        return row
    if (row.dir / "log.txt").exists() and "done " in open(row.dir / "log.txt").read():
        print("exists", row.id); return
    row.train()
    print("done", row.id, flush=True)


if __name__ == "__main__":
    main()
