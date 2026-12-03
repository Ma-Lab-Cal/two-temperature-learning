"""Task e4-heat-control: one training row of a machine under a rate controller, at a fixed update budget.

The machine and its update rule are the landed ones, unchanged: the held-out rounds' driver pred_train.Row (the general two-temperature row
e4_general_2t.Run: PCD-1, minibatch 64, the product rule 0.5 rate [<v h>_data - <v h>_free], the clip), with these differences only:
  data     training split of htc_data (held-out split kept apart)
  rate     rate(t) = BASE_RATE * ctrl.mult(t): the controller of htc_ctrl
  records  every WIN updates: the flip fractions of the free chain (visible, hidden) and the rate multiplier used; every TRACK updates: the
           effective couplings of the top singular pairs (cheap: one SVD); at CHK updates the full chi / heat checkpoint of the landed
           driver (entropy production, ordered energy, basis-free count; only read after the run, never by the controller)
  final    held-out and training reconstruction log-likelihood per spin, ridge probe accuracy, features counted, onsets, total flips
Usage: python htc_train.py --machine NAME --arm ARM --seed K [--steps T] [--device cpu|cuda] [--out DIR]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from experiments import pred_train as BT  # noqa: E402
from experiments import e4_rkm_collapse as C  # noqa: E402
from experiments import e4_layer_asymmetry as LA  # noqa: E402
import htc_ctrl as HC  # noqa: E402
import htc_data as HD  # noqa: E402
from clln_edges import rkm  # noqa: E402

DATA = Path(os.environ.get("HTC_DATA", HERE.parents[1] / "data"))
MACH_FILE = os.environ.get("HTC_MACHINES", "htc_machines.json")
WIN = int(os.environ.get("HTC_WIN", "25"))
TRACK = int(os.environ.get("HTC_TRACK", "25"))
W_ON = 1.10
K_TRACK = 8
CHK = (0, 100, 200, 400, 700, 1000, 1500, 2000, 3000, 4000, 5000, 6000, 8000, 10000, 12000, 16000, 20000)


def load_machines():
    return json.load(open(HERE / MACH_FILE))


def install(machines):
    BT.EXP = os.environ.get("HTC_EXP", "e4_heat_control")
    BT.MACHINES = machines
    BT.install()

    def build_dataset(name):
        z = np.load(DATA / f"{name}.npz")
        return dict(spins=z["spins"], indices=z["indices"], labels=z["labels"])
    C.build_dataset = build_dataset
    for name, m in machines.items():
        ds = m["dataset"]
        C.DATASETS[ds] = dict(kind="fashion", pool=1, n_v=HD.spec(ds)["n_v"])
        if m["arm"] != "paper":
            C.ARMS[m["arm"]] = dict(model="rbm_t", rule="local", tshift=m["y"], law=m["law"])
        LA.SHAPES[m["shape"]] = (ds, m["n_h"])


class HRow(BT.Row):
    def __init__(self, *a, ctrl=None, ctag="", **kw):
        super().__init__(*a, **kw)
        self.ctrl = ctrl; self.ctag = ctag
        self.base_rate = self.rate
        self.half_v = self.half if not self.is_rbm else 1.0
        z = np.load(DATA / f"{self.dataset}_ho.npz")
        self.Xho = torch.tensor(z["spins"] * (1.0 if self.is_rbm else self.half), device=self.device, dtype=self.X.dtype)
        self.ho_labels = z["labels"]
        self.tr_labels = np.load(DATA / f"{self.dataset}.npz")["labels"]
        self.win = dict(F=[], fv=[], fh=[]); self.flips_total = 0.0
        self.series = dict(step=[], F=[], fv=[], fh=[], mult=[], rate=[])
        self.track = dict(step=[], weff=[])
        self.heat = []
        self.y_split = None
        self.Xp = self.X[:512].clone(); self.genp = torch.Generator(device=self.device).manual_seed(4242 + self.seed)
        self.series["R"] = []

    # ---- flips of the persistent chain --------------------------------------------------------------------------------
    def update(self):
        xo = self.x_free; yo = self.y_free
        super().update()
        fv = float((torch.sign(self.x_free) != torch.sign(xo)).double().mean())
        fh = float((torch.sign(self.y_free) != torch.sign(yo)).double().mean()) if yo is not None else float("nan")
        self.win["fv"].append(fv); self.win["fh"].append(fh)

    def close_window(self, t, m_used):
        fv = float(np.nanmean(self.win["fv"])); fh = float(np.nanmean(self.win["fh"]))
        F = (self.n_v * fv + self.nh * fh) / (self.n_v + self.nh)
        self.win = dict(F=[], fv=[], fh=[])
        self.flips_total += F * (self.n_v + self.nh) * WIN
        self.series["step"].append(t); self.series["F"].append(F); self.series["fv"].append(fv); self.series["fh"].append(fh)
        return F

    def recon_flips(self):
        """R: the flip fraction of the visible comparators in one clamped sweep v -> h -> v' on a fixed probe batch (counter reading)."""
        with torch.no_grad():
            xn, _ = self.model.gibbs(self.Xp, 1, self.genp)
        return float((torch.sign(xn) != torch.sign(self.Xp)).double().mean())

    def read_weff(self):
        W = self.model.W.detach().double().cpu().numpy()
        U = np.linalg.svd(W, full_matrices=False)[0][:, :K_TRACK]
        return C.effective_coupling(self.model, U, K_TRACK, self.is_rbm, self.setting["beta_paper"])

    # ---- the final readings ---------------------------------------------------------------------------------------------
    def p_plus_v(self, y):
        m = self.model
        if isinstance(m, rkm.ProbitRBM):
            return m.phi(m.field_v(y).double()).clamp(1e-9, 1 - 1e-9)
        z = m.relax_x(y).double()
        sig = m.sigma_t(self.nh, "v")
        return (0.5 * (1.0 + torch.erf(z / (sig * math.sqrt(2.0))))).clamp(1e-9, 1 - 1e-9)

    def recon_ll(self, X, n_samples=4, seed=777):
        """Mean over images and spins of log p(x_i | y), y drawn from the machine's own data-phase hidden conditional: nats per spin."""
        m = self.model; gen = torch.Generator(device=self.device).manual_seed(seed); tot = 0.0; err = 0.0
        with torch.no_grad():
            for _ in range(n_samples):
                y = m.sample_h(X, gen) if isinstance(m, rkm.ProbitRBM) else m.data_hidden(X, gen)
                p = self.p_plus_v(y); pos = (X > 0).to(p.dtype)
                tot += float((pos * torch.log(p) + (1 - pos) * torch.log(1 - p)).mean())
                err += float(((p > 0.5).to(p.dtype) != pos).double().mean())
        return tot / n_samples, err / n_samples

    def hidden_mean(self, X):
        m = self.model
        with torch.no_grad():
            if isinstance(m, rkm.ProbitRBM):
                return m.mean_h(X).double().cpu().numpy()
            z = m.relax_y(X).double().cpu().numpy()
            return z / (z.std() + 1e-12)

    def probe(self):
        A = self.hidden_mean(self.X); B = self.hidden_mean(self.Xho)
        mu = A.mean(0); A = A - mu; B = B - mu
        Y = np.eye(10)[self.tr_labels]
        lam = 1.0 * A.shape[0] * 1e-2
        if A.shape[1] <= A.shape[0]:
            Wd = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ (Y - Y.mean(0)))
        else:
            Wd = A.T @ np.linalg.solve(A @ A.T + lam * np.eye(A.shape[0]), Y - Y.mean(0))
        pred = (B @ Wd).argmax(1)
        return float((pred == self.ho_labels).mean())

    # ---- the run ----------------------------------------------------------------------------------------------------------
    def train(self):
        self._fdr_pending = False
        T = self.steps; ctrl = self.ctrl; t0 = time.time(); self.t0 = t0
        LA.log(self.dir, f"start {self.id} ctrl {self.ctag} T {T} base rate {self.base_rate:.4g}")
        chk = [s for s in CHK if s < T] + [T]
        self.rec = dict(chk=[])
        w = self.read_weff(); self.track["step"].append(0); self.track["weff"].append(w)
        r0 = super(BT.Row, self).checkpoint(0) if False else BT.Row.checkpoint(self, 0)
        self.rec["chk"].append(self.slim(r0, 0))
        m_used = ctrl.mult(0, T)
        for step in range(1, T + 1):
            m_used = ctrl.mult(step - 1, T)
            self.rate = self.base_rate * m_used
            self.update()
            if step % WIN == 0:
                F = self.close_window(step, m_used)
                R = self.recon_flips()
                self.series["mult"].append(m_used); self.series["rate"].append(self.rate); self.series["R"].append(R)
                ctrl.observe(step, F, m_used, WIN, R)
            if step % TRACK == 0:
                self.track["step"].append(step); self.track["weff"].append(self.read_weff())
            if step in chk:
                self._dense = False; self._closed = False; self._stop = False
                r = BT.Row.checkpoint(self, step); self.rec["chk"].append(self.slim(r, step))
                LA.log(self.dir, f"step {step} m {m_used:.3g} weff {r['weff_u1']:.3f} sigma {r.get('sig_sigma_per_spin', float('nan')):.4g} bf {r.get('bf_count')} "
                                 f"e_tot {r.get('e_tot', float('nan')):.3f} {time.time() - t0:.0f}s")
        self.finish(time.time() - t0)

    @staticmethod
    def slim(r, step):
        keys = ("weff_u1", "weff_u2", "weff_u3", "sig_sigma_per_spin", "sig_sigma_lin", "sig_dE_h", "bf_count", "bf_sv1", "bf_sv2", "bf_sv3", "e_tot",
                "flips_per_sweep", "chiabs_u1", "f_exact")
        return dict(step=step, **{k: (float(r[k]) if k in r and r[k] is not None else None) for k in keys})

    def onsets(self):
        st = np.array(self.track["step"]); Wf = np.array(self.track["weff"])
        Ws = -np.sort(-Wf, axis=1)
        out = []
        for b in range(4):
            ok = Ws[:, b] >= W_ON; idx = None
            for i in range(len(ok) - 2):
                if ok[i:i + 3].all():
                    idx = i; break
            out.append(None if idx is None else int(st[idx]))
        return out

    def finish(self, wall):
        T = self.steps
        ll_ho, err_ho = self.recon_ll(self.Xho); ll_tr, err_tr = self.recon_ll(self.X[:1000])
        probe = self.probe()
        Ws = -np.sort(-np.array(self.track["weff"][-1]))
        res = dict(id=self.id, machine=getattr(self, "machine_name", None), ctrl=self.ctag, seed=self.seed, steps=T, n_v=self.n_v, n_h=self.nh,
                   ll_heldout=ll_ho, err_heldout=err_ho, ll_train=ll_tr, err_train=err_tr, probe_acc=probe,
                   n_feat=int((Ws >= W_ON).sum()), weff_final=Ws[:5].tolist(), onsets=self.onsets(), flips_total=self.flips_total,
                   rate_integral=float(np.sum(self.series["mult"]) * WIN), wall_s=wall, ctrl_state=dict(n_events=len(getattr(self.ctrl, "events", []) or []), events_clock=getattr(self.ctrl, "events", None), 
                       events=getattr(self.ctrl, "event_starts", None), nu=getattr(self.ctrl, "nu", None), sig=getattr(self.ctrl, "sig", None), n_crash=getattr(self.ctrl, "n_crash", getattr(self.ctrl, "n_cut", None)), n_anneal=getattr(self.ctrl, "n_anneal", None)))
        z = np.load(DATA / f"{self.dataset}.npz")
        out = dict(result=res, series=self.series, track=self.track, chk=self.rec["chk"])
        json.dump(out, open(self.dir / "htc.json", "w"))
        LA.log(self.dir, f"done {self.id} ll_ho {ll_ho:.4f} err {err_ho:.4f} probe {probe:.3f} n_feat {res['n_feat']} onsets {res['onsets']} flips {self.flips_total:.3g} {wall:.0f}s")


def make_row(name, arm_ctrl, params, seed, steps, device, machines, outroot=None):
    m = machines[name]
    S = LA.run_setting(m["dataset"], m["n_h"], steps)
    rates = {m["dataset"]: {m["arm"]: BT.RATE}}
    ctrl = HC.make(arm_ctrl, **params)
    tag = f"{name}_{arm_ctrl}_T{steps}" + ("".join(f"_{k}{v}" for k, v in sorted(params.items())) if params else "")
    row = HRow(m["dataset"], m["arm"], m["n_h"], seed, device, S, rates, steps=steps, tag=tag[:80], every=25, ctrl=ctrl, ctag=tag)
    row.machine_name = name
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", required=True); ap.add_argument("--ctrl", required=True); ap.add_argument("--params", default="{}")
    ap.add_argument("--seed", type=int, required=True); ap.add_argument("--steps", type=int, default=8000); ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    torch.set_num_threads(1)
    machines = load_machines(); install(machines)
    row = make_row(a.machine, a.ctrl, json.loads(a.params), a.seed, a.steps, a.device, machines)
    if (row.dir / "htc.json").exists():
        print("exists", row.id); return
    row.train()
    print("done", row.id, flush=True)


if __name__ == "__main__":
    main()
