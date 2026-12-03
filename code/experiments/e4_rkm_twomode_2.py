"""Task clln-e4-rkm-twomode-2: the detector's latency per onset spacing and the staircase (2026-10-28: "keep progressing on all 3"; Part AZ's
ranked follow-ups 1, 4 and 2, docs/E4_PHASE.md). Part AZ found that on binarized Fashion-MNIST 14x14 the circuit at (196, 784) under the published rule
with the mean kept orders the data mean and the first two covariance modes in succession (1000, 2600, 7000 to 7900 updates at the 0.1x rate) and that the
heat falls in a step at each direction's gain crossing, but the second direction, 0.4 decades after the first, starts its fall on the first's plateau and
the whole-row segmentation reads one fall, while the time-mean count lags the kink by 0.1 to 0.2 decades.

Part 1  the spacing: the same (196, 784) mean-kept row at 0.03x the collapse scout's rate (three seeds; the chi series and the heat dense through every
        rise; the budget sized by a pilot so that the third direction orders), the step reader per direction, the direction table and the detector's firing
        (Part AH's z3 and z3f3 rules) per direction, against Part AZ's 0.1x rows.
Part 2  the staircase: binarized Fashion-MNIST 28x28 at (784, 196) with the mean kept (the spectrum 145, 71, 27, 22 against the flat bound 10.3) at a slower
        rate (the rate chosen by a 0.1x pilot under a declared rule), two seeds; the basis-free time-mean count and the HOP-RESOLVED count side by side; the
        heat's steps against each direction's gain crossing; the coefficient per step against the uniform-mode prediction with the measured bulk variances.
Part 3  the per-node coefficient (Part AF rule i) on Part AZ's three (196, 784) mean-kept rows from their replayed node states at the three onsets and the end.

The hop-resolved count (this scout): the recording chain also projects every sweep on FIXED data directions (the data mean direction and the top five
covariance modes on the visible layer; their images W^T u, normalized, on the hidden layer) and on W's eight tracked pairs; per direction and checkpoint
the well statistics of Part AQ (the mean absolute per-sweep amplitude per spin mabs, the connected chiabs, the occupancy, the hops per chain, the fraction
of sweeps outside the band |m| < 0.15) are recorded, and a direction is hop-ordered when e_hop = mabs_v mabs_h (per spin) exceeds E_ON 0.02; the count is the
number of such directions, a change held three checkpoints (the analysis). The basis-free time-mean count (Part AL) is recorded beside, unchanged.

Every parameter is trained by the published one-sided contrastive rule and nothing else (W, a, b at one rate; the biases under Part Z's separate 0.02 S
clip, which no bias reached in Part AZ). Commands (results under results/e4_rkm_twomode_2/): data, bench, declare, amend, rows, run, queue, part3,
analyze, figures, coord, status.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import erfinv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clln_edges import rkm  # noqa: E402
from clln_edges import rkm_noneq as Q  # noqa: E402
from clln_edges.paths import results_dir  # noqa: E402
from experiments import e4_rkm as base  # noqa: E402
from experiments import e4_rkm_bachtis as B  # noqa: E402
from experiments import e4_rkm_collapse as C  # noqa: E402
from experiments import e4_rkm_disorder as Dz  # noqa: E402
from experiments import e4_rkm_mnist_law as ML  # noqa: E402
from experiments import e4_rkm_mnist_law_2 as ML2  # noqa: E402
from experiments import e4_rkm_mnist_law_3 as ML3  # noqa: E402
from experiments import e4_rkm_noneq as NQ  # noqa: E402
from experiments import e4_rkm_twomode as TM  # noqa: E402

EXP = "e4_rkm_twomode_2"
ROOT = results_dir(EXP)
LANDED = results_dir("e4_rkm_twomode")
COORD = Path("coord/clln_edges_rkm_twomode_2_agent.json")
utcnow, jdump, jload, log = base.utcnow, base.jdump, base.jload, base.log
E_ON = TM.E_ON                           # 0.02, the count threshold (Part AL)
BAND = 0.15                              # the critical band on the per-spin amplitude (Part AZ's hop readings)
N_DATA_DIRS = 6                          # the data mean direction and the top five covariance modes
RATE_TAGS = {"r003": 0.03, "r01": 0.1}   # the factor against the collapse scout's sized rate (Part AZ ran at 0.1x); a row's tag carries it
SCHEDULES = {"r003": [(3000, 60), (30000, 200), (150000, 1500)],                     # the 0.1x schedule's density per decade at a third of the rate
             "r01": [(1000, 20), (10000, 100), (50000, 500), (150000, 1250)]}         # Part AZ's schedule continued to 150000
PILOT_SCHEDULES = {"r003": [(10000, 250), (40000, 1000)], "r01": [(3000, 100), (30000, 500)]}
_ORIG = {}


def install():
    """Part AZ's machinery (and the scouts' under it) moved to this task's root; the landed data files copied (their sha256 checked)."""
    if _ORIG:
        return
    TM.install()
    _ORIG.update(B_ROOT=B.ROOT, C_ROOT=C.ROOT, C_COORD=C.COORD, Dz_ROOT=Dz.ROOT, NQ_ROOT=NQ.ROOT, ML_ROOT=ML.ROOT, ML_COORD=ML.COORD, ML2_ROOT=ML2.ROOT, ML3_ROOT=ML3.ROOT, ML3_COORD=ML3.COORD,
                 TM_ROOT=TM.ROOT, TM_COORD=TM.COORD)
    B.ROOT = ROOT; C.ROOT = ROOT; C.COORD = COORD; Dz.ROOT = ROOT; NQ.ROOT = ROOT; ML.ROOT = ROOT; ML.COORD = COORD; ML2.ROOT = ROOT; ML3.ROOT = ROOT; ML3.COORD = COORD
    TM.ROOT = ROOT; TM.COORD = COORD


def restore():
    if not _ORIG:
        return
    B.ROOT = _ORIG["B_ROOT"]; C.ROOT = _ORIG["C_ROOT"]; C.COORD = _ORIG["C_COORD"]; Dz.ROOT = _ORIG["Dz_ROOT"]; NQ.ROOT = _ORIG["NQ_ROOT"]
    ML.ROOT = _ORIG["ML_ROOT"]; ML.COORD = _ORIG["ML_COORD"]; ML2.ROOT = _ORIG["ML2_ROOT"]; ML3.ROOT = _ORIG["ML3_ROOT"]; ML3.COORD = _ORIG["ML3_COORD"]
    TM.ROOT = _ORIG["TM_ROOT"]; TM.COORD = _ORIG["TM_COORD"]
    _ORIG.clear()
    TM.restore()


# ---------------------------------------------------------------------------------------------------------------------
# data: the landed sets, copied with their sha256 checked against Part AZ's data report
# ---------------------------------------------------------------------------------------------------------------------
def cmd_data(a):
    rep = jload(LANDED / "data" / "data_report.json"); (ROOT / "data").mkdir(parents=True, exist_ok=True)
    out = {}
    for name in a.sets:
        src = LANDED / "data" / f"{name}.npz"; dst = ROOT / "data" / f"{name}.npz"
        if not src.exists():
            print("landed data missing, rebuilding", name); C.get_data(name)
        else:
            shutil.copy2(src, dst)
        sha = hashlib.sha256(open(dst, "rb").read()).hexdigest()
        row = TM.spectrum_row(name); row["sha256"] = sha; row["sha256_landed"] = rep.get(name, {}).get("sha256"); row["same_as_landed"] = bool(sha == row["sha256_landed"]); row["path"] = str(dst)
        out[name] = row
        print(name, "N_v", row["n_v"], "on", f"{row['frac_on']:.3f}", "2nd-moment", [round(x, 1) for x in row["second_moment_eig_top8"][:5]], "cov", [round(x, 2) for x in row["cov_eig_top8"][:5]],
              "ipr", [round(x, 1) for x in row["cov_ipr_top8"][:5]], "same as landed", row["same_as_landed"])
    out["bound_flat_landed"] = {k: v["v"]["chiabs_peak"] for k, v in jload(LANDED / "data" / "bound.json")["flat"].items()}
    jdump(out, ROOT / "data" / "data_report.json")


# ---------------------------------------------------------------------------------------------------------------------
# the well statistics (Part AQ's `well_stats`, restated here on a (T, B) series in unit-vector units so this driver imports no dressed-round module)
# ---------------------------------------------------------------------------------------------------------------------
def well_stats(Qs, n_layer, band_per_spin=BAND):
    """On a (T, B) series of amplitudes q = u . s (unit vector u): chi = var (pooled), the connected chiabs, mabs and the mean, the occupancy
    |<q>| / <|q|>, the time in the minority well, the hops per chain (a chain is in the well of sign s while |q| > mabs / 2; a hop is a change of the
    well it was last in), the fraction of sweeps outside the band |q| / sqrt(N) < band_per_spin, and the integrated autocorrelation time of q / sqrt(N)."""
    flat = Qs.reshape(-1); mabs = float(np.abs(flat).mean()); mmean = float(flat.mean())
    out = dict(chi=float(flat.var()), chiabs=float((flat ** 2).mean() - mabs ** 2), mabs=mabs, mmean=mmean, q2=float((flat ** 2).mean()),
               occupancy=abs(mmean) / mabs if mabs > 0 else float("nan"), tau=float(rkm.integrated_autocorr(Qs / math.sqrt(n_layer))))
    sgn_major = 1.0 if mmean >= 0 else -1.0
    out["frac_time_minority"] = float((np.sign(Qs) == -sgn_major).mean())
    b = 0.5 * mabs
    well = np.where(Qs > b, 1, np.where(Qs < -b, -1, 0))
    hops = np.zeros(Qs.shape[1]); last = np.zeros(Qs.shape[1])
    for t in range(Qs.shape[0]):
        w = well[t]; inside = w != 0
        hops += (inside & (last != 0) & (w != last)); last = np.where(inside, w, last)
    out["hops_per_chain_per_1000"] = float(hops.mean() / (Qs.shape[0] / 1000.0)); out["frac_chains_hopped"] = float((hops > 0).mean())
    out["frac_outside_band"] = float((np.abs(Qs) / math.sqrt(n_layer) > band_per_spin).mean())
    out["mabs_per_spin"] = mabs / math.sqrt(n_layer); out["chiabs_per_spin2"] = out["chiabs"] / n_layer
    return out


# ---------------------------------------------------------------------------------------------------------------------
# the rows
# ---------------------------------------------------------------------------------------------------------------------
class SpacingRun(TM.TwoModeRun):
    """Part AZ's row (the published rule on W, a, b with the separate bias clip; the recording chain, the per-node record, the basis-free count, the
    companion chain, snapshots at every change of the count) at a declared rate factor, with the recording chain also projected on the fixed data
    directions (the well statistics and the hop-resolved count per checkpoint) and the node-level chain at the declared steps (the measured bulk
    variances and the per-node forms)."""

    def __init__(self, *args, rate_factor, node_at=(), **kw):
        super().__init__(*args, **kw)
        self.rate_factor = float(rate_factor); self.node_at = set(int(s) for s in node_at); self.node_points = {}; self.node_arrays = {}
        D = self.D; mean_dir = D["mean"] / max(np.linalg.norm(D["mean"]), 1e-30)
        self.dirs_data = gram_schmidt(np.concatenate([mean_dir[:, None], D["cov_modes"][:, :N_DATA_DIRS - 1]], 1))   # amendment 1: the covariance modes orthogonalized against the mean direction
        self.config["twomode"].update(rate_factor=self.rate_factor, rate=self.rate, rate_note=f"{self.rate_factor:g}x the collapse scout's sized rate {C.SCOUT_RATES['paper']:.4g} (Part AZ ran at 0.1x)")
        self.config["twomode_2"] = dict(rate_factor=self.rate_factor, chi_schedule=self.setting["chi_schedule"], steps=self.steps, node_at=sorted(self.node_at),
                                        data_directions="the data mean direction and the top five covariance modes orthogonalized against it in order (visible); their images W^T u, orthogonalized in the same order (hidden); projected per sweep by the recording chain (the random stream unchanged); amendment 1",
                                        hop_count=f"n_hop_pw: the number of W's tracked pairs with hop_p = mabs_v mabs_h (per spin, the mean absolute per-sweep amplitude over the chains after the burn-in) above E_ON {E_ON} (the primary hop-resolved count, amendment 1); n_hop_dd the same on the data directions; held 3 checkpoints in the analysis",
                                        well_statistics="Part AQ's: chi, chiabs, mabs, occupancy, time in the minority well, hops per chain per 1000 sweeps (the well band mabs / 2), the fraction of sweeps outside |m| < 0.15, tau")
        jdump(self.config, self.dir / "config.json")

    def chi_and_tau(self, U, k, V=None):
        orig = Q.run_chain; calls = []; self._dd = None; me = self

        def catch(ch, v0, n, gen, **kw):
            if calls:
                return orig(ch, v0, n, gen, **kw)
            calls.append(1)
            Ud = torch.tensor(me.dirs_data, dtype=torch.float64); Vd = torch.tensor(gram_schmidt((ch.W.T @ Ud).numpy()), dtype=torch.float64)   # the hidden images, orthogonalized in the same order
            K0 = kw["dirs_v"].shape[1]
            kw["dirs_v"] = torch.cat([kw["dirs_v"], Ud], 1); kw["dirs_h"] = torch.cat([kw["dirs_h"], Vd], 1)
            rec = orig(ch, v0, n, gen, **kw)
            if rec.v_cmean is not None:
                me._last_vc = rec.v_cmean.numpy(); me._last_hc = rec.h_cmean.numpy()
            burn = n // 4
            me._dd = dict(mv=rec.mv[burn:, :, K0:], mh=rec.mh[burn:, :, K0:], mvW=rec.mv[burn:, :, :K0], mhW=rec.mh[burn:, :, :K0], Vd=Vd.numpy(), K0=K0)
            return rec
        rng_state = self.rng.bit_generator.state
        Q.run_chain = catch
        try:
            out = super().chi_and_tau(U, k, V)
        finally:
            Q.run_chain = orig
        ex = self._extra; dd = self._dd; n_v, n_h = self.n_v, self.nh
        if dd is not None:
            slv = np.exp(-(erfinv(np.clip(self._last_vc, -0.999, 0.999)) ** 2)).mean(0); slh = np.exp(-(erfinv(np.clip(self._last_hc, -0.999, 0.999)) ** 2)).mean(0)
            weff_d = C.effective_coupling(self.model, self.dirs_data, N_DATA_DIRS, False, self.setting["beta_paper"])
            n_hop_dd = 0; n_hop_pw = 0
            for j in range(N_DATA_DIRS):
                sv = well_stats(dd["mv"][:, :, j], n_v); sh = well_stats(dd["mh"][:, :, j], n_h)
                e_hop = sv["mabs_per_spin"] * sh["mabs_per_spin"]; n_hop_dd += int(e_hop > E_ON)
                rv = float((self.dirs_data[:, j] ** 2) @ slv); rh = float((dd["Vd"][:, j] ** 2) @ slh)
                ex.update({f"dd{j}_e_hop": e_hop, f"dd{j}_mabs_v": sv["mabs_per_spin"], f"dd{j}_mabs_h": sh["mabs_per_spin"], f"dd{j}_chi_v": sv["chi"], f"dd{j}_chiabs_v": sv["chiabs"], f"dd{j}_chiabs_h": sh["chiabs"],
                           f"dd{j}_occ_v": sv["occupancy"], f"dd{j}_minority_v": sv["frac_time_minority"], f"dd{j}_hops_v": sv["hops_per_chain_per_1000"], f"dd{j}_hops_h": sh["hops_per_chain_per_1000"],
                           f"dd{j}_out_v": sv["frac_outside_band"], f"dd{j}_tau_v": sv["tau"], f"dd{j}_weff": weff_d[j], f"dd{j}_rhov": rv, f"dd{j}_rhoh": rh, f"dd{j}_gain": weff_d[j] ** 2 * rv * rh})
            for j in range(dd["K0"]):
                sv = well_stats(dd["mvW"][:, :, j], n_v); sh = well_stats(dd["mhW"][:, :, j], n_h)
                e_hop = sv["mabs_per_spin"] * sh["mabs_per_spin"]; n_hop_pw += int(e_hop > E_ON)
                ex.update({f"hop_p{j + 1}": e_hop, f"mabs_pw{j + 1}_v": sv["mabs_per_spin"], f"mabs_pw{j + 1}_h": sh["mabs_per_spin"], f"hops_pw{j + 1}_v": sv["hops_per_chain_per_1000"], f"occ_pw{j + 1}_v": sv["occupancy"],
                           f"out_pw{j + 1}_v": sv["frac_outside_band"]})
            ex.update(n_hop_dd=n_hop_dd, n_hop_pw=n_hop_pw)
        # the node-level chain at the declared steps: the same v0 draw as the recording chain's (the rng state restored and the draw repeated)
        if self._step in self.node_at:
            self.rng.bit_generator.state = rng_state
            Bn = self.setting["chi_chains"]; n = self.setting["chi_sweeps"]; burn = n // 4
            idx = self.rng.choice(self.X.shape[0], Bn, replace=True); v0 = (self.X[idx].double() / self.half)
            ch = self.chain(); gen = torch.Generator().manual_seed(777 + self.seed); t0 = time.time()
            res = ML2.node_chain(ch, v0, n, gen, burn); summ = ML2.node_summary(res, ch, U=U, V=V); summ["t_node"] = time.time() - t0
            summ["identity"] = dict(sigma_lin_raw_diff=summ["sigma_lin_raw"] - ex["sig_sigma_lin"], flips_diff=summ["flips_per_sweep"] - ex["flips_per_sweep"], e_tot_diff=summ["e_tot"] - ex["e_tot"])
            self.node_points[str(self._step)] = summ
            self.node_arrays[self._step] = dict(q_v=(res["v"] ** 2).mean(0), q_h=(res["h"] ** 2).mean(0), var_v=np.maximum(res["av2"] - res["av"] ** 2, 0).mean(0), var_h=np.maximum(res["ah2"] - res["ah"] ** 2, 0).mean(0),
                                                Phi_v=(res["Fmv"] - res["Fv"] * res["mv"]).mean(0), Phi_h=(res["Fmh"] - res["Fh"] * res["mh"]).mean(0), s_v=np.exp(-(erfinv(np.clip(res["v"], -0.999, 0.999)) ** 2)).mean(0),
                                                s_h=np.exp(-(erfinv(np.clip(res["h"], -0.999, 0.999)) ** 2)).mean(0))
            jdump(self.node_points, self.dir / "node_points.json")
        return out

    def save(self):
        super().save()
        if self.node_arrays:
            np.savez_compressed(self.dir / "node_points.npz", **{f"{s}_{k}": v for s, d in self.node_arrays.items() for k, v in d.items()})


def gram_schmidt(M):
    """The columns of M orthonormalized in order (classical Gram-Schmidt with one re-orthogonalization)."""
    M = np.asarray(M, dtype=np.float64).copy(); out = np.zeros_like(M)
    for j in range(M.shape[1]):
        v = M[:, j].copy()
        for _ in range(2):
            for i in range(j):
                v -= (out[:, i] @ v) * out[:, i]
        out[:, j] = v / max(np.linalg.norm(v), 1e-300)
    return out


def rates_for(factor):
    r = float(factor) * C.SCOUT_RATES["paper"]
    return {ds: {arm: r for arm in list(C.ARMS)} for ds in list(C.DATASETS)}


def schedule_for(rate_tag, steps, pilot=False):
    base_s = PILOT_SCHEDULES[rate_tag] if pilot else SCHEDULES[rate_tag]
    sched = [(u, e) for (u, e) in base_s if u <= steps]
    if not sched or sched[-1][0] < steps:
        sched.append((steps, base_s[min(len(sched), len(base_s) - 1)][1]))
    return sched


def make_run(shape, arm, seed, rate_tag, steps, pilot=False, tag_extra="", node_at=None):
    ds, nh = TM.shape_of(shape)
    sched = schedule_for(rate_tag, steps, pilot=pilot)
    S = ML2.run_setting(ds, nh, steps=steps, chi_schedule=sched)
    tag = rate_tag + ("_pilot" if pilot else "") + (("_" + tag_extra) if tag_extra else "")
    node_at = [0, steps] if node_at is None else node_at
    return SpacingRun(ds, arm, nh, seed, "cpu", S, rates_for(RATE_TAGS[rate_tag]), steps=steps, tag=tag, every=25, companion_every=ML2.COMPANION_EVERY.get(nh, 1), protocol=tag,
                      rate_factor=RATE_TAGS[rate_tag], node_at=node_at)


def row_list():
    d = jload(ROOT / "declared.json") if (ROOT / "declared.json").exists() else {}
    return [tuple(r) for r in (d.get("plan", {}).get("rows") or [])]


def row_id(row):
    shape, arm, seed, steps, rate_tag, pilot = row[0], row[1], int(row[2]), int(row[3]), row[4], bool(row[5])
    ds, nh = TM.shape_of(shape)
    return C.run_id(ds, arm, nh, seed, rate_tag + ("_pilot" if pilot else ""))


def cmd_rows(a):
    print("\n".join(" ".join(str(x) for x in r) + "  " + row_id(r) for r in row_list()))


def cmd_run(a):
    r = make_run(a.shape, a.arm, a.seed, a.rate, a.steps, pilot=a.pilot, tag_extra=a.tag)
    if (r.dir / "log.txt").exists() and "done" in open(r.dir / "log.txt").read() and not a.fresh:
        print("exists", r.id); return
    r.train()


def cmd_bench(a):
    out = jload(ROOT / "bench.json") if (ROOT / "bench.json").exists() else {}
    for shape in a.shapes:
        t0 = time.time()
        r = make_run(shape, a.arm, 0, a.rate, a.steps, tag_extra="bench", node_at=[0])
        r.setting["chi_schedule"] = [(a.steps, a.chi_every)]
        r.train()
        rows = [x for x in r.metrics if "t_rec" in x]; t_rec = float(np.mean([x["t_rec"] for x in rows])); t_unif = float(np.mean([x.get("t_unif", 0.0) for x in rows]))
        dt = time.time() - t0; per_upd = (dt - sum(x["t_rec"] for x in rows) - float(r.node_points.get("0", {}).get("t_node", 0.0))) / a.steps
        est = {}
        for tag in RATE_TAGS:
            for steps in (40000, 100000, 150000, 200000):
                sched = schedule_for(tag, steps); n_ck = sum((u - (sched[i - 1][0] if i else 0)) // e for i, (u, e) in enumerate(sched))
                est[f"{tag}_{steps}"] = dict(n_checkpoints=int(n_ck), minutes=(per_upd * steps + (t_rec + t_unif) * n_ck) / 60)
        out[f"{shape}_{a.arm}"] = dict(seconds=dt, steps=a.steps, n_chi=len(rows), t_rec_mean=t_rec, t_unif_mean=t_unif, per_update_s=per_upd, t_node_init=r.node_points.get("0", {}).get("t_node"), estimates=est, generated=utcnow(), core=os.sched_getaffinity(0).__repr__())
        print(shape, json.dumps(out[f"{shape}_{a.arm}"], default=float))
    jdump(out, ROOT / "bench.json")


def cmd_queue(a):
    """One lane: claim rows of the plan in order (mkdir claims), run each with its own budget and rate."""
    lane = a.lane
    for row in row_list():
        rid = row_id(row); key = ROOT / "claims" / rid
        try:
            key.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            continue
        (key / "lane").write_text(f"{lane} {os.getpid()} {utcnow()}\n")
        t0 = time.time(); print(f"[{utcnow()}] lane {lane} start {rid} steps {row[3]} rate {row[4]}", flush=True)
        r = make_run(row[0], row[1], int(row[2]), row[4], int(row[3]), pilot=bool(row[5]))
        if (r.dir / "log.txt").exists() and "done" in open(r.dir / "log.txt").read():
            print(f"[{utcnow()}] lane {lane} exists {rid}", flush=True); continue
        r.train()
        print(f"[{utcnow()}] lane {lane} done {rid} {time.time() - t0:.0f}s", flush=True)
        cmd_coord(None)


# ---------------------------------------------------------------------------------------------------------------------
# Part 3: Part AZ's (196, 784) mean-kept rows replayed from their stream, the node chain at the onsets and the end
# ---------------------------------------------------------------------------------------------------------------------
class ReplayAZ(TM.TwoModeRun):
    """A landed Part AZ row rebuilt under this root (tag replayAZ) whose chi checkpoints consume the landed draw without running the chain, except at
    `full_at`, where the landed chain runs bit for bit (the identity check against the landed metrics) and the node-level chain beside it from the same
    start states and seed (Part AL's instrument)."""

    def __init__(self, *args, full_at=(), **kw):
        super().__init__(*args, **kw)
        self.full_at = set(int(s) for s in full_at); self.part3 = {}
        self.config["replay"] = dict(of="Part AZ's row of the same id under results/e4_rkm_twomode (tag bias)", full_at=sorted(self.full_at)); jdump(self.config, self.dir / "config.json")

    def chi_and_tau(self, U, k, V=None):
        if self._step in self.full_at:
            rng_state = self.rng.bit_generator.state
            out = super().chi_and_tau(U, k, V)
            self.rng.bit_generator.state = rng_state
            Bn = self.setting["chi_chains"]; n = self.setting["chi_sweeps"]; burn = n // 4
            idx = self.rng.choice(self.X.shape[0], Bn, replace=True); v0 = (self.X[idx].double() / self.half)
            ch = self.chain(); gen = torch.Generator().manual_seed(777 + self.seed); t0 = time.time()
            res = ML2.node_chain(ch, v0, n, gen, burn); summ = ML2.node_summary(res, ch, U=U, V=V); summ["t_node"] = time.time() - t0
            ex = self._extra
            summ["recorded"] = {kk: ex.get(kk) for kk in ("sig_sigma_lin", "sig_sigma_lin_cv", "e_tot", "q_v", "q_h", "f_exact", "flips_per_sweep", "slope_v_mean", "slope_h_mean", "unif_lin_cv", "n_modes_cvh", "cvh_sv1", "cvh_sv2", "cvh_sv3")}
            summ["identity"] = dict(sigma_lin_raw_diff=summ["sigma_lin_raw"] - ex["sig_sigma_lin"], flips_diff=summ["flips_per_sweep"] - ex["flips_per_sweep"], e_tot_diff=summ["e_tot"] - ex["e_tot"], q_v_diff=summ["q_v"] - ex["q_v"])
            self.part3[self._step] = dict(summary=summ, node=dict(q_v=(res["v"] ** 2).mean(0), q_h=(res["h"] ** 2).mean(0), s_v=np.exp(-(erfinv(np.clip(res["v"], -0.999, 0.999)) ** 2)).mean(0), s_h=np.exp(-(erfinv(np.clip(res["h"], -0.999, 0.999)) ** 2)).mean(0),
                                                                  Phi_v=(res["Fmv"] - res["Fv"] * res["mv"]).mean(0), Phi_h=(res["Fmh"] - res["Fh"] * res["mh"]).mean(0), var_v=np.maximum(res["av2"] - res["av"] ** 2, 0).mean(0),
                                                                  var_h=np.maximum(res["ah2"] - res["ah"] ** 2, 0).mean(0), mu_v=res["av"].mean(0), mu_h=res["ah"].mean(0)))
            return out
        Bn = self.setting["chi_chains"]
        self.rng.choice(self.X.shape[0], Bn, replace=True)                     # the landed checkpoint's one draw
        self._extra = {}
        nan = [float("nan")] * k
        out = {key: list(nan) for key in ("chi", "tau", "mabs", "binder", "mmean", "m2", "m4", "chiabs")}
        out["hidden"] = {key: list(nan) for key in out}
        return out

    def operating_points(self):
        return {} if self._step not in self.full_at else super().operating_points()


def cmd_part3(a):
    """Replay Part AZ's three (196, 784) mean-kept rows (100000 updates at 0.1x, their chi schedule and stream) to the count's three onsets (the landed
    readings' onset_steps) and the end; the node chain there; the per-node forms against the measured heat (part3/<id>.json; arrays untracked)."""
    (ROOT / "part3").mkdir(parents=True, exist_ok=True)
    for seed in a.seeds:
        rid = C.run_id("fashion14", "paper_b20", 784, seed, "bias")
        outp = ROOT / "part3" / f"{rid}.json"
        if outp.exists() and not a.fresh:
            print("exists", rid); continue
        cfg = jload(LANDED / "runs" / rid / "config.json"); rd = jload(LANDED / "readings" / f"{rid}.json")
        targets = sorted({0, int(cfg["steps"])} | {int(s) for s in rd["onset_steps"].values() if s is not None})
        S = ML2.run_setting("fashion14", 784, steps=int(cfg["steps"]), chi_schedule=[tuple(x) for x in cfg["setting"]["chi_schedule"]])
        assert abs(TM.rates()["fashion14"]["paper_b20"] - cfg["rate"]) < 1e-18, (TM.rates()["fashion14"]["paper_b20"], cfg["rate"])
        run = ReplayAZ("fashion14", "paper_b20", 784, seed, "cpu", S, TM.rates(), steps=int(cfg["steps"]), tag="replayAZ", every=int(cfg["every"]), companion_every=ML2.COMPANION_EVERY.get(784, 1), protocol="bias", full_at=targets)
        t0 = time.time(); log(run.dir, f"replay {rid} targets {targets}"); run.t0 = time.time()
        run.checkpoint(0)
        for step in range(1, run.steps + 1):
            run.update()
            if step % run.every == 0 or step == run.steps or run.chi_due(step):
                run.checkpoint(step)
                if step % 10000 == 0:
                    log(run.dir, f"replay step {step} {time.time() - t0:.0f}s")
        run.save()
        # the identity against the landed metrics at the targets
        import csv
        M = {int(r["step"]): r for r in csv.DictReader(open(LANDED / "runs" / rid / "metrics.csv")) if r.get("sig_sigma_lin", "") not in ("", "nan")}
        y0 = float(M[0]["sig_sigma_lin_cv"])
        ident = {}; forms = {}
        f0 = run.part3[0]["summary"]
        for s in targets:
            j = [i for i, m in enumerate(run.metrics) if m["step"] == s][0]; mm = run.metrics[j]; L = M[s]
            ident[str(s)] = dict(sig_lin_landed=float(L["sig_sigma_lin"]), sig_lin_replay=float(mm["sig_sigma_lin"]), e_tot_landed=float(L["e_tot"]), e_tot_replay=float(mm["e_tot"]), flips_landed=float(L["flips_per_sweep"]), flips_replay=float(mm["flips_per_sweep"]),
                                 cvh_sv1_landed=float(L["cvh_sv1"]), cvh_sv1_replay=float(mm["cvh_sv1"]), n_modes_landed=int(float(L["n_modes_cvh"])), n_modes_replay=int(mm["n_modes_cvh"]))
            sm = run.part3[s]["summary"]; y = float(L["sig_sigma_lin_cv"]) / y0; e = float(L["e_tot"])
            fo = {}
            for key in ("Q_over_Q0", "Q_full_node_over_Q0", "Q_pred_form_over_Q0", "Q_meas_form_over_Q0", "Q_plain_node_over_Q0", "first_order_node", "first_order_uniform"):
                v = sm.get(key); v0 = f0.get(key)
                fo[key] = dict(value=v, over_init=(v / v0 if (v is not None and v0) else None), k_e=((1 - v / v0) / e if (v is not None and v0 and e > 0.02) else None))
            forms[str(s)] = dict(step=s, heat_measured=y, e_tot=e, k_e_measured=((1 - y) / e if e > 0.02 else None), forms=fo, r_meas=sm.get("r_meas"), var_v_mean=sm.get("var_v_mean"), var_h_mean=sm.get("var_h_mean"),
                                 V0_v_mean=sm.get("V0_v_mean"), V0_h_mean=sm.get("V0_h_mean"), q_v=sm.get("q_v"), q_h=sm.get("q_h"), slope_v_mean=sm.get("slope_v_mean"), slope_h_mean=sm.get("slope_h_mean"),
                                 Phi_v_over_P_v=sm.get("Phi_v_over_P_v"), Phi_h_over_P_h=sm.get("Phi_h_over_P_h"), c_v_eff=sm.get("c_v_eff"), c_h_eff=sm.get("c_h_eff"), c_v_uniform=sm.get("c_v_uniform"), c_h_uniform=sm.get("c_h_uniform"), identity=sm["identity"])
        rec = dict(id=rid, seed=seed, n_v=196, nh=784, targets=targets, onset_steps=rd["onset_steps"], seconds=time.time() - t0, training_identity=ident, forms=forms, summaries={str(s): run.part3[s]["summary"] for s in targets},
                   k_e_uniform_partX=rd.get("k_e_partX_uniform"), k_e_secant_landed=rd.get("k_e_secant_first_e02"), generated=utcnow())
        jdump(rec, outp)
        np.savez_compressed(ROOT / "part3" / f"{rid}.npz", **{f"{s}_{k}": v for s in targets for k, v in run.part3[s]["node"].items()})
        print(rid, f"{rec['seconds']:.0f}s", json.dumps({s: dict(dsig=round(v["sig_lin_landed"] - v["sig_lin_replay"], 12), de=round(v["e_tot_landed"] - v["e_tot_replay"], 12)) for s, v in ident.items()}))
        for s, f in forms.items():
            print("  step", s, "heat", round(f["heat_measured"], 3), "e", round(f["e_tot"], 3), "k_meas", f["k_e_measured"] and round(f["k_e_measured"], 3), {k: (round(v["over_init"], 3) if v["over_init"] else None) for k, v in f["forms"].items()})


# ---------------------------------------------------------------------------------------------------------------------
# declare, amend, coord, status
# ---------------------------------------------------------------------------------------------------------------------
def cmd_declare(a):
    d = jload(Path(a.input)); d["declared_at"] = utcnow(); d["git_head"] = os.popen("git rev-parse HEAD").read().strip()
    jdump(d, ROOT / "declared.json"); jdump(d, ROOT / "declared_input.json"); print("declared", d["declared_at"])


def cmd_amend(a):
    d = jload(ROOT / "declared.json"); am = jload(Path(a.input)); am["amended_at"] = utcnow()
    d.setdefault("amendments", []).append(am)
    if "rows" in am:
        d["plan"]["rows"] = am["rows"]
    jdump(am, ROOT / f"amend{len(d['amendments'])}.json"); jdump(d, ROOT / "declared.json"); print("amendment", len(d["amendments"]), am["amended_at"])


def finished_rows():
    return sorted(p.parent.name for p in (ROOT / "runs").glob("*/log.txt") if "done" in open(p).read())


def cmd_coord(a):
    d = jload(COORD) if COORD.exists() else {}
    d.update(agent="clln_edges_rkm_twomode_2_agent", proc_pattern="e4_rkm_twomode_2.py", updated=utcnow(),
             task="clln-edges E4 (task clln-e4-rkm-twomode-2): the heat law's kink latency per onset spacing and the staircase on real data; CPU only, two single-thread torch lanes on logical cores 22 and 23, no GPU process",
             using=dict(cpu_cores=2, gpu_procs=0, gpu_note="none: CPU only by the brief"),
             granted_to_peer=dict(cpu_cores=30, gpu_procs=8, note="the standing direction (2026-10-28): the RKM experiments outrank every other job; this task holds cores 22 and 23 only; the pace rules are suspended for this scout by the RKM priority"),
             requests_to_peer=[], marginal_utility="moderate: effort 4's RKM heat law on real data (the detector's latency per spacing, the staircase); rows costed in results/e4_rkm_twomode_2/bench.json",
             finished_rows=len(finished_rows()), planned_rows=len(row_list()))
    jdump(d, COORD)


def cmd_status(a):
    done = finished_rows()
    for row in row_list():
        rid = row_id(row)
        st = "done" if rid in done else ("claimed" if (ROOT / "claims" / rid).exists() else "queued")
        last = ""; p = ROOT / "runs" / rid / "log.txt"
        if p.exists():
            lines = open(p).read().strip().splitlines(); last = lines[-1][:150] if lines else ""
        print(f"{st:8s} {rid:45s} {last}")


def main(argv=None):
    install()
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("data"); s.add_argument("--sets", nargs="*", default=["fashion14", "fashion28"])
    s = sub.add_parser("bench"); s.add_argument("--shapes", nargs="+"); s.add_argument("--arm", default="paper_b20"); s.add_argument("--rate", default="r003"); s.add_argument("--steps", type=int, default=300); s.add_argument("--chi-every", type=int, default=100)
    s = sub.add_parser("declare"); s.add_argument("--input", required=True)
    s = sub.add_parser("amend"); s.add_argument("--input", required=True)
    sub.add_parser("rows")
    s = sub.add_parser("run"); s.add_argument("--shape", required=True); s.add_argument("--arm", default="paper_b20"); s.add_argument("--seed", type=int, default=0); s.add_argument("--rate", default="r003"); s.add_argument("--steps", type=int, required=True)
    s.add_argument("--pilot", action="store_true"); s.add_argument("--tag", default=""); s.add_argument("--fresh", action="store_true")
    s = sub.add_parser("queue"); s.add_argument("--lane", default="22")
    s = sub.add_parser("part3"); s.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2]); s.add_argument("--fresh", action="store_true")
    sub.add_parser("coord"); sub.add_parser("status")
    s = sub.add_parser("analyze"); s.add_argument("--overlaps", action="store_true"); s = sub.add_parser("figures")
    a = ap.parse_args(argv)
    if a.cmd in ("analyze", "figures"):
        from experiments import e4_rkm_twomode_2_analysis as AN
        return (AN.cmd_analyze if a.cmd == "analyze" else AN.cmd_figures)(a)
    return {"data": cmd_data, "bench": cmd_bench, "declare": cmd_declare, "amend": cmd_amend, "rows": cmd_rows, "run": cmd_run, "queue": cmd_queue, "part3": cmd_part3,
            "coord": cmd_coord, "status": cmd_status}[a.cmd](a)


if __name__ == "__main__":
    main()
