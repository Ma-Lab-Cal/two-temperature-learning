"""Task clln-e4-rkm-basisfree: two readers on the thread's landed rows (2026-10-28: "the entropy production thread and dissipation per
flip thread ... keep progressing on it"; the real-data follow-up scout's recommendations 1 and 3, docs/E4_PHASE.md Part AL).

Part 1  the basis-free count on the PLANTED rows: the dissipation scout's off-diagonal control rows (results/e4_rkm_dissipation/runs/, the paper
        arm; the detector scout's rows are the same trajectories on the same random stream, checked there to the digit) are replayed from their
        stored seed and stream (`PlantedReplay`: the landed chain is rerun bit for bit only at the targets, the identity check against the stored
        metrics; elsewhere the chi checkpoint consumes its one draw and runs no chain) to the init, the first chi peak, the second pair's recorded
        departure, the second kink (the dissip-theory reader's breakpoint along u2 mapped to the first chi checkpoint at or past it), the chi_2 peak
        and the end. At each target the node-level chain of the mnist-law-2 scout (`e4_rkm_mnist_law_2.node_chain`, the same random stream as the
        landed chain) gives the chains' time means, from which the basis-free count (the singular values of <vc hc^T>_c / sqrt(N_v N_h) above E_ON),
        the overlaps of its singular vectors with the PLANTED patterns xi_k and with W's pairs, the per-pair energies on W's pairs and on the planted
        pairs, and the exact linearized two-sweep gain along the second planted direction are read side by side.
Part 2  the critical term as a prediction on the CENTERED rows of the follow-up scout (results/e4_rkm_mnist_law_2/runs/, the end-state W from the
        rows' snapshots): the per-node field variance of each layer at the end state predicted (A) from Part X's critical term summed over the
        tracked near-onset pairs with their RECORDED chi_k (the brief's reader) on top of the per-node source-freezing baseline, and (B) from the
        linear response of EVERY singular pair in the ordered background with the state's own per-node slopes; both against the node chain's
        measured variances (node_end.json), with the exact per-pair decomposition of the measured variance from a fresh chain at the end state.

Commands (results under results/e4_rkm_basisfree/): declare, amend, targets, part1, part2, analyze, figures, coord, status.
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
from scipy.special import erfinv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clln_edges import rkm  # noqa: E402
from clln_edges import rkm_noneq as Q  # noqa: E402
from clln_edges.paths import results_dir  # noqa: E402
from experiments import e4_rkm as base  # noqa: E402
from experiments import e4_rkm_bachtis as B  # noqa: E402
from experiments import e4_rkm_collapse as C  # noqa: E402
from experiments import e4_rkm_disorder as Dz  # noqa: E402
from experiments import e4_rkm_dissipation as D  # noqa: E402
from experiments import e4_rkm_mnist_law as ML  # noqa: E402
from experiments import e4_rkm_mnist_law_2 as ML2  # noqa: E402
from experiments import e4_rkm_noneq as NQ  # noqa: E402

EXP = "e4_rkm_basisfree"
ROOT = results_dir(EXP)
DISS = results_dir("e4_rkm_dissipation")
THEORY = results_dir("e4_rkm_dissip_theory")
DET = results_dir("e4_rkm_detector")
LAW2 = results_dir("e4_rkm_mnist_law_2")
LAW2_ARRAYS = Path(os.environ.get("CLLN_LAW2_ARRAYS", "results/e4_rkm_mnist_law_2"))   # the follow-up scout's untracked arrays
COORD = Path("coord/clln_edges_rkm_basisfree_agent.json")
utcnow, jdump, jload, log = base.utcnow, base.jdump, base.jload, base.log
N_PAIRS = ML.N_PAIRS
E_ON = ML.E_ON
SQRT2PI = math.sqrt(2.0 / math.pi)
OFF_DIAGONAL = ["n200_a", "n200_b", "n400_r2a", "n400_r2b", "n400_r16a", "n400_r16b"]
_ORIG = {}


def install():
    """The dissipation driver's machinery (the planted rows) and the mnist-law-2 driver's (the centered sets) registered, every root moved to this task's."""
    if _ORIG:
        return
    ML2.install(); D.install()
    _ORIG.update(B_ROOT=B.ROOT, C_ROOT=C.ROOT, C_COORD=C.COORD, Dz_ROOT=Dz.ROOT, NQ_ROOT=NQ.ROOT, D_ROOT=D.ROOT, ML_ROOT=ML.ROOT, ML2_ROOT=ML2.ROOT)
    B.ROOT = ROOT; C.ROOT = ROOT; C.COORD = COORD; Dz.ROOT = ROOT; NQ.ROOT = ROOT; D.ROOT = ROOT; ML.ROOT = ROOT; ML2.ROOT = ROOT


def restore():
    if not _ORIG:
        return
    B.ROOT = _ORIG["B_ROOT"]; C.ROOT = _ORIG["C_ROOT"]; C.COORD = _ORIG["C_COORD"]; Dz.ROOT = _ORIG["Dz_ROOT"]; NQ.ROOT = _ORIG["NQ_ROOT"]
    D.ROOT = _ORIG["D_ROOT"]; ML.ROOT = _ORIG["ML_ROOT"]; ML2.ROOT = _ORIG["ML2_ROOT"]
    _ORIG.clear()
    D.restore(); ML2.restore()


# ---------------------------------------------------------------------------------------------------------------------
# the landed records of the planted rows: the targets
# ---------------------------------------------------------------------------------------------------------------------
def landed_planted():
    """The dissipation scout's off-diagonal paper rows under its own root with the landed readings: the first chi peak, the second pair's recorded
    departure, the chi_2 peak, the second kink (the dissip-theory reader's breakpoint along u2 and its window) and the series (step, w2)."""
    an = jload(DISS / "analysis.json")["part3"]["rows"]
    ser = jload(DISS / "series.json")["part3"]
    rd = {r["id"]: r for r in jload(THEORY / "reader.json")["rows"] if not r["main"]}
    out = {}
    for r in an:
        if r["root"].endswith("e4_rkm_noneq") or r["n_v"] == r["nh"]:
            continue
        rid = r["id"]; S = ser[rid]; new = rd.get(rid, {}).get("new", {})
        shape = [k for k, v in D.SHAPES.items() if v == (f"planted{r['n_v']}", r["nh"])][0]
        st = np.array(S["step"], dtype=float); w2 = np.array(S["w2"], dtype=float)
        rec = dict(id=rid, shape=shape, n_v=r["n_v"], nh=r["nh"], seed=r["seed"], steps=int(r["steps"]), first_peak_step=r["first"].get("chi_peak_step"),
                   dep2_step=(r.get("departures") or {}).get("1"), chi2_peak_step=(r.get("second") or {}).get("chi2_peak_step"),
                   kink2_status=new.get("status"), kink2_w=(new.get("fit_sigma") or {}).get("breakpoint"), kink2_z=(new.get("fit_sigma") or {}).get("z_change"),
                   window_steps=new.get("window_steps"), step_sat=new.get("step_sat"), e2_range_second=(new.get("law") or {}).get("e2_range_second"),
                   e1_range_second=(new.get("law") or {}).get("e1_range_second"))
        # the kink along u2 mapped to a step: the first chi checkpoint inside the window whose w2 reaches the breakpoint (w2 monotone-ised)
        if rec["kink2_w"] is not None and rec["window_steps"]:
            lo, hi = rec["window_steps"]; sel = (st >= lo) & (st <= hi)
            wm = np.maximum.accumulate(np.where(sel, w2, -np.inf))
            idx = np.where(sel & (wm >= rec["kink2_w"]))[0]
            rec["kink2_step"] = int(st[idx[0]]) if idx.size else int(hi)
        else:
            rec["kink2_step"] = None
        rec["recorded"] = dict(step=S["step"], w1=S["w1"], w2=S["w2"], chi1=S["chi1"], chi2=S["chi2"], m1=S["m1"], m1h=S["m1h"], m2=S["m2"], m2h=S["m2h"], lin=S["lin"], sigma=S["sigma"])
        out[rid] = rec
    return out


CHI_EVERY = 20       # the dissipation rows' chi cadence: every target is snapped to the nearest chi checkpoint (a departure read on the SVD columns can sit on a multiple of 25)


def snap(step, steps, every=CHI_EVERY):
    s = int(round(step / every)) * every
    return int(min(max(s, every), steps))


def targets_of(rec):
    t = {0, int(rec["steps"])}
    for k in ("first_peak_step", "dep2_step", "kink2_step", "chi2_peak_step"):
        if rec.get(k):
            t.add(snap(int(rec[k]), int(rec["steps"])))
    return sorted(t)


def cmd_targets(a):
    L = landed_planted(); (ROOT).mkdir(parents=True, exist_ok=True)
    out = {rid: {k: v for k, v in r.items() if k != "recorded"} for rid, r in L.items()}
    for rid, r in out.items():
        r["targets"] = targets_of(r)
    jdump(out, ROOT / "targets.json")
    for rid, r in out.items():
        print(rid, r["kink2_status"], "peak", r["first_peak_step"], "dep2", r["dep2_step"], "kink2", r["kink2_step"], "chi2pk", r["chi2_peak_step"], "targets", r["targets"])


# ---------------------------------------------------------------------------------------------------------------------
# the planted-direction readings from a node chain
# ---------------------------------------------------------------------------------------------------------------------
def planted_dirs(xi, W, gh):
    """The planted visible patterns as unit vectors (K, N_v) -> U_pl (N_v, K), and their hidden images through the hidden comparators' normalized
    field (the dissipation scout's v_img: (xi @ W) * g_h, unit) -> V_pl (N_h, K)."""
    Xi = xi.T / np.linalg.norm(xi, axis=1)[None, :]                      # (N_v, K), unit columns
    F = (Xi.T @ W) * gh[None, :]                                           # (K, N_h)
    V = (F / np.maximum(np.linalg.norm(F, axis=1)[:, None], 1e-300)).T
    return Xi, V


def basis_free(vc, hc, n_v, n_h, Xi, U, k_top=N_PAIRS):
    """The singular values of the chains' cross-covariance <vc hc^T>_c / sqrt(N_v N_h) (the basis-free ordered energies), the count above E_ON, the
    overlaps of its top left singular vectors with the planted patterns and with W's left singular vectors, and the eigenvalues of <vc vc^T>_c / N_v."""
    Bn = vc.shape[0]
    Cvh = vc.T @ hc / (Bn * math.sqrt(n_v * n_h))
    Uc, sc, Vct = np.linalg.svd(Cvh, full_matrices=False)
    ev = np.sort(np.linalg.eigvalsh(vc.T @ vc / (Bn * n_v)))[::-1]
    K = min(k_top, sc.size)
    ov_pl = np.abs(Uc[:, :K].T @ Xi)                                       # (K, K_pl)
    ov_U = np.abs(Uc[:, :K].T @ U[:, :K])                                   # (K, K)
    return dict(cvh_sv=sc[:K].tolist(), n_modes_cvh=int((sc > E_ON).sum()), cvv_ev=ev[:K].tolist(), n_modes_cvv=int((ev > E_ON).sum()),
                overlap_cvh_vs_planted=ov_pl.tolist(), overlap_cvh_vs_U=ov_U.tolist(), best_planted_per_cvh=np.argmax(ov_pl, axis=1).tolist(),
                cvh_sv3_over_sv2=float(sc[2] / sc[1]) if sc.size > 2 and sc[1] > 0 else None)


def planted_energies(vc, hc, Xi, Vpl, n_v, n_h):
    pv = vc @ Xi / math.sqrt(n_v); ph = hc @ Vpl / math.sqrt(n_h)
    return dict(e_planted=(pv * ph).mean(0).tolist(), mv_planted=np.abs(pv).mean(0).tolist(), mh_planted=np.abs(ph).mean(0).tolist(),
                mv_planted_rms=np.sqrt((pv ** 2).mean(0)).tolist())


class PlantedReplay(D.Run):
    """A landed dissipation control row rebuilt under this root (tag replay): the chi checkpoints consume the landed draw and run no chain, except at
    `full_at`, where the landed chain runs bit for bit (the identity check) and the node-level chain beside it from the same start states and seed."""

    def __init__(self, *args, full_at=(), **kw):
        super().__init__(*args, **kw)
        self.full_at = set(int(s) for s in full_at); self.part1 = {}
        self.xi = np.asarray(self.D["xi"], dtype=float)

    def checkpoint(self, step):
        self._step = int(step)
        return super().checkpoint(step)

    def operating_points(self):
        return {} if self._step not in self.full_at else super().operating_points()

    def chi_and_tau(self, U, k, V=None):
        Bn = self.setting["chi_chains"]; n = self.setting["chi_sweeps"]; burn = n // 4
        if self._step not in self.full_at:
            self.rng.choice(self.X.shape[0], Bn, replace=True)
            self._extra = {}
            nan = [float("nan")] * k
            out = {key: list(nan) for key in ("chi", "tau", "mabs", "binder", "mmean", "m2", "m4", "chiabs")}
            out["hidden"] = {key: list(nan) for key in out}
            return out
        rng_state = self.rng.bit_generator.state
        out = D.Run.chi_and_tau(self, U, k, V)
        self.rng.bit_generator.state = rng_state
        idx = self.rng.choice(self.X.shape[0], Bn, replace=True)
        v0 = (self.X[idx].double() / self.half)
        ch = self.chain(); gen = torch.Generator().manual_seed(777 + self.seed)
        t0 = time.time()
        res = ML2.node_chain(ch, v0, n, gen, burn)
        W = ch.W.numpy(); gh = res["gain_h"]; gv = res["gain_v"]
        summ = ML2.node_summary(res, ch, U=U, V=V)
        vc, hc = res["v"], res["h"]
        Xi, Vpl = planted_dirs(self.xi, W, gh)
        summ["basis_free"] = basis_free(vc, hc, self.n_v, self.nh, Xi, U)
        summ["planted"] = planted_energies(vc, hc, Xi, Vpl, self.n_v, self.nh)
        summ["planted"]["overlap_U_vs_planted"] = np.abs(U[:, :N_PAIRS].T @ Xi).tolist()
        s_v = np.exp(-(erfinv(np.clip(vc, -0.999, 0.999)) ** 2)).mean(0); s_h = np.exp(-(erfinv(np.clip(hc, -0.999, 0.999)) ** 2)).mean(0)
        V0_h = gh ** 2 * (W ** 2).sum(0); V0_v = gv ** 2 * (W ** 2).sum(1)
        Vp_h = (gh[None] ** 2 * ((1 - vc ** 2) @ (W ** 2))).mean(0); Vp_v = (gv[None] ** 2 * ((1 - hc ** 2) @ (W ** 2).T)).mean(0)
        summ["gains_planted"] = ML2.pair_gains(W, gh, gv, res["slh"].mean(0), res["slv"].mean(0), Xi, Vpl, s_v=s_v, s_h=s_h, V0_v=V0_v, V0_h=V0_h, Vp_v=Vp_v, Vp_h=Vp_h, L1=res["L1"])
        summ["t_node"] = time.time() - t0
        rec = {kk: self._extra.get(kk) for kk in ("sig_sigma_per_spin", "sig_sigma_lin_cv", "sig_sigma_lin", "sig_sigma", "flips_per_sweep", "m_pl", "m_pl_h", "chi_pl", "overlap_u1_pl")}
        rec.update(chi_u1=out["chi"][0] * self.n_v, chi_u2=out["chi"][1] * self.n_v, mabs_u1=out["mabs"][0], mabs_u2=out["mabs"][1], mabsh_u1=out["hidden"]["mabs"][0], mabsh_u2=out["hidden"]["mabs"][1])
        summ["recorded"] = rec
        summ["identity"] = dict(sigma_lin_raw_diff=summ["sigma_lin_raw"] - self._extra["sig_sigma_lin"], sigma_raw_diff=summ["sigma_raw"] - self._extra["sig_sigma"],
                                flips_diff=summ["flips_per_sweep"] - self._extra["flips_per_sweep"])
        self.part1[self._step] = dict(summary=summ, W=W.copy(), a=ch.a.numpy().copy(), b=ch.b.numpy().copy(), U=U[:, :N_PAIRS].copy(), V=V[:, :N_PAIRS].copy(), vc=vc.copy(), hc=hc.copy(),
                                      Xi=Xi, Vpl=Vpl)
        return out


def replay_row(rec, fresh=False):
    """Replay one landed planted row to its targets; store part1/<id>.json (summaries per target, the identity against the stored metrics) and the
    arrays (untracked)."""
    rid = rec["id"]; outp = ROOT / "part1" / f"{rid}.json"
    if outp.exists() and not fresh:
        print("exists", rid); return jload(outp)
    (ROOT / "part1").mkdir(parents=True, exist_ok=True)
    if not claim(f"part1_{rid}"):
        print("claimed by another lane", rid); return None
    targets = targets_of(rec)
    ds, nh = D.shape_of(rec["shape"])
    S = D.run_setting(ds, nh, rec["shape"])
    run = PlantedReplay(ds, "paper", nh, rec["seed"], "cpu", S, D.get_rates(), steps=int(rec["steps"]), tag="replay", every=25, full_at=targets)
    t0 = time.time(); log(run.dir, f"replay {rid} targets {targets}")
    run.t0 = time.time()
    run.checkpoint(0)
    for step in range(1, run.steps + 1):
        run.update()
        if step % run.every == 0 or step == run.steps or run.chi_due(step):
            run.checkpoint(step)
            if step % 1000 == 0:
                log(run.dir, f"step {step} {time.time() - t0:.0f}s")
    M, cfg = C.load_run(DISS / "runs" / rid)
    ident = {}
    for s in targets:
        i = int(np.where(M["step"] == s)[0][0]); j = [k for k, m in enumerate(run.metrics) if m["step"] == s][0]; mr = run.metrics[j]
        ident[str(s)] = dict(sv1_landed=float(M["sv1"][i]), sv1_replay=float(mr["sv1"]), weff1_landed=float(M["weff_u1"][i]), weff1_replay=float(mr["weff_u1"]),
                             weff2_landed=float(M["weff_u2"][i]), weff2_replay=float(mr["weff_u2"]),
                             sigma_landed=float(M["sig_sigma_per_spin"][i]), sigma_replay=float(mr["sig_sigma_per_spin"]), chi1_landed=float(M["chi_u1"][i]), chi1_replay=float(mr["chi_u1"]),
                             chi2_landed=float(M["chi_u2"][i]), chi2_replay=float(mr["chi_u2"]), m_pl_landed=float(M["m_pl"][i]), m_pl_replay=float(mr["m_pl"]),
                             mabs_u2_landed=float(M["mabs_u2"][i]), mabs_u2_replay=float(mr["mabs_u2"]), align_u2_landed=float(M["align_u2"][i]), align_u2_replay=float(mr["align_u2"]))
    out = dict(id=rid, shape=rec["shape"], seed=rec["seed"], n_v=rec["n_v"], nh=rec["nh"], steps=rec["steps"], targets=targets, seconds=time.time() - t0,
               target_kinds={k: (snap(int(rec[kk]), int(rec["steps"])) if rec.get(kk) else None) for k, kk in (("first_peak", "first_peak_step"), ("dep2", "dep2_step"), ("kink2", "kink2_step"), ("chi2_peak", "chi2_peak_step"))} | dict(end=int(rec["steps"])),
               kink2_status=rec["kink2_status"], kink2_w=rec["kink2_w"], kink2_z=rec["kink2_z"], training_identity=ident,
               summaries={str(s): run.part1[s]["summary"] for s in targets})
    jdump(out, outp)
    np.savez_compressed(ROOT / "part1" / f"{rid}.npz", **{f"{s}_{k}": v for s in targets for k, v in run.part1[s].items() if k != "summary"})
    e = out["summaries"][str(rec["steps"])]
    print(rid, f"{out['seconds']:.0f}s", "identity sigma", f"{max(abs(v['sigma_landed'] - v['sigma_replay']) for v in ident.values()):.1e}",
          "count at kink2", (out["summaries"][str(out["target_kinds"]["kink2"])]["basis_free"]["n_modes_cvh"] if out["target_kinds"]["kink2"] else None),
          "at end", e["basis_free"]["n_modes_cvh"], "cvh", [round(x, 3) for x in e["basis_free"]["cvh_sv"][:4]], flush=True)
    return out


def claim(key):
    """A mkdir claim under ROOT/claims (two lanes, cores 15 and 16 since coordinator's message 002 of 05:58Z): the first lane to create the directory runs the row."""
    (ROOT / "claims").mkdir(parents=True, exist_ok=True)
    try:
        (ROOT / "claims" / key).mkdir()
        return True
    except FileExistsError:
        return False


def cmd_part1(a):
    L = landed_planted()
    rows = [L[r] for r in a.ids] if a.ids else [r for r in L.values() if (not a.shapes or r["shape"] in a.shapes) and (a.seeds is None or r["seed"] in a.seeds)]
    if a.reverse:
        rows = rows[::-1]
    for rec in rows:
        if a.ok_only and rec["kink2_status"] != "ok":
            print("skip (no second kink)", rec["id"]); continue
        replay_row(rec, fresh=a.fresh)


# ---------------------------------------------------------------------------------------------------------------------
# Part 2: the end-state field variances of the centered rows, predicted
# ---------------------------------------------------------------------------------------------------------------------
def law2_rows():
    out = []
    for d in sorted((LAW2 / "runs").glob("*/config.json")):
        cfg = jload(d); rid = d.parent.name
        if cfg["arm"] != "paper" or "bench" in rid:
            continue
        if not (LAW2_ARRAYS / "runs" / rid / "snaps.npz").exists():
            continue
        out.append(rid)
    return out


def end_state(rid):
    """The end-state W, a, b of a centered row from the follow-up scout's snapshot, its config, its end metrics row and node_end.json."""
    cfg = jload(LAW2 / "runs" / rid / "config.json")
    z = np.load(LAW2_ARRAYS / "runs" / rid / "snaps.npz", allow_pickle=True)
    why = [str(w) for w in z["why"]]; i = why.index("end")
    W, a_, b_ = z[f"W_{i}"], z[f"a_{i}"], z[f"b_{i}"]
    M, _ = C.load_run(LAW2 / "runs" / rid); last = int(np.where(np.isfinite(M["chi_p1"]))[0][-1])
    end_row = {k: float(v[last]) for k, v in M.items()}
    node = jload(LAW2 / "runs" / rid / "node_end.json") if (LAW2 / "runs" / rid / "node_end.json").exists() else None
    nz = np.load(LAW2_ARRAYS / "runs" / rid / "node.npz") if (LAW2_ARRAYS / "runs" / rid / "node.npz").exists() else None
    return dict(cfg=cfg, W=W, a=a_, b=b_, end_row=end_row, node_end=node, node=nz, snap_step=int(z["step"][i]))


def model_at(cfg, W, a_, b_):
    S = cfg["setting"]
    m = C.make_rkm(cfg["n_v"], cfg["nh"], cfg["seed"], "cpu", S)
    m.W = torch.tensor(W, dtype=torch.float64); m.a = torch.tensor(a_, dtype=torch.float64); m.b = torch.tensor(b_, dtype=torch.float64)
    return m


def pair_variance_decomposition(mv, mh, burn):
    """From the chain's per-sweep projections mv (T, B, P) on W's left singular vectors and mh (T, B, P) on the right ones: the within-chain covariance
    matrices (mean over chains of the time covariance from burn) and the pooled ones; their diagonals are the per-pair within-chain variances."""
    def cov_within(M):
        X = M[burn:]; Xc = X - X.mean(0, keepdims=True)
        return np.einsum("tbk,tbl->kl", Xc, Xc) / (Xc.shape[0] * Xc.shape[1])
    def cov_pooled(M):
        X = M[burn:].reshape(-1, M.shape[2]); Xc = X - X.mean(0, keepdims=True)
        return Xc.T @ Xc / Xc.shape[0]
    return dict(Cv_within=cov_within(mv), Ch_within=cov_within(mh), Cv_pooled=cov_pooled(mv), Ch_pooled=cov_pooled(mh))


def conditional_m2(chain, v0, n_sweeps, gen, burn):
    """The block-Gibbs loop of rkm_noneq.run_chain (the same random stream: one (B, N_h) then one (B, N_v) uniform draw per sweep) accumulating only the
    per-node time means of the squared conditional means <m_j^2> of both layers over t >= burn, so that the exact per-node noise variance of a spin
    given its field, <1 - m_j^2>_t, is available to the linear response (1 - q_j, the frozen fraction, under-reads it by the conditional mean's own variance)."""
    v = v0.double(); W = chain.W; gh = chain.gain_h(); gv = chain.gain_v()
    bh = chain.b + chain.field_h; av_ = chain.a + chain.field_v; sh_ = chain.shift_h; sv_ = chain.shift_v
    h = chain.sample_h(v, gen)
    m2h = torch.zeros(W.shape[1], dtype=torch.float64); m2v = torch.zeros(W.shape[0], dtype=torch.float64); n_acc = 0
    for t in range(n_sweeps):
        ah = ((v @ W) + bh[None]) * gh[None] + sh_[None]
        p, _ = chain.p_and_L(ah)
        u = torch.rand(ah.shape, generator=gen, dtype=torch.float64); h_new = torch.where(u < p, 1.0, -1.0).double()
        av = ((h_new @ W.T) + av_[None]) * gv[None] + sv_[None]
        pv, _ = chain.p_and_L(av)
        u = torch.rand(av.shape, generator=gen, dtype=torch.float64); v_new = torch.where(u < pv, 1.0, -1.0).double()
        if t >= burn:
            m2h += ((2.0 * p - 1.0) ** 2).mean(0); m2v += ((2.0 * pv - 1.0) ** 2).mean(0); n_acc += 1
        h, v = h_new, v_new
    return (m2h / n_acc).numpy(), (m2v / n_acc).numpy()


def linear_response_full(W, gh, gv, slope_h, slope_v, noise_h, noise_v):
    """The stationary covariance of the linearized two-sweep chain in the ordered background. With Jh = diag(sqrt(2/pi) g_h slope_h) W^T (delta m_h = Jh delta v)
    and Jv = diag(sqrt(2/pi) g_v slope_v) W (delta m_v = Jv delta h), the state follows h(t) = Jh v(t-1) + xi_h, v(t) = Jv h(t) + xi_v with the spins' conditional
    noises Sigma_h = diag(noise_h), Sigma_v = diag(noise_v): Cov_v = A Cov_v A^T + Jv Sigma_h Jv^T + Sigma_v (A = Jv Jh, a discrete Lyapunov equation) and
    Cov_h = Jh Cov_v Jh^T + Sigma_h; the per-node field variances are var(a_h,j) = g_hj^2 (W^T Cov_v W)_jj and var(a_v,i) = g_vi^2 (W Cov_h W^T)_ii."""
    from scipy.linalg import solve_discrete_lyapunov
    Jh = (SQRT2PI * gh * slope_h)[:, None] * W.T
    Jv = (SQRT2PI * gv * slope_v)[:, None] * W
    A = Jv @ Jh
    Qn = Jv @ (noise_h[:, None] * Jv.T) + np.diag(noise_v)
    Cv = solve_discrete_lyapunov(A, Qn); Cv = 0.5 * (Cv + Cv.T)
    Ch = Jh @ Cv @ Jh.T + np.diag(noise_h)
    var_h = gh ** 2 * ((Cv @ W) * W).sum(0); var_v = gv ** 2 * ((Ch @ W.T) * W.T).sum(0)
    ev = np.linalg.eigvals(A)
    return dict(var_h=var_h, var_v=var_v, Cv=Cv, Ch=Ch, rho_A=float(np.abs(ev).max()), A=A)


def gaussian_heat(res, gh, gv, Vh, Vv, Q0):
    """The Gaussian-field form of the heat per node with the measured per-node link-argument means of the chain (res["ah"], res["av"], (B, N)) and the given
    per-node field variances Vh (N_h,) or (B, N_h) and Vv, over the bare Q0."""
    f = lambda mu, Vv_, g: (SQRT2PI * Vv_ / np.sqrt(1 + Vv_) * np.exp(-mu ** 2 / (2 * (1 + Vv_))) / g[None]).mean(0)
    Vh = np.broadcast_to(np.asarray(Vh), res["ah"].shape); Vv = np.broadcast_to(np.asarray(Vv), res["av"].shape)
    return float((f(res["av"], Vv, gv).sum() - f(res["ah"], Vh, gh).sum()) / Q0)


def part2_row(rid, chains=128, sweeps=300, seed_offset=0):
    st = end_state(rid); cfg = st["cfg"]; n_v, n_h = cfg["n_v"], cfg["nh"]; W = st["W"]
    m = model_at(cfg, W, st["a"], st["b"]); ch = Q.chain_of(m)
    gh = ch.gain_h().numpy(); gv = ch.gain_v().numpy()
    U, S, Vt = np.linalg.svd(W, full_matrices=False); P = S.size; V = Vt.T
    er = st["end_row"]
    # the identity of the end state with the recorded metrics: sv1 and w_eff along u1, the gain means
    weff = C.effective_coupling(m, U, min(N_PAIRS, P), False, cfg["setting"]["beta_paper"])
    ident = dict(sv1_recorded=er["sv1"], sv1_snapshot=float(S[0]), weff1_recorded=er["weff_p1"], weff1_snapshot=weff[0], gain_h_recorded=er["gain_h_mean"], gain_h_snapshot=float(gh.mean()),
                 gain_v_recorded=er["gain_v_mean"], gain_v_snapshot=float(gv.mean()), w_norm_recorded=er["w_norm"], w_norm_snapshot=float(np.linalg.norm(W)), snap_step=st["snap_step"], end_step=int(er["step"]))
    # a fresh chain at the end state from data rows: the per-pair projections on ALL pairs, the node-level variances and the conditional m^2 from the same trajectory
    D_ = C.get_data(cfg["dataset"]); X = torch.tensor(D_["spins"], dtype=torch.float64)
    rng = np.random.default_rng(10_000 + cfg["seed"] + seed_offset); idx = rng.choice(X.shape[0], chains, replace=True); v0 = X[idx]
    burn = sweeps // 4
    rec = Q.run_chain(ch, v0, sweeps, torch.Generator().manual_seed(777 + cfg["seed"] + seed_offset), dirs_v=torch.tensor(U, dtype=torch.float64), dirs_h=torch.tensor(V, dtype=torch.float64), chain_means_from=burn)
    res = ML2.node_chain(ch, v0, sweeps, torch.Generator().manual_seed(777 + cfg["seed"] + seed_offset), burn)
    m2h, m2v = conditional_m2(ch, v0, sweeps, torch.Generator().manual_seed(777 + cfg["seed"] + seed_offset), burn)
    summ = ML2.node_summary(res, ch, U=U, V=V)
    vc, hc = res["v"], res["h"]
    dec = pair_variance_decomposition(np.asarray(rec.mv, dtype=float), np.asarray(rec.mh, dtype=float), burn)
    Cv = dec["Cv_within"]; Chh = dec["Ch_within"]
    qv = (vc ** 2).mean(0); qh = (hc ** 2).mean(0)
    c0_v = (U ** 2).T @ (1 - qv); c0_h = (V ** 2).T @ (1 - qh)                      # the independent-spin baseline of var(u_k . v), var(v_k . h)
    W2 = W ** 2; lam2 = S ** 2; K = min(N_PAIRS, P)
    var_h_meas_node = np.maximum(res["ah2"] - res["ah"] ** 2, 0.0).mean(0); var_v_meas_node = np.maximum(res["av2"] - res["av"] ** 2, 0.0).mean(0)
    # the EXACT decomposition of this chain's per-node field variances by W's pairs: the field F_h = V Lambda (U^T v), so the within-chain variance of a_h,j is
    # g_hj^2 (V Lambda C_v Lambda V^T)_jj with C_v the within-chain covariance of the visible projections; its diagonal-in-pairs part sum_k lambda_k^2 V_jk^2 C_kk,
    # the cross terms the rest; the node mean weights pair k by w_h,k = (1 / N_h) sum_j g_hj^2 V_jk^2 (the per-node gains, not their mean)
    Mv = (S[:, None] * Cv) * S[None, :]; Mh = (S[:, None] * Chh) * S[None, :]
    var_h_exact_node = gh ** 2 * ((V @ Mv) * V).sum(1); var_v_exact_node = gv ** 2 * ((U @ Mh) * U).sum(1)
    w_h = (gh[:, None] ** 2 * V ** 2).mean(0); w_v = (gv[:, None] ** 2 * U ** 2).mean(0)                     # (P,)
    var_h_pairs = lam2 * w_h * np.diag(Cv); var_v_pairs = lam2 * w_v * np.diag(Chh)
    base_h_pairs = lam2 * w_h * c0_v; base_v_pairs = lam2 * w_v * c0_h
    sf_h_node = gh ** 2 * ((1 - qv) @ W2); sf_v_node = gv ** 2 * ((1 - qh) @ W2.T)                              # the per-node source-freezing baseline (this chain's q)
    meas = dict(var_h=summ["var_h_mean"], var_v=summ["var_v_mean"], V0_h=summ["V0_h_mean"], V0_v=summ["V0_v_mean"], var_over_V0_h=summ["var_h_mean"] / summ["V0_h_mean"], var_over_V0_v=summ["var_v_mean"] / summ["V0_v_mean"],
                q_v=float(qv.mean()), q_h=float(qh.mean()), Q_over_Q0=summ["Q_over_Q0"], Q0=summ["Q0"], Q_meas_form_over_Q0=summ["Q_meas_form_over_Q0"], Phi_v_over_P_v=summ["Phi_v_over_P_v"], Phi_h_over_P_h=summ["Phi_h_over_P_h"],
                cvh_sv=summ["cvh_sv"], n_modes_cvh=summ["n_modes_cvh"], e_pairs=summ["e_pairs"], gain_h_cv=float(gh.std() / gh.mean()), gain_v_cv=float(gv.std() / gv.mean()))
    landed = (st["node_end"] or {}).get("circuit", {})
    landed_meas = dict(var_over_V0_h=landed.get("var_over_V0_h"), var_over_V0_v=landed.get("var_over_V0_v"), var_h=landed.get("var_h_mean"), var_v=landed.get("var_v_mean"), V0_h=landed.get("V0_h_mean"), V0_v=landed.get("V0_v_mean"),
                       Q_over_Q0=landed.get("Q_over_Q0"), Q_meas_form_over_Q0=landed.get("Q_meas_form_over_Q0"), q_v=landed.get("q_v"), q_h=landed.get("q_h"))
    # (A) the brief's reader: the critical term of the recorded top-8 pairs on the source-freezing baseline. The recorded chi_k of the row's last checkpoint:
    # chiabs (connected, within-well) for every pair, chi (pooled) beside it; the excess over the independent-spin value of var(u_k . v) = c0_k, per node
    rec_chi_v = np.array([er[f"chiabs_p{k + 1}"] for k in range(K)]); rec_chi_h = np.array([er[f"chiabsh_p{k + 1}"] for k in range(K)])
    rec_chi_v_pooled = np.array([er[f"chi_p{k + 1}"] for k in range(K)]); rec_chi_h_pooled = np.array([er[f"chih_p{k + 1}"] for k in range(K)])
    rec_weff = np.array([er[f"weff_p{k + 1}"] for k in range(K)]); rec_sv = np.array([er[f"sv{k + 1}"] for k in range(K)])
    q_rec = None
    if st["node"] is not None:
        q_rec = dict(q_v=np.asarray(st["node"]["q_v"][-1], dtype=float), q_h=np.asarray(st["node"]["q_h"][-1], dtype=float))
    qv_use = q_rec["q_v"] if q_rec else qv; qh_use = q_rec["q_h"] if q_rec else qh
    c0v_rec = (U[:, :K] ** 2).T @ (1 - qv_use); c0h_rec = (V[:, :K] ** 2).T @ (1 - qh_use)
    sfA_h = gh ** 2 * ((1 - qv_use) @ W2); sfA_v = gv ** 2 * ((1 - qh_use) @ W2.T)
    critA_h = (gh[:, None] ** 2 * V[:, :K] ** 2 * (lam2[:K] * np.maximum(rec_chi_v - c0v_rec, 0.0))[None, :]).sum(1)
    critA_v = (gv[:, None] ** 2 * U[:, :K] ** 2 * (lam2[:K] * np.maximum(rec_chi_h - c0h_rec, 0.0))[None, :]).sum(1)
    predA_h = sfA_h + critA_h; predA_v = sfA_v + critA_v
    predA = dict(var_h=float(predA_h.mean()), var_v=float(predA_v.mean()), sf_h=float(sfA_h.mean()), sf_v=float(sfA_v.mean()), crit_h=float(critA_h.mean()), crit_v=float(critA_v.mean()),
                 var_over_V0_h=float(predA_h.mean() / summ["V0_h_mean"]), var_over_V0_v=float(predA_v.mean() / summ["V0_v_mean"]),
                 ratio_to_measured_h=float(predA_h.mean() / summ["var_h_mean"]), ratio_to_measured_v=float(predA_v.mean() / summ["var_v_mean"]),
                 ratio_to_landed_h=(float(predA_h.mean() / landed["var_h_mean"]) if landed.get("var_h_mean") else None), ratio_to_landed_v=(float(predA_v.mean() / landed["var_v_mean"]) if landed.get("var_v_mean") else None),
                 rec_chiabs_v=rec_chi_v.tolist(), rec_chiabs_h=rec_chi_h.tolist(), rec_chi_v_pooled=rec_chi_v_pooled.tolist(), rec_chi_h_pooled=rec_chi_h_pooled.tolist(),
                 c0_v=c0v_rec.tolist(), c0_h=c0h_rec.tolist(), rec_weff=rec_weff.tolist(), rec_sv=rec_sv.tolist(), lam2_top_over_total=float(lam2[:K].sum() / lam2.sum()),
                 q_source="landed node record" if q_rec else "this chain", pair_terms_h=(lam2[:K] * w_h[:K] * np.maximum(rec_chi_v - c0v_rec, 0.0)).tolist(), pair_terms_v=(lam2[:K] * w_v[:K] * np.maximum(rec_chi_h - c0h_rec, 0.0)).tolist())
    # (B) the linear response of the whole ordered map with the state's own per-node exact slopes and the spins' conditional noise <1 - m^2>; the frozen-fraction
    # noise 1 - q beside it; the per-pair linear-response variances u_k^T Cov_v u_k against the measured within-chain C_kk and the recorded chiabs
    slope_h = res["slh"].mean(0); slope_v = res["slv"].mean(0)
    lr = linear_response_full(W, gh, gv, slope_h, slope_v, 1 - m2h, 1 - m2v)
    lrq = linear_response_full(W, gh, gv, slope_h, slope_v, 1 - qh, 1 - qv)
    chi_lr_v = np.einsum("ik,ij,jk->k", U, lr["Cv"], U); chi_lr_h = np.einsum("jk,jl,lk->k", V, lr["Ch"], V)
    predB = dict(var_h=float(lr["var_h"].mean()), var_v=float(lr["var_v"].mean()), var_over_V0_h=float(lr["var_h"].mean() / summ["V0_h_mean"]), var_over_V0_v=float(lr["var_v"].mean() / summ["V0_v_mean"]),
                 ratio_to_measured_h=float(lr["var_h"].mean() / summ["var_h_mean"]), ratio_to_measured_v=float(lr["var_v"].mean() / summ["var_v_mean"]),
                 ratio_to_landed_h=(float(lr["var_h"].mean() / landed["var_h_mean"]) if landed.get("var_h_mean") else None), ratio_to_landed_v=(float(lr["var_v"].mean() / landed["var_v_mean"]) if landed.get("var_v_mean") else None),
                 rho_A=lr["rho_A"], noise_h_mean=float((1 - m2h).mean()), noise_v_mean=float((1 - m2v).mean()), noise_q_h_mean=float((1 - qh).mean()), noise_q_v_mean=float((1 - qv).mean()),
                 var_over_V0_h_qnoise=float(lrq["var_h"].mean() / summ["V0_h_mean"]), var_over_V0_v_qnoise=float(lrq["var_v"].mean() / summ["V0_v_mean"]),
                 chi_lr_v_top=chi_lr_v[:K].tolist(), chi_lr_h_top=chi_lr_h[:K].tolist(), chi_within_v_top=np.diag(Cv)[:K].tolist(), chi_within_h_top=np.diag(Chh)[:K].tolist(),
                 chi_lr_v_bulk_mean=float(chi_lr_v[K:].mean()) if P > K else None, chi_within_v_bulk_mean=float(np.diag(Cv)[K:].mean()) if P > K else None,
                 chi_lr_h_bulk_mean=float(chi_lr_h[K:].mean()) if P > K else None, chi_within_h_bulk_mean=float(np.diag(Chh)[K:].mean()) if P > K else None,
                 G_quadratic_top=summ["gains"]["ord"], G_implied_within_v_top=[float(math.sqrt(max(1 - c / x, 0.0))) if x > 0 else None for c, x in zip(c0_v[:K], np.diag(Cv)[:K])],
                 G_implied_lr_v_top=[float(math.sqrt(max(1 - c / x, 0.0))) if x > 0 else None for c, x in zip(c0_v[:K], chi_lr_v[:K])])
    # the exact decomposition of THIS chain's variance by pair: the top-8 pairs' share of the excess over the source-freezing baseline, the bulk's, the cross terms'
    exc_h = float(var_h_exact_node.mean() - sf_h_node.mean()); exc_v = float(var_v_exact_node.mean() - sf_v_node.mean())
    exact = dict(var_h_exact_mean=float(var_h_exact_node.mean()), var_v_exact_mean=float(var_v_exact_node.mean()), var_h_node_chain=float(var_h_meas_node.mean()), var_v_node_chain=float(var_v_meas_node.mean()),
                 identity_h=float(var_h_exact_node.mean() - var_h_meas_node.mean()), identity_v=float(var_v_exact_node.mean() - var_v_meas_node.mean()),
                 diag_h_sum=float(var_h_pairs.sum()), diag_v_sum=float(var_v_pairs.sum()), cross_h=float(var_h_exact_node.mean() - var_h_pairs.sum()), cross_v=float(var_v_exact_node.mean() - var_v_pairs.sum()),
                 sf_h=float(sf_h_node.mean()), sf_v=float(sf_v_node.mean()), base_diag_h_sum=float(base_h_pairs.sum()), base_diag_v_sum=float(base_v_pairs.sum()),
                 excess_h=exc_h, excess_v=exc_v, excess_h_top8_diag=float((var_h_pairs - base_h_pairs)[:K].sum()), excess_h_bulk_diag=float((var_h_pairs - base_h_pairs)[K:].sum()),
                 excess_v_top8_diag=float((var_v_pairs - base_v_pairs)[:K].sum()), excess_v_bulk_diag=float((var_v_pairs - base_v_pairs)[K:].sum()),
                 share_h_top8=float((var_h_pairs - base_h_pairs)[:K].sum() / exc_h) if abs(exc_h) > 1e-12 else None, share_v_top8=float((var_v_pairs - base_v_pairs)[:K].sum() / exc_v) if abs(exc_v) > 1e-12 else None,
                 chi_within_v_top=np.diag(Cv)[:K].tolist(), chi_within_h_top=np.diag(Chh)[:K].tolist(), chi_pooled_v_top=np.diag(dec["Cv_pooled"])[:K].tolist(), chi_pooled_h_top=np.diag(dec["Ch_pooled"])[:K].tolist(),
                 c0_v_top=c0_v[:K].tolist(), c0_h_top=c0_h[:K].tolist(), lam2_top=lam2[:K].tolist(), lam2_total=float(lam2.sum()), n_pairs=int(P), w_h_top=w_h[:K].tolist(), w_v_top=w_v[:K].tolist(),
                 weff_top=[float(x) for x in weff], var_h_pairs_top=var_h_pairs[:K].tolist(), var_v_pairs_top=var_v_pairs[:K].tolist(), base_h_pairs_top=base_h_pairs[:K].tolist(), base_v_pairs_top=base_v_pairs[:K].tolist(),
                 m2_minus_q_h=float((m2h - qh).mean()), m2_minus_q_v=float((m2v - qv).mean()))
    # the heat from the Gaussian form with the measured and the predicted per-node variances (the chain's per-node means mu)
    Q0 = summ["Q0"]
    heat = dict(measured=summ["Q_over_Q0"], meas_var_form=summ["Q_meas_form_over_Q0"], predA=gaussian_heat(res, gh, gv, predA_h, predA_v, Q0), predB=gaussian_heat(res, gh, gv, lr["var_h"], lr["var_v"], Q0),
                predB_qnoise=gaussian_heat(res, gh, gv, lrq["var_h"], lrq["var_v"], Q0), source_freezing=summ["Q_pred_form_over_Q0"], full_node=summ["Q_full_node_over_Q0"],
                landed_measured=landed.get("Q_over_Q0"), landed_meas_var_form=landed.get("Q_meas_form_over_Q0"))
    out = dict(id=rid, n_v=n_v, nh=n_h, seed=cfg["seed"], dataset=cfg["dataset"], chains=chains, sweeps=sweeps, identity=ident, measured=meas, landed_measured=landed_meas, predA=predA, predB=predB, exact=exact, heat=heat)
    (ROOT / "part2").mkdir(parents=True, exist_ok=True)
    jdump(out, ROOT / "part2" / f"{rid}.json")
    np.savez_compressed(ROOT / "part2" / f"{rid}.npz", Cv_within=Cv, Ch_within=Chh, lam=S, c0_v=c0_v, c0_h=c0_h, chi_lr_v=chi_lr_v, chi_lr_h=chi_lr_h, qv=qv, qh=qh, m2h=m2h, m2v=m2v,
                        var_h_exact_node=var_h_exact_node, var_v_exact_node=var_v_exact_node, var_h_meas_node=var_h_meas_node, var_v_meas_node=var_v_meas_node, predA_h=predA_h, predA_v=predA_v, predB_h=lr["var_h"], predB_v=lr["var_v"])
    print(rid, "meas var/V0 h,v", f"{meas['var_over_V0_h']:.3f} {meas['var_over_V0_v']:.3f}", "landed", landed_meas["var_over_V0_h"], landed_meas["var_over_V0_v"],
          "A", f"{predA['var_over_V0_h']:.3f} {predA['var_over_V0_v']:.3f}", "B", f"{predB['var_over_V0_h']:.3f} {predB['var_over_V0_v']:.3f}", "rhoA", f"{lr['rho_A']:.3f}",
          "exact identity", f"{exact['identity_h']:.1e} {exact['identity_v']:.1e}", "top8 share h,v", exact["share_h_top8"], exact["share_v_top8"], "heat meas/A/B", f"{heat['measured']:.3f} {heat['predA']:.3f} {heat['predB']:.3f}", flush=True)
    return out


def cmd_part2(a):
    rows = a.ids or law2_rows()
    for rid in rows:
        if (ROOT / "part2" / f"{rid}.json").exists() and not a.fresh:
            print("exists", rid); continue
        if not claim(f"part2_{rid}"):
            print("claimed by another lane", rid); continue
        t0 = time.time(); part2_row(rid, chains=a.chains, sweeps=a.sweeps); print(f"  {time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# declare, amend, coord, status
# ---------------------------------------------------------------------------------------------------------------------
def cmd_declare(a):
    p = ROOT / "declared.json"
    if p.exists() and not a.force:
        print("exists", p); return
    d = jload(Path(a.file)); d["declared_at"] = utcnow(); jdump(d, p); print("declared", p, d["declared_at"])


def cmd_amend(a):
    d = jload(ROOT / "declared.json")
    note = dict(at=utcnow(), note=a.note, applies_to=a.applies_to)
    if a.file:
        note["content"] = jload(Path(a.file))
        for k, v in note["content"].items():
            d[k] = v
    d.setdefault("amendments", []).append(note); jdump(d, ROOT / "declared.json"); print("amended", len(d["amendments"]), note["at"])


def cmd_coord(a):
    d = dict(agent="clln_edges_rkm_basisfree_agent",
             task=f"clln-edges E4 (task clln-e4-rkm-basisfree): the basis-free count on the planted rows and the critical term as a prediction; CPU only, single-thread torch lanes on logical cores {a.cores}, no GPU process",
             proc_pattern="e4_rkm_basisfree.py", updated=utcnow(), using=dict(cpu_cores=len(a.cores.split(",")), gpu_procs=0, gpu_note="none: CPU only by the brief"),
             granted_to_peer=dict(cpu_cores=32 - len(a.cores.split(",")), gpu_procs=8, note=f"the standing direction (2026-10-28): the RKM experiments outrank every other job; this task holds cores {a.cores} (coordinator's brief and message 002 of 05:58Z: core 15 added); nothing on 9-11, 25-27 (the 28x28 replica), 17, 18 (effort 2), 0, 2-8, 12-14, 22, 23, 28, 29 (the sibling RKM scouts), 24 (landings)"),
             requests_to_peer=[], marginal_utility="low: two readers on landed rows, about 5 lane-hours; rows costed in results/e4_rkm_basisfree/bench.json")
    jdump(d, COORD); print("coord", COORD)


def cmd_status(a):
    done = sorted((ROOT / "part1").glob("*.json")) if (ROOT / "part1").exists() else []
    print("part1 rows", len([p for p in done if p.name != "part1.json"]))
    for p in done:
        if p.name == "part1.json":
            continue
        r = jload(p); e = r["summaries"][str(r["steps"])]
        print(" ", r["id"], f"{r['seconds']:.0f}s", "count end", e["basis_free"]["n_modes_cvh"], "kink2", (r["summaries"][str(r["target_kinds"]["kink2"])]["basis_free"]["n_modes_cvh"] if r["target_kinds"]["kink2"] else None))
    done2 = sorted((ROOT / "part2").glob("*.json")) if (ROOT / "part2").exists() else []
    print("part2 rows", len(done2))


def main(argv=None):
    install()
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("declare"); p.add_argument("--file", required=True); p.add_argument("--force", action="store_true")
    p = sub.add_parser("amend"); p.add_argument("--note", required=True); p.add_argument("--applies-to", default=""); p.add_argument("--file", default=None)
    sub.add_parser("targets")
    p = sub.add_parser("part1"); p.add_argument("--ids", nargs="*", default=None); p.add_argument("--shapes", nargs="*", default=None); p.add_argument("--seeds", nargs="*", type=int, default=None)
    p.add_argument("--fresh", action="store_true"); p.add_argument("--ok-only", action="store_true"); p.add_argument("--reverse", action="store_true")
    p = sub.add_parser("part2"); p.add_argument("--ids", nargs="*", default=None); p.add_argument("--chains", type=int, default=128); p.add_argument("--sweeps", type=int, default=300); p.add_argument("--fresh", action="store_true")
    p = sub.add_parser("coord"); p.add_argument("--cores", default="16"); sub.add_parser("status")
    sub.add_parser("analyze"); sub.add_parser("figures")
    a = ap.parse_args(argv)
    if a.cmd in ("analyze", "figures"):
        from experiments import e4_rkm_basisfree_analysis as AN
        return (AN.cmd_analyze if a.cmd == "analyze" else AN.cmd_figures)(a)
    return {"declare": cmd_declare, "amend": cmd_amend, "targets": cmd_targets, "part1": cmd_part1, "part2": cmd_part2, "coord": cmd_coord, "status": cmd_status}[a.cmd](a)


if __name__ == "__main__":
    main()
