"""Task clln-e4-rkm-twomode: the heat law's second kink on REAL data (2026-10-28: "keep progressing on all 3"; the dissipation review's
second item; Part AW's follow-up 3, docs/E4_PHASE.md). Part AW found that no protocol orders a second direction on binarized MNIST at (49, 196) or
(196, 784) because a direction orders only when the data's covariance eigenvalue exceeds the visible layer's finite-size critical variance once the
mean direction is removed, and the two removals tried (spin-centering, fixed comparator offsets) either leave the eigenvalues under the bound or pin
the visible layer. This scout looks for a data set and shape where the second (and third) covariance eigenvalue clears the bound with the mean
removed and nothing pinned, by one of three routes, and reads the heat law's second kink there.

Part 0  the spectrum first: binarized MNIST and Fashion-MNIST at 7x7, 14x14 and 28x28 (the collapse scout's loader rule on both: the class-balanced
        600-per-class draw of the training pool with numpy default_rng(4242), pixels / 255 area-pooled, threshold 0.5), the top eight eigenvalues
        of the second-moment matrix (the mean kept), of the covariance (the mean removed, the quantity the trainable-bias route exposes) and of the
        spin-centered twin's covariance (Part AW's protocol b, the route of Part 2), each direction's participation ratio I4 = N sum u^4, against
        the visible layer's finite-size critical variance at beta 0.1 (the thread's beta): the connected within-well peak of Part AA's flat-profile
        reduced chain at (N_v, N_h) (`reduced_chain`, probit machine, beta_h = beta_v = 0.1), corrected by Part AK's participation-ratio law
        chi_peak proportional to I4^(-0.42); and the bias conductance each pixel needs to carry its own mean against the clip (Part Z's
        b = M t / (v0/2 - |t|)).
Part 1  the trainable-bias route: the circuit trained by the published one-sided rule at the 0.1x rate with the visible and hidden biases
        trainable under a bias clip of 0.02 S (`TwinRKM.apply(b_max=)`, Part Z's separate clip; the paper's 8e-3 S as a control arm), the mean kept
        in the data, nothing pinned, nothing centered.
Part 2  the larger-visible-layer route: binarized MNIST 28x28 (N_v 784) with the mean removed by spin-centering (Part AW's protocol b, a DECLARED
        PREPROCESSING OF THIS SCOUT ONLY, labelled in every file) at N_h 196 and 784.
Readings (every row): Part AW's recording chain at every chi checkpoint (the heat, its linearized part, the flips, the per-pair energies and chi,
        the basis-free singular values and count, the per-node record, the uniform-gain companion), the bias norms and their alignment with the
        data mean, the chains' visible frozen fraction along the mean direction, W snapshots at every change of the basis-free count. Every
        parameter is trained by the published one-sided contrastive rule and nothing else (the biases are the paper's own, trained by the same rule).

Commands (results under results/e4_rkm_twomode/): data, bound, bench, declare, amend, rows, run, queue, analyze, figures, coord, status.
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
from experiments import e4_rkm_mnist_law as ML  # noqa: E402
from experiments import e4_rkm_mnist_law_2 as ML2  # noqa: E402
from experiments import e4_rkm_mnist_law_3 as ML3  # noqa: E402
from experiments import e4_rkm_noneq as NQ  # noqa: E402

EXP = "e4_rkm_twomode"
ROOT = results_dir(EXP)
COORD = Path("coord/clln_edges_rkm_twomode_agent.json")
utcnow, jdump, jload, log = base.utcnow, base.jdump, base.jload, base.log
N_PAIRS = ML.N_PAIRS
E_ON = ML.E_ON
BETA = 0.1
IPR_EXP = -0.42                          # Part AK: the connected within-well peak falls as the pattern's I4 to this power (beta 0.1)
C_REAL = 0.28                            # Part AM / AR / AS: the connected within-well constant per sqrt(N_layer) on real data (the mean mode, N IPR 1.35)
FLIP_SEED = ML3.FLIP_SEED
# the sets (the collapse scout's rule on both sources; the spin-centered twins are a DECLARED PREPROCESSING OF THIS SCOUT ONLY)
NEW_DATASETS = {
    "mnist28": dict(kind="mnist", pool=1, n_v=784),
    "fashion7": dict(kind="mnist", pool=4, n_v=49, source="fashion"),
    "fashion14": dict(kind="mnist", pool=2, n_v=196, source="fashion"),
    "fashion28": dict(kind="mnist", pool=1, n_v=784, source="fashion"),
    "mnist28s": dict(kind="mnist", pool=1, n_v=784, spin_centered=True, base="mnist28", flip_seed=FLIP_SEED),
    "fashion7s": dict(kind="mnist", pool=4, n_v=49, spin_centered=True, base="fashion7", flip_seed=FLIP_SEED, source="fashion"),
    "fashion14s": dict(kind="mnist", pool=2, n_v=196, spin_centered=True, base="fashion14", flip_seed=FLIP_SEED, source="fashion"),
    "fashion28s": dict(kind="mnist", pool=1, n_v=784, spin_centered=True, base="fashion28", flip_seed=FLIP_SEED, source="fashion"),
}
ALL_SETS = ("mnist7", "mnist14", "mnist28", "fashion7", "fashion14", "fashion28")
# the arms: the circuit under the published one-sided rule with the biases trainable under a separate clip (None = the paper's single 8e-3 S clip)
NEW_ARMS = {
    "paper_b20": dict(model="rkm", law="linear", form="binarized", rule="local", bias_clip=0.02),
    "paper_b8": dict(model="rkm", law="linear", form="binarized", rule="local", bias_clip=None),
    "paper_b100": dict(model="rkm", law="linear", form="binarized", rule="local", bias_clip=0.1),
    "paper_b300": dict(model="rkm", law="linear", form="binarized", rule="local", bias_clip=0.3),
}
RATE = ML2.RATE_FACTOR * C.SCOUT_RATES["paper"]          # 0.1x the collapse scout's sized rate (Parts AF, AL, AW)
STEPS = ML3.STEPS3                                        # 150000 by default; the plan sets each row's budget
CHI_SCHEDULE = ML3.CHI_SCHEDULE3                          # [(1000, 20), (10000, 100), (50000, 500), (150000, 1250)]
_ORIG = {}


def install():
    """Part AW's machinery (and the scouts' under it) moved to this task's root; the new sets and the bias-clip arms registered."""
    if _ORIG:
        return
    ML3.install()
    _ORIG.update(B_ROOT=B.ROOT, C_ROOT=C.ROOT, C_COORD=C.COORD, Dz_ROOT=Dz.ROOT, NQ_ROOT=NQ.ROOT, ML_ROOT=ML.ROOT, ML_COORD=ML.COORD, ML2_ROOT=ML2.ROOT, ML3_ROOT=ML3.ROOT, ML3_COORD=ML3.COORD,
                 DATASETS=dict(C.DATASETS), ARMS=dict(C.ARMS), build_dataset=C.build_dataset)
    B.ROOT = ROOT; C.ROOT = ROOT; C.COORD = COORD; Dz.ROOT = ROOT; NQ.ROOT = ROOT; ML.ROOT = ROOT; ML.COORD = COORD; ML2.ROOT = ROOT; ML3.ROOT = ROOT; ML3.COORD = COORD
    C.DATASETS.update(NEW_DATASETS); C.ARMS.update(NEW_ARMS)
    C.build_dataset = build_dataset


def restore():
    if not _ORIG:
        return
    B.ROOT = _ORIG["B_ROOT"]; C.ROOT = _ORIG["C_ROOT"]; C.COORD = _ORIG["C_COORD"]; Dz.ROOT = _ORIG["Dz_ROOT"]; NQ.ROOT = _ORIG["NQ_ROOT"]
    ML.ROOT = _ORIG["ML_ROOT"]; ML.COORD = _ORIG["ML_COORD"]; ML2.ROOT = _ORIG["ML2_ROOT"]; ML3.ROOT = _ORIG["ML3_ROOT"]; ML3.COORD = _ORIG["ML3_COORD"]
    C.build_dataset = _ORIG["build_dataset"]
    for k in list(C.DATASETS):
        if k not in _ORIG["DATASETS"]:
            del C.DATASETS[k]
    for k in list(C.ARMS):
        if k not in _ORIG["ARMS"]:
            del C.ARMS[k]
    _ORIG.clear()
    ML3.restore()


# ---------------------------------------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------------------------------------
def build_dataset(name):
    """Part AW's builder (the collapse scout's MNIST rule and the spin-centered twins) plus the Fashion-MNIST sets by the same rule: the
    second-dataset loader (`data.load_images("fashion", pool)`), the class-balanced 600-per-class draw of the training pool with numpy
    default_rng(4242), threshold 0.5 on the pooled pixels / 255."""
    spec = C.DATASETS[name]
    if spec.get("source") != "fashion" or spec.get("spin_centered"):
        return ML3.build_dataset(name)
    from clln_edges import data as cd
    d = cd.load_images("fashion", pool=spec["pool"])
    x, y = d[0], d[1]; pool_idx = d.train_pool
    rng = np.random.default_rng(C.DATA_SEED)
    idx = np.sort(np.concatenate([rng.choice(pool_idx[y[pool_idx] == c], C.PER_CLASS, replace=False) for c in range(10)]))
    s = np.where(x[idx] > C.MNIST_THRESHOLD, 1.0, -1.0).astype(np.float64)
    return dict(spins=s, indices=idx, labels=y[idx], preprocessing=np.array("Fashion-MNIST by the collapse scout's rule: pixels / 255 area-pooled, threshold 0.5, the class-balanced 600-per-class draw of the training pool (numpy default_rng(4242))"))


def ipr(u):
    """The participation ratio of a unit vector, N sum u^4 (1 for a flat pattern)."""
    u = np.asarray(u, float); return float(u.size * (u ** 4).sum() / max((u ** 2).sum() ** 2, 1e-300))


def spectrum_row(name, K=8):
    D = C.get_data(name); S = D["spins"]; n, N = S.shape
    m = S.mean(0); mean_dir = m / max(np.linalg.norm(m), 1e-30)
    ce, cm = D["cov_eig"], D["cov_modes"]; se, sm = D["eig"], D["modes"]
    row = dict(n_samples=int(n), n_v=int(N), frac_on=float((S > 0).mean()), mean_sq_per_pixel=float((m ** 2).mean()), n_constant_pixels=int((np.abs(m) > 0.999).sum()),
               second_moment_eig_top8=se[:K].tolist(), second_moment_mode1_vs_mean=float(abs(sm[:, 0] @ mean_dir)),
               cov_eig_top8=ce[:K].tolist(), cov_eig_median=float(np.median(ce)), cov_ipr_top8=[ipr(cm[:, j]) for j in range(K)],
               cov_modes_vs_mean=[float(abs(cm[:, j] @ mean_dir)) for j in range(K)], mean_ipr=ipr(mean_dir),
               preprocessing=str(D["preprocessing"]) if "preprocessing" in D else "the collapse scout's binarization (pixels / 255 area-pooled, threshold 0.5)")
    if "flip_mask" in D:
        row["flipped_fraction"] = float(D["flip_mask"].mean())
    return row


def cmd_data(a):
    import hashlib
    rep = {}
    for name in list(ALL_SETS) + [s + "s" for s in ALL_SETS]:
        row = spectrum_row(name); p = C.data_path(name); row["sha256"] = hashlib.sha256(open(p, "rb").read()).hexdigest(); row["path"] = str(p)
        rep[name] = row
        print(name, "N_v", row["n_v"], "on", f"{row['frac_on']:.3f}", "2nd-moment", [round(x, 1) for x in row["second_moment_eig_top8"][:4]],
              "cov", [round(x, 2) for x in row["cov_eig_top8"]], "ipr", [round(x, 1) for x in row["cov_ipr_top8"][:4]], "bulk", round(row["cov_eig_median"], 2))
    jdump(rep, ROOT / "data" / "data_report.json")


# ---------------------------------------------------------------------------------------------------------------------
# the bound: the visible layer's finite-size critical variance (the connected within-well peak of the flat reduced chain), the IPR correction,
# and the bias each pixel needs to carry its own mean
# ---------------------------------------------------------------------------------------------------------------------
def flat_bound(n_v, n_h, beta=BETA, n_grid=801):
    """Part AA's flat-profile reduced chain of the probit two-temperature machine at (N_v, N_h), beta_h = beta_v = beta: the connected
    within-well peak of each layer over a gain grid around the onset (the Landau constant times sqrt(N_layer) at this size)."""
    from experiments import e4_fss_width as FW
    gg = np.concatenate([np.linspace(0.85, 0.98, 14), np.linspace(0.985, 1.06, 31), np.linspace(1.07, 1.25, 19)])
    rc = FW.reduced_chain("probit", n_v, n_h, beta, beta, np.ones(n_v), np.ones(n_h), gg, n_grid=n_grid)
    out = {}
    for layer, n in (("v", n_v), ("h", n_h)):
        y = np.array([r[layer]["chiabs"] for r in rc["rows"]]); yf = np.array([r[layer]["chi"] for r in rc["rows"]])
        pk = FW.curve_peaks(gg, y); pkf = FW.curve_peaks(gg, yf)
        out[layer] = dict(chiabs_peak=pk["peak"], g_at_peak=pk["g_at_peak"], chi_full_peak=pkf["peak"], constant_per_sqrtN=pk["peak"] / math.sqrt(n), n=n)
    return out


def bias_needed(name, nh, seed=0, M_clip=ML3.M_CLIP):
    """Per pixel, the offset that carries its data mean (t_i = sigma_t,v sqrt 2 erfinv(m_i), |m| clipped at M_clip) and the bias conductance that
    gives it at the init W, a_i = M_i |t_i| / (v0/2 - |t_i|) with M_i = sum_j |W_ij| + g_leak (Part Z's rule), against the candidate clips."""
    D = C.get_data(name); S = dict(C.SETTING); n_v = S_nv = D["spins"].shape[1]
    m = C.make_rkm(n_v, nh, seed, "cpu", S)
    ms = np.clip(D["spins"].mean(0), -M_clip, M_clip)
    sig_v = m.sigma_t(nh, "v")
    t = sig_v * math.sqrt(2.0) * erfinv(ms)
    M0 = m.W.abs().sum(1).numpy() + m.cfg.g_leak
    a_need = M0 * np.abs(t) / (m.half - np.abs(t))
    out = dict(dataset=name, nh=int(nh), sigma_t_v_V=float(sig_v), M_v_init_mean_S=float(M0.mean()), t_rms_V=float(np.sqrt((t ** 2).mean())), t_max_V=float(np.abs(t).max()),
               a_need_median_S=float(np.median(a_need)), a_need_q90_S=float(np.quantile(a_need, 0.9)), a_need_max_S=float(a_need.max()))
    for clip in (8e-3, 0.02, 0.1, 0.3):
        out[f"frac_pixels_over_{clip:g}S"] = float((a_need > clip).mean())
        shift = m.half * clip / (M0 + clip)
        out[f"shift_at_{clip:g}S_over_sigma_t"] = float((shift / sig_v).mean())
    return out


def cmd_bound(a):
    shapes = [tuple(int(x) for x in s.split(",")) for s in a.shapes]
    rep = jload(ROOT / "data" / "bound.json") if (ROOT / "data" / "bound.json").exists() else {"flat": {}, "bias": {}}
    for nv, nh in shapes:
        key = f"{nv},{nh}"
        if key not in rep["flat"] or a.fresh:
            t0 = time.time(); rep["flat"][key] = flat_bound(nv, nh); rep["flat"][key]["seconds"] = time.time() - t0
        f = rep["flat"][key]
        print(f"flat bound ({nv}, {nh}): visible chiabs peak {f['v']['chiabs_peak']:.2f} = {f['v']['constant_per_sqrtN']:.3f} sqrt(N_v) at g {f['v']['g_at_peak']:.3f}; hidden {f['h']['chiabs_peak']:.2f} = {f['h']['constant_per_sqrtN']:.3f} sqrt(N_h) ({f.get('seconds', 0):.0f}s)")
    for name in a.sets:
        for nh in a.nh:
            key = f"{name}_h{nh}"
            rep["bias"][key] = bias_needed(name, nh)
            r = rep["bias"][key]
            print(f"bias needed {key}: sigma_t,v {r['sigma_t_v_V']:.3f} V, M_v init {r['M_v_init_mean_S']:.3f} S, a median {r['a_need_median_S']:.3f} S, q90 {r['a_need_q90_S']:.3f}, max {r['a_need_max_S']:.3f}; "
                  f"over 0.02 S: {r['frac_pixels_over_0.02S']:.2f}, over 0.1 S: {r['frac_pixels_over_0.1S']:.2f}, over 0.3 S: {r['frac_pixels_over_0.3S']:.2f}")
    jdump(rep, ROOT / "data" / "bound.json")


def bound_table(rep_data, rep_bound, sets=ALL_SETS, K=4):
    """Per set and candidate shape: the data's eigenvalues (covariance; spin-centered covariance) against the visible bound, flat and IPR-corrected."""
    rows = []
    for name in sets:
        d = rep_data[name]; ds = rep_data.get(name + "s"); nv = d["n_v"]
        for key, f in rep_bound["flat"].items():
            fv, fh = (int(x) for x in key.split(","))
            if fv != nv:
                continue
            Bflat = f["v"]["chiabs_peak"]
            for j in range(K):
                lam = d["cov_eig_top8"][j]; I4 = d["cov_ipr_top8"][j]; Bipr = Bflat * I4 ** IPR_EXP
                r = dict(set=name, n_v=nv, n_h=fh, k=j + 1, lam_cov=lam, ipr=I4, bound_flat=Bflat, bound_ipr=Bipr, margin_flat=lam / Bflat, margin_ipr=lam / Bipr)
                if ds:
                    lam_s = ds["cov_eig_top8"][j]; I4s = ds["cov_ipr_top8"][j]; Bs = Bflat * I4s ** IPR_EXP
                    r.update(lam_spincentered=lam_s, ipr_spincentered=I4s, bound_ipr_spincentered=Bs, margin_spincentered_flat=lam_s / Bflat, margin_spincentered_ipr=lam_s / Bs)
                rows.append(r)
    return rows


# ---------------------------------------------------------------------------------------------------------------------
# the rows: Part AW's ProtoRun with the separate bias clip, the bias readings and the mean-direction frozen fraction
# ---------------------------------------------------------------------------------------------------------------------
class TwoModeRun(ML3.ProtoRun):
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.bias_clip = self.spec.get("bias_clip", None)
        self.mean_dir = self.D["mean"] / max(np.linalg.norm(self.D["mean"]), 1e-30)
        self.config["twomode"] = dict(bias_clip_S=self.bias_clip, bias_clip_note=("the paper's single 8e-3 S clip on W and both biases" if self.bias_clip is None else
                                                                                   f"W clipped at 8e-3 S, the two bias vectors clipped at {self.bias_clip:g} S (TwinRKM.apply(b_max=), Part Z)"),
                                      rate=self.rate, rate_factor=ML2.RATE_FACTOR, steps=self.steps, chi_schedule=self.setting["chi_schedule"],
                                      preprocessing=self.config["mnist_law_3"]["preprocessing"], mean_kept=not bool(C.DATASETS[self.dataset].get("spin_centered", False)),
                                      rule="the published one-sided contrastive rule on W, a, b (the biases trained by the same rule at the same rate); nothing else trained")
        jdump(self.config, self.dir / "config.json")

    def update(self):
        m = self.model
        if self.is_rbm:
            return super().update()
        xb = self.minibatch(); yd = m.data_hidden(xb, self.gen)
        sd = m.pair_stats_from_samples(xb, yd)
        self.x_free, self.y_free = m.gibbs(self.x_free, self.k, self.gen)
        sf = m.pair_stats_from_samples(self.x_free, self.y_free)
        s = m.sgn(m.W); sa, sb = m.sgn(m.a), m.sgn(m.b)
        m.apply(-self.rate * s * (sd["d2"] - sf["d2"]), -self.rate * sa * (sd["da2"] - sf["da2"]), -self.rate * sb * (sd["db2"] - sf["db2"]), b_max=self.bias_clip)

    def chi_and_tau(self, U, k, V=None):
        out = super().chi_and_tau(U, k, V)
        m = self.model; ex = self._extra
        a = m.a.detach().cpu().numpy(); b = m.b.detach().cpu().numpy(); clip = 8e-3 if self.bias_clip is None else self.bias_clip
        ex.update(a_absmax_S=float(np.abs(a).max()), b_absmax_S=float(np.abs(b).max()), a_frac_at_clip=float((np.abs(a) >= 0.999 * clip).mean()), b_frac_at_clip=float((np.abs(b) >= 0.999 * clip).mean()),
                  a_rms_S=float(np.sqrt((a ** 2).mean())), b_rms_S=float(np.sqrt((b ** 2).mean())))
        # the bias as an offset: the visible comparator's shift (v0/2) a / (M + |a|) in units of sigma_t,v, and its correlation with the offset the mean needs
        M_v = m.W.abs().sum(1).detach().cpu().numpy() + np.abs(a) + m.cfg.g_leak
        shift = m.half * a / M_v; sig_v = m.sigma_t(self.nh, "v")
        ms = np.clip(self.D["spins"].mean(0), -ML3.M_CLIP, ML3.M_CLIP); t_need = sig_v * math.sqrt(2.0) * erfinv(ms)
        ex.update(a_shift_rms_sigma_t=float(np.sqrt((shift ** 2).mean()) / sig_v), a_shift_corr_mean_offset=float(np.corrcoef(shift, t_need)[0, 1]) if (shift.std() > 0 and t_need.std() > 0) else 0.0,
                  a_shift_over_need=float((shift @ t_need) / max(t_need @ t_need, 1e-30)))
        # the chains' frozen fraction along the data mean direction (spin units) and the mean's reproduction by the chains
        if hasattr(self, "_last_vc"):
            vc = self._last_vc
            ex.update(q_mean_dir=float(((vc @ self.mean_dir) ** 2).mean()), chain_mean_vs_data_mean_cos=float(np.dot(vc.mean(0), self.D["mean"]) / max(np.linalg.norm(vc.mean(0)) * np.linalg.norm(self.D["mean"]), 1e-30)),
                      chain_mean_residual_rms=float(np.sqrt(((vc.mean(0) - self.D["mean"]) ** 2).mean())))
        return out


class TwoModeRunRec(TwoModeRun):
    """The same with the recording chain's visible time means caught for the mean-direction readings (the first run_chain call of a checkpoint is
    the recording chain's)."""
    def chi_and_tau(self, U, k, V=None):
        orig = Q.run_chain; calls = []

        def catch(ch, v0, n, gen, **kw):
            rec = orig(ch, v0, n, gen, **kw)
            if not calls and rec.v_cmean is not None:
                calls.append(1); self._last_vc = rec.v_cmean.numpy()
            return rec
        Q.run_chain = catch
        try:
            return super().chi_and_tau(U, k, V)
        finally:
            Q.run_chain = orig


def shape_of(shape):
    ds, nh = shape.rsplit("_h", 1)
    return ds, int(nh)


def rates():
    return {ds: {arm: RATE for arm in list(C.ARMS)} for ds in list(C.DATASETS)}


def chi_schedule_for(steps):
    sched = [(u, e) for (u, e) in CHI_SCHEDULE if u <= steps]
    if not sched or sched[-1][0] < steps:
        sched.append((steps, CHI_SCHEDULE[min(len(sched), len(CHI_SCHEDULE) - 1)][1]))
    return sched


def make_run(shape, arm, seed, steps=None, tag="", protocol="", chi_schedule=None, every=25):
    ds, nh = shape_of(shape); steps = steps or STEPS
    S = ML2.run_setting(ds, nh, steps=steps, chi_schedule=chi_schedule or chi_schedule_for(steps))
    return TwoModeRunRec(ds, arm, nh, seed, "cpu", S, rates(), steps=steps, tag=tag, every=every, companion_every=ML2.COMPANION_EVERY.get(nh, 1), protocol=protocol)


def row_list():
    d = jload(ROOT / "declared.json") if (ROOT / "declared.json").exists() else {}
    return [tuple(r) for r in (d.get("plan", {}).get("rows") or [])]


def cmd_rows(a):
    print("\n".join(" ".join(str(x) for x in r) for r in row_list()))


def cmd_run(a):
    r = make_run(a.shape, a.arm, a.seed, steps=a.steps, tag=a.tag, protocol=a.protocol)
    if (r.dir / "log.txt").exists() and "done" in open(r.dir / "log.txt").read() and not a.fresh:
        print("exists", r.id); return
    r.train()


def cmd_bench(a):
    out = jload(ROOT / "bench.json") if (ROOT / "bench.json").exists() else {}
    for shape, arm in zip(a.shapes, a.arms):
        t0 = time.time()
        r = make_run(shape, arm, 0, steps=a.steps, tag="bench", protocol="bench", chi_schedule=[(a.steps, a.chi_every)])
        r.train()
        rows = [x for x in r.metrics if "t_rec" in x]; t_rec = float(np.mean([x["t_rec"] for x in rows])); t_unif = float(np.mean([x.get("t_unif", 0.0) for x in rows]))
        dt = time.time() - t0; per_upd = (dt - sum(x["t_rec"] for x in rows)) / a.steps
        n_full = sum((u - (CHI_SCHEDULE[i - 1][0] if i else 0)) // e for i, (u, e) in enumerate(CHI_SCHEDULE))
        est = dict(**{f"min_at_{s}": (per_upd * s + t_rec * len(chi_schedule_for(s)) * 0 + t_rec * sum((u - (chi_schedule_for(s)[i - 1][0] if i else 0)) // e for i, (u, e) in enumerate(chi_schedule_for(s)))) / 60 for s in (20000, 50000, 150000)})
        out[f"{shape}_{arm}"] = dict(seconds=dt, steps=a.steps, n_chi=len(rows), t_rec_mean=t_rec, t_unif_mean=t_unif, per_update_s=per_upd, n_checkpoints_full=int(n_full), estimates=est, generated=utcnow())
        print(shape, arm, json.dumps(out[f"{shape}_{arm}"], default=float))
    jdump(out, ROOT / "bench.json")


def cmd_queue(a):
    """One lane: claim rows of the plan in order (mkdir claims), run each with its own budget."""
    lane = a.lane
    for row in row_list():
        shape, arm, seed, steps, protocol = row[0], row[1], int(row[2]), int(row[3]), row[4]
        rid = C.run_id(shape_of(shape)[0], arm, shape_of(shape)[1], seed, protocol)
        key = ROOT / "claims" / rid
        try:
            key.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            continue
        (key / "lane").write_text(f"{lane} {os.getpid()} {utcnow()}\n")
        t0 = time.time(); print(f"[{utcnow()}] lane {lane} start {rid} steps {steps}", flush=True)
        r = make_run(shape, arm, seed, steps=steps, tag=protocol, protocol=protocol)
        if (r.dir / "log.txt").exists() and "done" in open(r.dir / "log.txt").read():
            print(f"[{utcnow()}] lane {lane} exists {rid}", flush=True); continue
        r.train()
        print(f"[{utcnow()}] lane {lane} done {rid} {time.time() - t0:.0f}s", flush=True)
        cmd_coord(None)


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
    d.update(agent="clln_edges_rkm_twomode_agent", proc_pattern="e4_rkm_twomode.py", updated=utcnow(),
             task="clln-edges E4 (task clln-e4-rkm-twomode): the heat law's second kink on real data; CPU only, two single-thread torch lanes on logical cores 22 and 23, no GPU process",
             using=dict(cpu_cores=2, gpu_procs=0, gpu_note="none: CPU only by the brief"),
             granted_to_peer=dict(cpu_cores=30, gpu_procs=8, note="the standing direction (2026-10-28): the RKM experiments outrank every other job; this task holds cores 22 and 23 only; the pace rules are suspended for this scout by the RKM priority"),
             requests_to_peer=[], marginal_utility="moderate: effort 4's RKM heat law on real data (the two-mode test); rows costed in results/e4_rkm_twomode/bench.json",
             finished_rows=len(finished_rows()), planned_rows=len(row_list()))
    jdump(d, COORD)


def cmd_status(a):
    rows = row_list(); done = finished_rows()
    for row in rows:
        shape, arm, seed, steps, protocol = row[0], row[1], int(row[2]), int(row[3]), row[4]
        rid = C.run_id(shape_of(shape)[0], arm, shape_of(shape)[1], seed, protocol)
        st = "done" if rid in done else ("claimed" if (ROOT / "claims" / rid).exists() else "queued")
        last = ""
        p = ROOT / "runs" / rid / "log.txt"
        if p.exists():
            lines = open(p).read().strip().splitlines(); last = lines[-1][:150] if lines else ""
        print(f"{st:8s} {rid:45s} {last}")


def main(argv=None):
    install()
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("data")
    s = sub.add_parser("bound"); s.add_argument("--shapes", nargs="*", default=["49,196", "196,196", "196,784", "784,196", "784,784"]); s.add_argument("--sets", nargs="*", default=[]); s.add_argument("--nh", nargs="*", type=int, default=[196, 784]); s.add_argument("--fresh", action="store_true")
    s = sub.add_parser("bench"); s.add_argument("--shapes", nargs="+"); s.add_argument("--arms", nargs="+"); s.add_argument("--steps", type=int, default=300); s.add_argument("--chi-every", type=int, default=100)
    s = sub.add_parser("declare"); s.add_argument("--input", required=True)
    s = sub.add_parser("amend"); s.add_argument("--input", required=True)
    sub.add_parser("rows")
    s = sub.add_parser("run"); s.add_argument("--shape", required=True); s.add_argument("--arm", default="paper_b20"); s.add_argument("--seed", type=int, default=0); s.add_argument("--steps", type=int, default=None); s.add_argument("--tag", default=""); s.add_argument("--protocol", default=""); s.add_argument("--fresh", action="store_true")
    s = sub.add_parser("queue"); s.add_argument("--lane", default="22")
    sub.add_parser("coord"); sub.add_parser("status")
    s = sub.add_parser("analyze"); s = sub.add_parser("figures")
    a = ap.parse_args(argv)
    if a.cmd in ("analyze", "figures"):
        from experiments import e4_rkm_twomode_analysis as AN
        return (AN.cmd_analyze if a.cmd == "analyze" else AN.cmd_figures)(a)
    return {"data": cmd_data, "bound": cmd_bound, "bench": cmd_bench, "declare": cmd_declare, "amend": cmd_amend, "rows": cmd_rows, "run": cmd_run, "queue": cmd_queue,
            "coord": cmd_coord, "status": cmd_status}[a.cmd](a)


if __name__ == "__main__":
    main()
