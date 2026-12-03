"""Task clln-e4-layer-asymmetry (effort 4, the "experiment number 3"): does layer asymmetry r = N_h / N_v, which in the binarized
Kirchhoff machine also sets the ratio of the two layers' temperatures, help LEARNING, and which ratio should a two-temperature machine use?

What is reused. Part AF's MNIST heat-law row (experiments/e4_rkm_mnist_law.py: the collapse scout's binarized MNIST 7x7 / 14x14 6000-image
subset, the circuit `paper` (rkm.TwinRKM, PCD-1 product rule at 1.275e-5) and the one-temperature control `rbm_1t` (rkm.ProbitRBM with equal
probit gains, the same geometry and the same two-sweep loop gain at the init), the recording chain at every chi checkpoint with the entropy
production, heat, flips, ordered energies and frozen fractions), the basis-free count of Part AL (e4_rkm_mnist_law_2.basis_free_count), and the
generative-sigma scout's scoring (branch scout/clln-e4-generative-sigma, experiments/e4_generative_sigma.py: class occupancy through a digital
classifier, KL to uniform, nearest-training Hamming distance, label change rate, class IACT; copied here with provenance in `score`).

What is added. (i) Rows at every ratio r in {1/4, 1/2, 1, 2, 4, 8, 16} on mnist7 (N_v 49, N_h 12 to 784) and the equal-edge partners on mnist14
(N_v 196, N_h 49 and 196), trained to 120000 updates (Part AF's chi schedule to 30000, then every 2000), the weights (W, a, b) stored at the
snapshot steps SNAPS (untracked npz); the shapes N_h 49, 196, 784 on mnist7 and 49, 196 on mnist14 at seeds 0 to 2 replay Part AF's landed rows bit
for bit to 30000 updates (the added columns draw no random number). (ii) `evaluate`: at every snapshot, on the held-out VALIDATION images (the
6000-image class-balanced split outside the training pool; the 10k test is never read): reconstruction (the expected pixel mismatch after one
v -> h -> v pass, 4 hidden draws), the linear probe (multinomial logistic regression on the hidden conditional means E[h | v] of the 6000 training
images, read on validation; the same probe on the raw spins as the baseline), and generation (256 chains from uniform random starts, 500 burn-in and
2000 recorded sweeps of the machine's own block Gibbs chain): class coverage and KL to uniform through a digital MLP on the same binarization,
nearest-training Hamming distance, the rms errors of the pixel means and pixel-pair correlations against the training data, label change rate,
class IACT, the mean-mode magnetization's IACT and sign hops, and the stationary entropy production of the chain.

Commands (results under results/e4_layer_asymmetry/): data, classifier, bench, declare, amend, rows, job (train + evaluate one row), train, evaluate,
analyze, figures, coord, status.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clln_edges import rkm  # noqa: E402
from clln_edges import rkm_noneq as Q  # noqa: E402
from clln_edges.paths import results_dir  # noqa: E402
from experiments import e4_rkm_bachtis as B  # noqa: E402
from experiments import e4_rkm_collapse as C  # noqa: E402
from experiments import e4_rkm_disorder as Dz  # noqa: E402
from experiments import e4_rkm_mnist_law as ML  # noqa: E402
from experiments import e4_rkm_noneq as NQ  # noqa: E402

EXP = "e4_layer_asymmetry"
ROOT = results_dir(EXP)
LANDED = results_dir("e4_rkm_mnist_law")
COORD = Path("coord/clln_edges_e4_layer_asymmetry.json")
utcnow, jdump, jload, log = ML.utcnow, ML.jdump, ML.jload, ML.log

NV7, NV14 = 49, 196
SHAPES = {f"m7_h{nh}": ("mnist7", nh) for nh in (12, 25, 49, 98, 196, 392, 784)}
SHAPES.update({"m14_h49": ("mnist14", 49), "m14_h196": ("mnist14", 196)})
ARMS = ("paper", "rbm_1t")
SEEDS = (0, 1, 2)
STEPS = 120000
STEPS_LANDED = 30000
CHI_SCHEDULE = [tuple(x) for x in ML.CHI_SCHEDULE] + [(STEPS, 2000)]
SNAPS = (0, 30, 100, 300, 1000, 1875, 3000, 3750, 7500, 10000, 15000, 30000, 58800, 60000, 120000)
RATE_BRACKET = {"r0p3": 0.3, "r3": 3.0}          # Part 3: the rate bracket (paper, seed 0, 30000 updates, ratios 1 to 16)
E_ON = 0.02
# generation
G_CH, G_BURN, G_REC = 256, 500, 1000
GEN_SNAPS = (0, 300, 1875, 3000, 3750, 7500, 15000, 30000, 58800, 60000, 120000)   # generation at these snapshots only (the M2 readings and the curve)
_ORIG = {}


def install():
    """Part AF's machinery moved to this task's root (its own install() chain first)."""
    if _ORIG:
        return
    ML.install()
    _ORIG.update(B_ROOT=B.ROOT, C_ROOT=C.ROOT, C_COORD=C.COORD, Dz_ROOT=Dz.ROOT, NQ_ROOT=NQ.ROOT)
    B.ROOT = ROOT; C.ROOT = ROOT; C.COORD = COORD; Dz.ROOT = ROOT; NQ.ROOT = ROOT


def restore():
    if not _ORIG:
        return
    B.ROOT = _ORIG["B_ROOT"]; C.ROOT = _ORIG["C_ROOT"]; C.COORD = _ORIG["C_COORD"]; Dz.ROOT = _ORIG["Dz_ROOT"]; NQ.ROOT = _ORIG["NQ_ROOT"]
    _ORIG.clear()
    ML.restore()


def ratio_of(shape):
    ds, nh = SHAPES[shape]
    return nh / C.DATASETS[ds]["n_v"]


def compute_matched_steps(shape):
    """The equal-compute readings (edge-updates N_v N_h T fixed): anchor A = the (49, 49) machine at 30000 updates, anchor B = at 120000 updates,
    T = anchor * 49^2 / (N_v N_h), the nearest stored snapshot (only those inside the budget)."""
    ds, nh = SHAPES[shape]; nv = C.DATASETS[ds]["n_v"]; out = {}
    for name, T0 in (("A", 30000), ("B", 120000)):
        T = T0 * NV7 * NV7 / (nv * nh)
        if T <= STEPS * 1.03:
            s = min(SNAPS, key=lambda x: abs(x - T)); out[name] = dict(target=T, snap=int(s))
    return out


def run_setting(ds, nh, steps=STEPS):
    return ML.run_setting(ds, nh, steps=steps, chi_schedule=CHI_SCHEDULE if steps > STEPS_LANDED else ML.CHI_SCHEDULE)


def get_rates(mult=1.0):
    r = ML.get_rates()
    return {ds: {arm: v * mult for arm, v in d.items()} for ds, d in r.items()}


# ---------------------------------------------------------------------------------------------------------------------
# the training row
# ---------------------------------------------------------------------------------------------------------------------
class Run(ML.Run):
    """Part AF's row with the weights stored at SNAPS and the basis-free count added at every chi checkpoint."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.snap_dir = self.dir / "snaps"; self.snap_dir.mkdir(exist_ok=True)
        self._t = 0
        self.config["layer_asymmetry"] = dict(snaps=[s for s in SNAPS if s <= self.steps], ratio=self.nh / self.n_v, edges=self.n_v * self.nh)
        jdump(self.config, self.dir / "config.json")

    def snap(self, step):
        m = self.model
        np.savez(self.snap_dir / f"W_{step:06d}.npz", W=m.W.detach().cpu().double().numpy(), a=m.a.detach().cpu().double().numpy(),
                 b=m.b.detach().cpu().double().numpy(), step=step)

    def update(self):
        super().update(); self._t += 1
        if self._t in SNAPS:
            self.snap(self._t)

    def chi_and_tau(self, U, k, V=None):
        recs = []
        orig = Q.run_chain

        def grab(*a, **kw):
            r = orig(*a, **kw); recs.append(r); return r
        Q.run_chain = grab
        try:
            out = ML.Run.chi_and_tau(self, U, k, V)
        finally:
            Q.run_chain = orig
        rec = recs[0]
        vc = rec.v_cmean.numpy(); hc = rec.h_cmean.numpy()
        sv = np.linalg.svd(vc.T @ hc / (vc.shape[0] * math.sqrt(self.n_v * self.nh)), compute_uv=False)
        self._extra.update(bf_sv1=float(sv[0]), bf_sv2=float(sv[1]) if sv.size > 1 else 0.0, bf_sv3=float(sv[2]) if sv.size > 2 else 0.0,
                           bf_count=int((sv > E_ON).sum()))
        return out

    def train(self):
        self.snap(0)
        super().train()


def n_chi_checkpoints(steps, schedule=None):
    sched = schedule or CHI_SCHEDULE; n = 0
    for s in range(1, steps + 1):
        for until, every in sched:
            if s <= until:
                n += s % every == 0; break
    return n


def make_run(shape, arm, seed, tag="", steps=None, rate_mult=1.0):
    ds, nh = SHAPES[shape]
    steps = steps or STEPS
    return Run(ds, arm, nh, seed, "cpu", run_setting(ds, nh, steps), get_rates(rate_mult), steps=steps, tag=tag, every=25)


def row_id(shape, arm, seed, tag=""):
    ds, nh = SHAPES[shape]
    return C.run_id(ds, arm, nh, seed, tag)


# ---------------------------------------------------------------------------------------------------------------------
# evaluation at the snapshots
# ---------------------------------------------------------------------------------------------------------------------
_CACHE = {}


def eval_data(ds):
    """Training spins and labels (the machine's own 6000-image subset) and the held-out validation spins and labels at the same binarization."""
    if ds in _CACHE:
        return _CACHE[ds]
    from clln_edges import data as cd
    D = C.get_data(ds)
    d = cd.load_images("mnist", pool=C.DATASETS[ds]["pool"])
    xv = np.where(d.x_val > C.MNIST_THRESHOLD, 1.0, -1.0); yv = np.asarray(d.y_val)
    assert not np.intersect1d(D["indices"], d.val_indices).size, "validation overlaps the training subset"
    _CACHE[ds] = dict(S=D["spins"], y=D["labels"], Sv=xv, yv=yv, mean_dir=D["mean"] / np.linalg.norm(D["mean"]))
    return _CACHE[ds]


def build_chain(cfg, z):
    """The Chain of a stored snapshot: the model rebuilt from the row's config (its init draw is overwritten) with W, a, b loaded."""
    ds, arm, nh, seed = cfg["dataset"], cfg["arm"], cfg["nh"], cfg["seed"]; S = cfg["setting"]; n_v = cfg["n_v"]
    if arm == "paper":
        m = C.make_rkm(n_v, nh, seed, "cpu", S)
    else:
        m = rkm.ProbitRBM(n_v, nh, S["sigma0"], seed, S["beta_paper"], device="cpu")
        bh, bv = ML.one_temp_betas(n_v, nh, S["beta_paper"]); m.set_betas(bh, bv)
    with torch.no_grad():
        for k in ("W", "a", "b"):
            getattr(m, k).copy_(torch.tensor(z[k], dtype=getattr(m, k).dtype))
    return Q.chain_of(m, S["beta_paper"])


def hidden_means(ch, X):
    out = []
    with torch.no_grad():
        for i in range(0, X.shape[0], 2000):
            out.append(ch.mean_spin(ch.arg_h(torch.tensor(X[i:i + 2000], dtype=torch.float64))).numpy())
    return np.concatenate(out)


def recon_error(ch, X, n_draw=4, seed=0):
    gen = torch.Generator().manual_seed(seed); v = torch.tensor(X, dtype=torch.float64); err = 0.0
    with torch.no_grad():
        for _ in range(n_draw):
            h = ch.sample_h(v, gen); p = ch.p_plus(ch.arg_v(h))
            err += float(torch.where(v > 0, 1 - p, p).mean())
    return err / n_draw


def probe(Ftr, ytr, Fva, yva):
    """The primary probe: a ridge classifier (one-vs-rest least squares, alpha 10) on standardized features, closed form and converged; the
    secondary: multinomial logistic regression at 200 lbfgs iterations (not always converged on 784 features; reported beside it)."""
    from sklearn.linear_model import LogisticRegression, RidgeClassifier
    from sklearn.preprocessing import StandardScaler
    import warnings
    sc = StandardScaler().fit(Ftr); A = sc.transform(Ftr); Av = sc.transform(Fva)
    rc = RidgeClassifier(alpha=10.0).fit(A, ytr)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lr = LogisticRegression(max_iter=200, C=1.0).fit(A, ytr)
    return float(rc.score(Av, yva)), float(rc.score(A, ytr)), float(lr.score(Av, yva))


def classifier_path(ds):
    return ROOT / f"classifier_{ds}.pt"


def make_clf(nv):
    return torch.nn.Sequential(torch.nn.Linear(nv, 256), torch.nn.ReLU(), torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Linear(256, 10)).float()


def get_clf(ds):
    net = make_clf(C.DATASETS[ds]["n_v"]); net.load_state_dict(torch.load(classifier_path(ds))); net.eval(); return net


def iact(x, c=5.0):
    """Integrated autocorrelation time (Sokal window) of a (T,) series (copied from the generative-sigma scout's driver)."""
    x = x - x.mean(); n = len(x)
    if x.var() < 1e-12:
        return float("nan")
    f = np.fft.rfft(x, 2 * n); ac = np.fft.irfft(f * np.conj(f))[:n]; ac /= ac[0]
    tau = 1.0
    for t in range(1, n):
        tau += 2 * ac[t]
        if t >= c * tau:
            break
    return float(max(tau, 1.0))


def score(V, clf, Strain, nv):
    """The generative-sigma scout's `score` (V: (T, B, N_v) recorded visible spins), extended with the data-moment errors."""
    T, Bn, _ = V.shape
    with torch.no_grad():
        P = torch.softmax(clf(torch.tensor(V.reshape(-1, nv), dtype=torch.float32)), 1)
    lab = P.argmax(1).numpy().reshape(T, Bn)
    occ = np.bincount(lab.ravel(), minlength=10) / lab.size
    kl = float(np.sum(np.where(occ > 0, occ * np.log(np.maximum(occ, 1e-300) * 10), 0.0)))
    sub = V[::20].reshape(-1, nv); D = (nv - sub @ Strain.T) / 2 / nv; nn = D.min(1)
    change = (lab[1:] != lab[:-1]).mean()
    taus = []
    for b in range(Bn):
        ks = [k for k in range(10) if 0.02 < (lab[:, b] == k).mean() < 0.98]
        if ks:
            ts = [iact((lab[:, b] == k).astype(float)) for k in ks]; w = [(lab[:, b] == k).mean() for k in ks]
            taus.append(float(np.average(ts, weights=w)))
    flat = V.reshape(-1, nv)
    mu_m = flat.mean(0); mu_d = Strain.mean(0)
    Cm = np.cov(flat[::7].T, bias=True); Cd = np.cov(Strain.T, bias=True)        # connected pair covariances of the +-1 spins (well defined for constant pixels)
    iu = np.triu_indices(nv, 1)
    return dict(n_classes_ge1pct=int((occ >= 0.01).sum()), kl_uniform=kl, occupancy=occ.tolist(), nn_dist=float(nn.mean()),
                label_change_rate=float(change), iact_class_median=float(np.median(taus)) if taus else float("nan"), iact_frac_chains=len(taus) / Bn,
                frac_on=float((V > 0).mean()), mean_err_rms=float(np.sqrt(((mu_m - mu_d) ** 2).mean())),
                corr_err_rms=float(np.sqrt(((Cm[iu] - Cd[iu]) ** 2).mean())), corr_metric="cov_v2")


def generate(ch, nv, nh, seed, clf, Strain, mean_dir):
    gen = torch.Generator().manual_seed(4321 + seed)
    v0 = torch.where(torch.rand(G_CH, nv, generator=gen, dtype=torch.float64) < 0.5, -1.0, 1.0)
    dirs = torch.cat([torch.eye(nv, dtype=torch.float64), torch.tensor(mean_dir[:, None], dtype=torch.float64)], 1)
    with torch.no_grad():
        rec = Q.run_chain(ch, v0, G_BURN + G_REC, gen, dirs_v=dirs)
    ent = Q.entropy_summary(rec, G_BURN, nv + nh)
    V = rec.mv[G_BURN:, :, :nv]
    out = score(V, clf, Strain, nv)
    m = rec.mv[G_BURN:, :, nv] / math.sqrt(nv)                 # (T, B) the mean-mode magnetization
    mabs = np.abs(m).mean()
    hops = []
    for b in range(m.shape[1]):
        s = np.sign(m[np.abs(m[:, b]) > 0.5 * mabs, b]); hops.append(int((s[1:] != s[:-1]).sum()) if s.size > 1 else 0)
    out.update(m_mean_abs=float(mabs), m_mean_signed=float(m.mean()), iact_mmode_median=float(np.median([iact(m[:, b]) for b in range(m.shape[1])])),
               hops_per_1000=float(np.mean(hops) * 1000 / G_REC), frac_chains_hop=float(np.mean(np.array(hops) > 0)),
               sigma_per_spin=ent["sigma_cv"] / (nv + nh), sigma_per_spin_se=ent["sigma_cv_se"] / (nv + nh), sigma_lin_per_spin=ent["sigma_lin_cv"] / (nv + nh),
               dE_h=ent["dE_h"], flips_v=float(rec.flip_v[G_BURN:].mean()), flips_h=float(rec.flip_h[G_BURN:].mean()))
    return out


def regen_row(rid):
    """Re-read the generation block of every snapshot of a row (after the pair-covariance fix, amendment 1); the other columns are kept."""
    d = ROOT / "runs" / rid; cfg = jload(d / "config.json"); ds = cfg["dataset"]; nv, nh = cfg["n_v"], cfg["nh"]
    res = jload(d / "eval.json"); E = eval_data(ds); clf = get_clf(ds)
    for key, r in res["snaps"].items():
        if r.get("gen") and r["gen"].get("corr_metric") != "cov_v2":
            z = np.load(d / "snaps" / f"W_{int(key):06d}.npz"); r["gen"] = generate(build_chain(cfg, z), nv, nh, cfg["seed"], clf, E["S"], E["mean_dir"]); jdump(res, d / "eval.json")
    res["regen_at"] = utcnow(); jdump(res, d / "eval.json")


def evaluate_row(rid, force=False):
    d = ROOT / "runs" / rid; cfg = jload(d / "config.json"); ds = cfg["dataset"]; nv, nh = cfg["n_v"], cfg["nh"]
    outp = d / "eval.json"; res = jload(outp) if outp.exists() and not force else {}
    E = eval_data(ds); clf = get_clf(ds)
    if "raw_probe" not in res:
        res["raw_probe"], _, res["raw_probe_lr"] = probe(E["S"], E["y"], E["Sv"], E["yv"])
    snaps = sorted(d.glob("snaps/W_*.npz"))
    for p in snaps:
        z = np.load(p); step = int(z["step"]); key = str(step)
        if key in res.get("snaps", {}):
            continue
        t0 = time.time(); ch = build_chain(cfg, z)
        Ftr = hidden_means(ch, E["S"]); Fva = hidden_means(ch, E["Sv"])
        acc, acc_tr, acc_lr = probe(Ftr, E["y"], Fva, E["yv"])
        r = dict(step=step, probe_val=acc, probe_train=acc_tr, probe_lr_val=acc_lr, recon_val=recon_error(ch, E["Sv"][:3000]), recon_train=recon_error(ch, E["S"][:3000]),
                 feat_sd=float(Fva.std(0).mean()), w_rms=float(z["W"].std()))
        if step in GEN_SNAPS:
            r["gen"] = generate(ch, nv, nh, cfg["seed"], clf, E["S"], E["mean_dir"])
        r["seconds"] = time.time() - t0
        res.setdefault("snaps", {})[key] = r
        jdump(res, outp)
        log(d, f"eval step {step} probe {acc:.4f} recon {r['recon_val']:.4f} gen {bool(r.get('gen'))} {r['seconds']:.0f}s")
    res["done_at"] = utcnow(); jdump(res, outp)
    return res


# ---------------------------------------------------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------------------------------------------------
def setup():
    install(); torch.set_num_threads(1)


def cmd_data(a):
    """Build the two MNIST sets under this root and check them against Part AF's data report (the same code, the same draw)."""
    setup(); import hashlib
    old = jload(LANDED / "data" / "data_report.json"); rep = {}
    for name in ("mnist7", "mnist14"):
        D = C.get_data(name); S = D["spins"]; p = C.data_path(name)
        rep[name] = dict(n_samples=int(S.shape[0]), n_v=int(S.shape[1]), frac_on=float((S > 0).mean()), sha256=hashlib.sha256(open(p, "rb").read()).hexdigest(),
                         landed_sha256=old[name]["sha256"], same_as_landed=hashlib.sha256(open(p, "rb").read()).hexdigest() == old[name]["sha256"])
        E = eval_data(name); rep[name].update(n_val=int(E["Sv"].shape[0]), val_frac_on=float((E["Sv"] > 0).mean()))
        print(name, json.dumps(rep[name]))
    jdump(rep, ROOT / "data" / "data_report.json")


def cmd_classifier(a):
    """The digital MLP N_v-256-256-10 on the same binarization of the 54000-image training pool (the generative-sigma scout's recipe), read on validation."""
    setup(); torch.set_num_threads(2)
    from clln_edges import data as cd
    out = {}
    for ds in ("mnist7", "mnist14"):
        nv = C.DATASETS[ds]["n_v"]; d = cd.load_images("mnist", pool=C.DATASETS[ds]["pool"])
        X = torch.tensor(np.where(d[0][d.train_pool] > C.MNIST_THRESHOLD, 1.0, -1.0), dtype=torch.float32); Y = torch.tensor(d[1][d.train_pool])
        E = eval_data(ds); Xv = torch.tensor(E["Sv"], dtype=torch.float32); Yv = torch.tensor(E["yv"])
        torch.manual_seed(0); net = make_clf(nv); opt = torch.optim.Adam(net.parameters(), 1e-3)
        for ep in range(30):
            perm = torch.randperm(len(X))
            for i in range(0, len(X), 256):
                idx = perm[i:i + 256]; opt.zero_grad(); torch.nn.functional.cross_entropy(net(X[idx]), Y[idx]).backward(); opt.step()
        with torch.no_grad():
            acc = (net(Xv).argmax(1) == Yv).float().mean().item()
            noise = torch.where(torch.rand(4000, nv, generator=torch.Generator().manual_seed(0)) < 0.5, -1.0, 1.0).float()
            occ_n = np.bincount(net(noise).argmax(1).numpy(), minlength=10) / 4000
        torch.save(net.state_dict(), classifier_path(ds))
        Vv = E["Sv"][None].astype(float)
        ref = score(Vv[:, :3000], net, E["S"], nv); ref_n = score(noise.numpy()[None].astype(float), net, E["S"], nv)
        out[ds] = dict(val_acc=acc, n_train=len(X), ref_val_images={k: v for k, v in ref.items() if k != "occupancy"},
                       ref_uniform_noise={k: v for k, v in ref_n.items() if k != "occupancy"}, noise_occupancy=occ_n.tolist())
        print(ds, json.dumps(out[ds]))
    jdump(out, ROOT / "classifier.json")


def cmd_train(a):
    setup()
    mult = RATE_BRACKET.get(a.tag, 1.0) if a.tag else 1.0
    steps = a.steps or (STEPS_LANDED if a.tag in RATE_BRACKET else STEPS)
    r = make_run(a.shape, a.arm, a.seed, tag=a.tag, steps=steps, rate_mult=mult)
    if (r.dir / "log.txt").exists() and f"done {r.id}" in open(r.dir / "log.txt").read():
        print("exists", r.id); return r.id
    r.train(); return r.id


def cmd_evaluate(a):
    setup(); evaluate_row(a.id, force=a.force)


def cmd_job(a):
    """One lane job: train the row (skipped when done) then evaluate its snapshots (resumable)."""
    rid = cmd_train(a)
    evaluate_row(rid)


def cmd_bench(a):
    setup(); out = {}
    for shape in a.shapes:
        for arm in ARMS:
            ds, nh = SHAPES[shape]
            S = run_setting(ds, nh, steps=200); S["chi_schedule"] = [(200, 20)]
            r = Run(ds, arm, nh, 0, "cpu", S, get_rates(), steps=200, tag="bench", every=25)
            t = time.time(); r.train(); dt = time.time() - t
            rec = [m["t_rec"] for m in r.metrics if "t_rec" in m]; per_ck = float(np.mean(rec)); per_upd = (dt - sum(rec)) / 200
            n_ck = n_chi_checkpoints(STEPS)
            t_ev = time.time(); evaluate_row(r.id, force=True); t_ev = (time.time() - t_ev) / max(1, len(list((r.dir / "snaps").glob("W_*.npz"))))
            est = (per_upd * STEPS + per_ck * n_ck + t_ev * len(SNAPS)) / 60
            out[f"{shape}_{arm}"] = dict(per_update_s=per_upd, per_checkpoint_s=per_ck, n_checkpoints=n_ck, eval_per_snapshot_s=t_ev, est_row_min=est)
            print(shape, arm, json.dumps(out[f"{shape}_{arm}"]), flush=True)
    p = ROOT / "bench.json"; old = jload(p) if p.exists() else {}; old.update(out); jdump(old, p)


def row_list():
    rows = []
    order = ["m7_h49", "m7_h784", "m7_h196", "m7_h98", "m7_h392", "m7_h25", "m7_h12", "m14_h196", "m14_h49"]
    for s in SEEDS:
        for shape in order:
            for arm in ARMS:
                rows.append(f"job --shape {shape} --arm {arm} --seed {s}")
    for tag in RATE_BRACKET:
        for shape in ("m7_h49", "m7_h98", "m7_h196", "m7_h392", "m7_h784"):
            rows.append(f"job --shape {shape} --arm paper --seed 0 --tag {tag}")
    return rows


def cmd_rows(a):
    (ROOT / "rows.txt").write_text("\n".join(row_list()) + "\n"); print(len(row_list()), "rows")


def cmd_coord(a):
    st = dict(agent="clln_edges_e4_layer_asymmetry", task="clln-e4-layer-asymmetry (effort 4, layer-ratio RKM rows on mnist7/mnist14, CPU only, single-thread lanes niced)",
              proc_pattern="e4_layer_asymmetry", updated=utcnow(), using=dict(cpu_cores=a.cores, gpu_procs=0, gpu_note="none"),
              granted_to_peer=dict(cpu_cores=0, gpu_procs=0), requests_to_peer=[], marginal_utility=a.note)
    COORD.write_text(json.dumps(st, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("data").set_defaults(f=cmd_data); sp.add_parser("classifier").set_defaults(f=cmd_classifier); sp.add_parser("rows").set_defaults(f=cmd_rows)
    for name, f in (("train", cmd_train), ("job", cmd_job)):
        p = sp.add_parser(name); p.add_argument("--shape", required=True); p.add_argument("--arm", required=True); p.add_argument("--seed", type=int, required=True)
        p.add_argument("--tag", default=""); p.add_argument("--steps", type=int, default=None); p.set_defaults(f=f)
    p = sp.add_parser("regen"); p.add_argument("--id", required=True); p.set_defaults(f=lambda a: (setup(), regen_row(a.id)))
    p = sp.add_parser("evaluate"); p.add_argument("--id", required=True); p.add_argument("--force", action="store_true"); p.set_defaults(f=cmd_evaluate)
    p = sp.add_parser("bench"); p.add_argument("--shapes", nargs="+", default=["m7_h784", "m14_h196"]); p.set_defaults(f=cmd_bench)
    p = sp.add_parser("coord"); p.add_argument("--cores", type=int, default=0); p.add_argument("--note", default=""); p.set_defaults(f=cmd_coord)
    try:
        import experiments.e4_layer_asymmetry_analysis as AN  # noqa: F401
        AN.register(sp)
    except ImportError:
        pass
    a = ap.parse_args(argv); a.f(a)


if __name__ == "__main__":
    main()
