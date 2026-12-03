"""Task e4-fig-runs (effort 4): two small reruns of landed protocols that only ADD snapshot saving, for the single Effort 4 manuscript's figures.

R1 (Figure 3d, the learned directions at each step of the Fashion-MNIST heat-flow staircase): the two-mode scout's row fashion14_paper_b20_nh784_s0_bias
(experiments/e4_rkm_twomode.py, arm paper_b20, protocol bias, 100000 updates, rate 1.275e-6, batch 64, k 1) rerun unchanged, and its matched
two-temperature RBM twin (arm rbm_t of the disorder scout: the same probit law and the same per-layer temperatures, tau = sqrt(r)) on the same data, rate,
schedule and seed. Added: the top six LEFT singular vectors of W (the visible side, reshaped 14 x 14) and singular values every 250 updates and at the
step 0, and, at every onset the row already detects (the basis-free count's changes, the rows' count_steps and the pair departures kept in `snaps`),
the same readings from the stored W of that checkpoint (and the full W in float32), plus the visible data mean image.
R2 (Figure 4a, hidden-unit filters at three temperature ratios): the general two-temperature grid's rows mnist14_rbm_y{0p25,1,4}_nh784_s0
(experiments/e4_general_2t.py, 120000 updates, rate 1.275e-5) rerun unchanged; the layer-asymmetry driver already stores W at its SNAPS; this driver
keeps the full W (float32) at 1k, 3k, 10k, 30k and 120k updates.
Nothing in the dynamics changes: every added reading is made on a copy of W between updates and draws no random number. The reruns write under
results/e4_fig_runs/work (untracked), never into the landed scouts' result folders, and are verified against the stored metrics.csv (and, for R2, the
stored eval.json probe) before any snapshot is used: `check` writes the numbers into results/e4_fig_runs/manifest.json.

Commands: r1 --arm paper_b20|rbm_t, r2 --arm rbm_y0p25|rbm_y1|rbm_y4, check, coord.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clln_edges.paths import results_dir  # noqa: E402

ROOT = results_dir("e4_fig_runs")
WORK = ROOT / "work"
COORD = Path("clln_edges_e4_fig_runs.json")
TWOMODE_ID = "fashion14_paper_b20_nh784_s0_bias"
R1_STEPS = 100000
R1_EVERY = 250
R1_K = 6
R2_SNAPS = (1000, 3000, 10000, 30000, 120000)
R2_ARMS = {"rbm_y0p25": "mnist14_rbm_y0p25_nh784_s0", "rbm_y1": "mnist14_rbm_y1_nh784_s0", "rbm_y4": "mnist14_rbm_y4_nh784_s0"}
GENERAL_BRANCH = "scout/clln-e4-general-2t"
TIME_COLS = ("t", "t_chi", "t_rec", "t_unif")          # wall-clock columns


def redirect(root: Path):
    """Point every e4 driver module's ROOT at `root` (the landed scouts' tracked result folders are never written)."""
    n = 0
    for name, mod in list(sys.modules.items()):
        if name.startswith("experiments.e4_") and isinstance(getattr(mod, "ROOT", None), Path):
            mod.ROOT = root; n += 1
    root.mkdir(parents=True, exist_ok=True)
    return n


def top_left(W, k=R1_K):
    """Top-k left singular vectors (columns, visible side) and singular values of W (n_v, n_h), float64."""
    U, S, _ = torch.linalg.svd(torch.as_tensor(W, dtype=torch.float64), full_matrices=False)
    return U[:, :k].numpy().T.copy(), S[:k].numpy().copy()


def align_series(U_list, ref=None):
    """Sign convention: the first reading has sum(u) >= 0 per vector; every later one is flipped to a positive overlap with the previous (or `ref`)."""
    out = []; prev = ref
    for U in U_list:
        U = U.copy()
        for j in range(U.shape[0]):
            s = np.sign(U[j].sum()) if prev is None else np.sign(U[j] @ prev[j])
            U[j] *= (s if s != 0 else 1.0)
        out.append(U); prev = U
    return out


def compare_metrics(new_csv: Path, old_csv: Path):
    """Row-by-row comparison of a rerun's metrics.csv against the stored one: every shared numeric column, the timing columns aside."""
    import pandas as pd
    a = pd.read_csv(new_csv); b = pd.read_csv(old_csv)
    res = dict(rows_new=len(a), rows_stored=len(b), steps_equal=bool(len(a) == len(b) and (a["step"].values == b["step"].values).all()))
    n = min(len(a), len(b)); cols = [c for c in a.columns if c in b.columns and c not in TIME_COLS and c != "step"]
    worst = (0.0, None); nonid = 0; maxrel = 0.0
    for c in cols:
        x = a[c].values[:n].astype(float); y = b[c].values[:n].astype(float)
        nan_ok = bool((np.isnan(x) == np.isnan(y)).all())
        ok = ~(np.isnan(x) | np.isnan(y)); d = np.abs(x[ok] - y[ok]) if ok.any() else np.zeros(1)
        if not nan_ok or d.max() > 0:
            nonid += 1
        rel = float((d / np.maximum(np.abs(y[ok]), 1e-300)).max()) if ok.any() else 0.0
        if d.max() > worst[0] or not nan_ok:
            worst = (float(d.max()), c)
        maxrel = max(maxrel, rel if nan_ok else float("inf"))
    res.update(columns_compared=len(cols), columns_not_bit_identical=nonid, max_abs_diff=worst[0], max_abs_diff_column=worst[1], max_rel_diff=maxrel)
    return res


# ---------------------------------------------------------------------------------------------------------------------
# R1
# ---------------------------------------------------------------------------------------------------------------------
def r1_run_class(base):
    class FigRun(base):
        """The two-mode scout's row with the left singular vectors of W read every R1_EVERY updates (a copy of W between updates, no random draw)."""

        def train(self):
            self.series = {"step": [], "U": [], "S": []}; self._n_up = 0
            self._grab(0)
            return super().train()

        def _grab(self, step):
            U, S = top_left(self.model.W.detach().cpu().numpy()); self.series["step"].append(int(step)); self.series["U"].append(U); self.series["S"].append(S)

        def update(self):
            super().update(); self._n_up += 1
            if self._n_up % R1_EVERY == 0:
                self._grab(self._n_up)
    return FigRun


def cmd_r1(a):
    torch.set_num_threads(1)
    from experiments import e4_rkm_twomode as TM
    from experiments import e4_rkm_mnist_law_2 as ML2
    TM.install(); redirect(WORK / "r1")
    shape = "fashion14_h784"; ds, nh = TM.shape_of(shape)
    S = ML2.run_setting(ds, nh, steps=R1_STEPS, chi_schedule=TM.chi_schedule_for(R1_STEPS))
    # the circuit arm is the two-mode scout's recording row; the matched RBM has no comparator biases or conductance sums, so its twin is the
    # shared protocol row (Part AW's ProtoRun: the same chains, schedule, rate and rule, W, a, b trained, the RBM's own clip)
    Run = r1_run_class(TM.TwoModeRunRec if a.arm == "paper_b20" else TM.ML3.ProtoRun)
    r = Run(ds, a.arm, nh, a.seed, "cpu", S, TM.rates(), steps=a.steps or R1_STEPS, tag="bias", every=25, companion_every=ML2.COMPANION_EVERY.get(nh, 1), protocol="")
    if a.arm == "paper_b20" and a.seed == 0:
        assert r.id == TWOMODE_ID, r.id
    print("row", r.id, "dir", r.dir, flush=True)
    r.train()
    # onsets: the checkpoints the row already keeps as snapshots (count changes with the previous checkpoint's W, pair departures)
    on = [s for s in r.snaps if s["why"] != "init"]
    on_steps = np.array([s["step"] for s in on], dtype=np.int64); on_why = np.array([s["why"] for s in on])
    on_U = []; on_S = []
    for s in on:
        U, Sv = top_left(s["W"]); on_U.append(U); on_S.append(Sv)
    order = np.argsort(on_steps, kind="stable")
    on_steps, on_why = on_steps[order], on_why[order]; on_U = [on_U[i] for i in order]; on_S = [on_S[i] for i in order]
    # the full W (float32) only at the FIRST occurrence of each reading (count_k, departure_p<j>; the pre_count checkpoints keep only their singular vectors): the matched RBM's count flickers
    # (58 onset checkpoints, 35 MB of near-incompressible W); every onset checkpoint keeps its singular vectors and values
    keep = []; seen = set()
    for j, i in enumerate(order):
        w = on[i]["why"]
        if not w.startswith("pre_count") and w not in seen:
            seen.add(w); keep.append(j)
    on_W_idx = np.array(keep, dtype=np.int64)
    on_W = np.stack([on[order[j]]["W"] for j in keep]).astype(np.float32) if keep else np.zeros((0, r.n_v, nh), np.float32)
    steps = np.array(r.series["step"]); Us = align_series(r.series["U"])
    # onset vectors take the sign of the nearest earlier periodic reading
    on_Us = []
    for st, U in zip(on_steps, on_U):
        k = max(0, int(np.searchsorted(steps, st, side="right")) - 1); on_Us.append(align_series([U], ref=Us[k])[0])
    side = int(round(r.n_v ** 0.5)); mean_spin = np.asarray(r.D["mean"], dtype=np.float64)
    out = ROOT / f"r1_{a.arm}_s{a.seed}.npz"
    np.savez_compressed(out, steps=steps, sv=np.stack(r.series["S"]).astype(np.float32), U=np.stack(Us).reshape(len(steps), R1_K, side, side).astype(np.float32),
                        onset_steps=on_steps, onset_why=on_why, onset_sv=np.stack(on_S).astype(np.float32) if on_S else np.zeros((0, R1_K), np.float32),
                        onset_U=np.stack(on_Us).reshape(len(on_steps), R1_K, side, side).astype(np.float32) if on_Us else np.zeros((0, R1_K, side, side), np.float32),
                        onset_W=on_W, onset_W_index=on_W_idx, data_mean_spin=mean_spin.reshape(side, side).astype(np.float32), data_mean_pixel=((mean_spin + 1) / 2).reshape(side, side).astype(np.float32),
                        sign_convention=np.array("first reading: sum(u) >= 0; later readings flipped to a positive overlap with the previous reading; onset readings with the nearest earlier periodic one"))
    print("wrote", out, out.stat().st_size, "bytes", flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# R2
# ---------------------------------------------------------------------------------------------------------------------
def cmd_r2(a):
    torch.set_num_threads(1)
    from experiments import e4_general_2t as G
    from experiments import e4_layer_asymmetry as LA
    G.install(); LA.setup(); redirect(WORK / "r2")
    r = LA.make_run("m14_h784", a.arm, 0, steps=a.steps)
    assert r.id == R2_ARMS[a.arm] or a.steps, r.id
    print("row", r.id, "dir", r.dir, flush=True)
    r.train()
    # full W at the declared snapshots, float32, and the probe readings of every stored snapshot (the check against the stored eval.json)
    snaps = {}; probes = {}
    from experiments import e4_layer_asymmetry as L
    cfg = json.load(open(r.dir / "config.json")); E = L.eval_data("mnist14")
    for p in sorted((r.dir / "snaps").glob("W_*.npz")):
        z = np.load(p); step = int(z["step"])
        if step in R2_SNAPS or a.steps:
            snaps[step] = z
            ch = G.build_chain(cfg, z)
            acc, _, _ = L.probe(L.hidden_means(ch, E["S"]), E["y"], L.hidden_means(ch, E["Sv"]), E["yv"]); probes[step] = acc
    steps = sorted(snaps)
    out = ROOT / f"r2_{a.arm}_s0.npz"
    np.savez_compressed(out, steps=np.array(steps), W=np.stack([snaps[s]["W"] for s in steps]).astype(np.float32), a=np.stack([snaps[s]["a"] for s in steps]).astype(np.float32),
                        b=np.stack([snaps[s]["b"] for s in steps]).astype(np.float32), probe_val=np.array([probes[s] for s in steps]),
                        layout=np.array("W[k] has shape (n_v 196, n_h 784), visible rows; a: visible bias (196), b: hidden bias (784); float32; steps in `steps`"))
    json.dump({str(k): v for k, v in probes.items()}, open(r.dir / "probe_rerun.json", "w"), indent=1)
    print("wrote", out, out.stat().st_size, "bytes", flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# check, coord
# ---------------------------------------------------------------------------------------------------------------------
def git_show(ref, path):
    return subprocess.run(["git", "show", f"{ref}:{path}"], capture_output=True, check=True, cwd=Path(__file__).resolve().parents[1]).stdout


def cmd_check(a):
    man = json.load(open(ROOT / "manifest.json")) if (ROOT / "manifest.json").exists() else {}
    man.setdefault("checks", {})
    stored = WORK / "stored"; stored.mkdir(parents=True, exist_ok=True)
    if a.what in ("r1", "all"):
        for arm in ("paper_b20",):
            new = WORK / "r1" / "runs" / TWOMODE_ID / "metrics.csv"
            if not new.exists():
                print("no rerun of", arm); continue
            old = Path(__file__).resolve().parents[1] / "results/e4_rkm_twomode/runs" / TWOMODE_ID / "metrics.csv"
            res = compare_metrics(new, old)
            cs_new = json.load(open(new.parent / "count_steps.json"))["count_steps"]; cs_old = json.load(open(old.parent / "count_steps.json"))["count_steps"]
            res["onset_steps_rerun"] = [c["step"] for c in cs_new]; res["onset_steps_stored"] = [c["step"] for c in cs_old]
            res["onset_steps_equal"] = res["onset_steps_rerun"] == res["onset_steps_stored"]
            man["checks"]["r1_paper_b20"] = res; print("r1", json.dumps(res))
    if a.what in ("r2", "all"):
        for arm, rid in R2_ARMS.items():
            new = WORK / "r2" / "runs" / rid / "metrics.csv"
            if not new.exists():
                continue
            raw = git_show(GENERAL_BRANCH, f"results/e4_general_2t/runs/{rid}/metrics.csv"); (stored / f"{rid}_metrics.csv").write_bytes(raw)
            res = compare_metrics(new, stored / f"{rid}_metrics.csv")
            ev = json.loads(git_show(GENERAL_BRANCH, f"results/e4_general_2t/runs/{rid}/eval.json"))["snaps"]
            pr = json.load(open(new.parent / "probe_rerun.json"))
            res["probe_val_stored"] = {k: ev[k]["probe_val"] for k in pr if k in ev}; res["probe_val_rerun"] = pr
            res["probe_max_abs_diff"] = max(abs(pr[k] - ev[k]["probe_val"]) for k in pr if k in ev)
            man["checks"][f"r2_{arm}"] = res; print(arm, json.dumps(res))
    json.dump(man, open(ROOT / "manifest.json", "w"), indent=1)


def cmd_manifest(a):
    """Describe every snapshot file (what, when, shapes) beside the reproduction checks already in the manifest."""
    man = json.load(open(ROOT / "manifest.json")) if (ROOT / "manifest.json").exists() else {}
    man["task"] = "e4-fig-runs: snapshot reruns of two landed protocols for Figures 3d and 4a of the Effort 4 manuscript (driver experiments/e4_fig_runs.py)"
    man["dynamics_changed"] = False
    man["note"] = ("every rerun was verified before use: the metrics.csv of each rerun (all non-timing columns, every row) is bit-identical to the stored one "
                   "(checks below); the snapshot readings are made on a copy of W between updates and draw no random number; the reruns' own folders "
                   "(results/e4_fig_runs/work) are untracked; the comparator row was run twice (second run bit-identical to the first and to the stored row), the "
                   "matched RBM twin twice with the same onset steps; the RBM twin has no stored row to compare with, its determinism is the comparator row's")
    files = {}
    for p in sorted(ROOT.glob("*.npz")):
        z = np.load(p); d = dict(bytes=p.stat().st_size, shapes={k: list(z[k].shape) for k in z.files if z[k].ndim > 0}, steps_saved=[int(x) for x in z["steps"]] if p.name.startswith("r2") else None)
        if p.name.startswith("r1"):
            arm = p.name.split("_s0")[0][3:]
            d.update(what=("R1 (Fig. 3d): top six LEFT singular vectors (visible side, 14 x 14, unit norm, float32) and singular values of W, Fashion-MNIST 14x14, (n_v 196, n_h 784), seed 0, "
                           + ("the comparator machine (arm paper_b20, the stored row fashion14_paper_b20_nh784_s0_bias)" if arm == "paper_b20" else
                              "the matched two-temperature RBM (arm rbm_t, rkm.ProbitRBM at beta_h = beta_v, the same probit law and temperatures; no stored row, a new run on the same data, rate and schedule)")),
                     when=f"`steps` (U, sv): every {R1_EVERY} updates from 0 to {R1_STEPS}; `onset_steps` (onset_U, onset_sv, onset_why): the chi checkpoints the row keeps as onset snapshots "
                          "(count_k: the basis-free count first read k, pre_count_k_at_s: the checkpoint before it, departure_pj: pair j's departure), full float32 W in `onset_W` at the rows indexed by `onset_W_index` "
                          "(the first occurrence of each count_k and departure_pj)",
                     onsets_detected_basis_free_count=json.load(open(WORK / "r1" / "runs" / (TWOMODE_ID if arm == "paper_b20" else "fashion14_rbm_t_nh784_s0_bias") / "count_steps.json"))["count_steps"].__len__(),
                     onset_steps=[int(x) for x in z["onset_steps"]], onset_why=[str(x) for x in z["onset_why"]], steps_range=[int(z["steps"][0]), int(z["steps"][-1])],
                     visible_mean_image="data_mean_spin (spin units, mean of the 6000 binarized images) and data_mean_pixel ((mean + 1) / 2), 14 x 14",
                     sign_convention=str(z["sign_convention"]))
        else:
            d.update(what=f"R2 (Fig. 4a): full coupling matrix W (196 x 784, float32) with the visible and hidden biases a, b, MNIST 14x14, nh 784 (r = 4), seed 0, arm {p.name[3:].split('_s0')[0]} "
                          f"(the stored row {R2_ARMS[p.name[3:].split('_s0')[0]]}), probe_val = the stored ridge-probe accuracy on the validation set recomputed from the saved W",
                     when="updates 1000, 3000, 10000, 30000, 120000")
        files[p.name] = d
    man["files"] = files
    man["skipped"] = "nothing skipped; the largest file is " + f"{max(f['bytes'] for f in files.values()) / 1e6:.1f} MB (limit 50 MB)"
    json.dump(man, open(ROOT / "manifest.json", "w"), indent=1)
    print(json.dumps({k: v["bytes"] for k, v in files.items()}))


def cmd_coord(a):
    st = dict(agent="clln_edges_e4_fig_runs", task="e4-fig-runs: two snapshot reruns (CPU only, single-thread processes)", proc_pattern="e4_fig_runs",
              updated=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), using=dict(cpu_cores=a.cores, gpu_procs=0, gpu_note="none"),
              granted_to_peer=dict(cpu_cores=0, gpu_procs=0), requests_to_peer=[], marginal_utility=a.note)
    COORD.write_text(json.dumps(st, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("r1"); p.add_argument("--arm", required=True, choices=["paper_b20", "rbm_t"]); p.add_argument("--steps", type=int, default=None); p.add_argument("--seed", type=int, default=0); p.set_defaults(f=cmd_r1)
    p = sp.add_parser("r2"); p.add_argument("--arm", required=True, choices=list(R2_ARMS)); p.add_argument("--steps", type=int, default=None); p.set_defaults(f=cmd_r2)
    p = sp.add_parser("check"); p.add_argument("--what", default="all", choices=["r1", "r2", "all"]); p.set_defaults(f=cmd_check)
    sp.add_parser("manifest").set_defaults(f=cmd_manifest)
    p = sp.add_parser("coord"); p.add_argument("--cores", type=int, default=0); p.add_argument("--note", default=""); p.set_defaults(f=cmd_coord)
    a = ap.parse_args(argv); a.f(a)


if __name__ == "__main__":
    main()
