"""The Fashion-MNIST staircase at the running example's shape (196, 784): the RKM circuit (Part AZ rows fashion14_paper_b20_nh784_s{0,1,2}_bias,
landed) against the two-temperature RBM at the RKM's temperatures (arm rbm_t; seed 0 from e4_fig_runs work/r1, seeds 1 and 2 from this task's
lane2 when present). Readings per run: the basis-free count's first-reach update for 1, 2, 3 (and 4) directions, the linearized heat flow
over its initial value (control-variate estimator sig_sigma_lin_cv, mean of the first five checkpoints as the initial value) at 3000, 10000 and
the end, the flips likewise, and the heat-law secant k_e at the first checkpoint with e_tot >= 0.2.
Writes results/fashion_staircase/analysis.json and the column-reduced curves results/fashion_staircase/curves/<run>.csv.gz."""
import json, math
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "results" / "fashion_staircase"; (OUT / "curves").mkdir(parents=True, exist_ok=True)
LANDED = Path("clln-edges/results/e4_rkm_twomode/runs")
FIGWORK = Path("results/e4_fig_runs/work/r1/runs")
MINE = Path("runs_root/e4_fig_runs/work/r1/runs")
RUNS = {("circuit", s): LANDED / f"fashion14_paper_b20_nh784_s{s}_bias" for s in (0, 1, 2)}
RUNS[("rbm_t", 0)] = FIGWORK / "fashion14_rbm_t_nh784_s0_bias"
for s in (1, 2):
    RUNS[("rbm_t", s)] = MINE / f"fashion14_rbm_t_nh784_s{s}_bias"
COLS = ["step", "cvh_sv1", "cvh_sv2", "cvh_sv3", "sig_sigma_lin_cv", "sig_sigma_cv", "sig_sigma_per_spin", "flips_per_sweep", "e_tot", "weff_u1", "sv1", "sv2", "sv3", "bf_sv1", "bf_sv2", "bf_sv3"]


def first_reach(st, cnt, k):
    i = np.where(cnt >= k)[0]
    return int(st[i[0]]) if i.size else None


res = {}
for (arm, s), d in RUNS.items():
    f = d / "metrics.csv"
    if not f.exists() or not (d / "log.txt").exists() or "done" not in open(d / "log.txt").read():
        continue
    df = pd.read_csv(f); cols = [c for c in COLS if c in df.columns]
    df[cols].to_csv(OUT / "curves" / f"{arm}_s{s}.csv.gz", index=False, compression="gzip")
    e = df.dropna(subset=["sig_sigma_lin_cv"]).reset_index(drop=True)
    st, q = e.step.values, e.sig_sigma_lin_cv.values; q0 = float(np.mean(q[:5]))
    cs = json.load(open(d / "count_steps.json"))["count_steps"]          # the basis-free count at each of its changes
    cst = np.array([c["step"] for c in cs]); cnt_at = np.array([c["n_modes_cvh"] for c in cs])
    fl = e.flips_per_sweep.values; f0 = float(np.mean(fl[:5]))
    at = lambda arr, u: float(arr[np.argmin(np.abs(st - u))])
    ok = np.where(e.e_tot.values >= 0.2)[0]
    res[f"{arm}_s{s}"] = dict(arm=arm, seed=s, source=str(f), steps=int(st[-1]),
                             count_first=[first_reach(cst, cnt_at, k) for k in (1, 2, 3, 4)], count_max=int(cnt_at.max()), count_changes=[[int(a), int(b)] for a, b in zip(cst, cnt_at)],
                             heat_over_init={u: at(q, u) / q0 for u in (3000, 10000, int(st[-1]))},
                             flips_over_init={u: at(fl, u) / f0 for u in (3000, 10000, int(st[-1]))},
                             k_e=float((1 - q[ok[0]] / q0) / e.e_tot.values[ok[0]]) if ok.size else None,
                             sigma_lin0_per_spin=q0 / (196 + 784))


def ms(v):
    v = np.array([x for x in v if x is not None], float)
    return None if v.size == 0 else dict(mean=float(v.mean()), se=float(v.std(ddof=1) / math.sqrt(v.size)) if v.size > 1 else 0.0, n=int(v.size), vals=v.tolist())


agg = {}
for arm in ("circuit", "rbm_t"):
    rr = [v for v in res.values() if v["arm"] == arm]
    if not rr:
        continue
    agg[arm] = dict(n=len(rr), **{f"count{k + 1}_first": ms([r["count_first"][k] for r in rr]) for k in range(4)},
                    heat_3000=ms([r["heat_over_init"][3000] for r in rr]), heat_10000=ms([r["heat_over_init"][10000] for r in rr]),
                    flips_10000=ms([r["flips_over_init"][10000] for r in rr]), k_e=ms([r["k_e"] for r in rr]), sigma_lin0_per_spin=ms([r["sigma_lin0_per_spin"] for r in rr]))
json.dump(dict(runs=res, agg=agg), open(OUT / "analysis.json", "w"), indent=1)
for k, v in res.items():
    print(k, v["count_first"], "max", v["count_max"], "heat", {a: round(b, 3) for a, b in v["heat_over_init"].items()}, "k_e %.3f" % v["k_e"])
for arm, a in agg.items():
    print(arm, {k: (round(x["mean"], 3) if isinstance(x, dict) and x else x) for k, x in a.items()})
