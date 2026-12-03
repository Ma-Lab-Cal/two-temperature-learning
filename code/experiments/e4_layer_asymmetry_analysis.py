"""Analysis of task clln-e4-layer-asymmetry (experiments/e4_layer_asymmetry.py): identity against Part AF's landed rows, per-row readings, the M1 /
M2 / M3 tables, the declared decision rule, figures. Commands (registered on the driver): analyze, figures, status."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from experiments import e4_layer_asymmetry as LA

ROOT = LA.ROOT
TIMING = {"t", "t_rec", "t_chi", "t_unif"}
GEN_KEYS = ("kl_uniform", "n_classes_ge1pct", "nn_dist", "mean_err_rms", "corr_err_rms", "label_change_rate", "iact_class_median",
            "iact_mmode_median", "hops_per_1000", "frac_chains_hop", "m_mean_abs", "sigma_per_spin")


def read_csv(p):
    import csv
    with open(p) as f:
        rows = list(csv.DictReader(f))
    out = {}
    for r in rows:
        s = int(float(r["step"])); out[s] = {k: (float(v) if v not in ("", None) else float("nan")) for k, v in r.items() if k != "step" and _isnum(v)}
    return out


def _isnum(v):
    try:
        float(v); return True
    except (TypeError, ValueError):
        return False


def identity(rid):
    """Every shared numeric column at every shared step up to 30000 against Part AF's landed metrics.csv (timing columns aside)."""
    lp = LA.LANDED / "runs" / rid / "metrics.csv"; mp = ROOT / "runs" / rid / "metrics.csv"
    if not lp.exists() or not mp.exists():
        return None
    A = read_csv(lp); Bm = read_csv(mp); worst = 0.0; n = 0; wcol = None
    for s, ra in A.items():
        if s > LA.STEPS_LANDED or s not in Bm:
            continue
        rb = Bm[s]
        for k, va in ra.items():
            if k in TIMING or k not in rb:
                continue
            vb = rb[k]
            if math.isnan(va) and math.isnan(vb):
                continue
            d = abs(va - vb) / max(abs(va), 1e-300) if va != 0 else abs(vb)
            n += 1
            if d > worst:
                worst, wcol = d, (s, k)
    return dict(max_rel=worst, n_values=n, worst_at=wcol, landed_steps=len([s for s in A if s <= LA.STEPS_LANDED]))


def interp_log(steps, y, frac, y0, y1):
    """The first step (log interpolation) at which y covers `frac` of the way from y0 (step 0) to y1 (the end)."""
    tgt = y0 + frac * (y1 - y0); sgn = 1 if y1 >= y0 else -1
    for i in range(1, len(steps)):
        if sgn * (y[i] - tgt) >= 0:
            a, b = max(steps[i - 1], 1), steps[i]
            ya, yb = y[i - 1], y[i]
            f = 0 if yb == ya else (tgt - ya) / (yb - ya)
            return float(math.exp(math.log(a) + f * (math.log(b) - math.log(a))))
    return float("nan")


def row_reading(rid):
    d = ROOT / "runs" / rid
    if not (d / "eval.json").exists() or "done_at" not in LA.jload(d / "eval.json"):
        return None
    cfg = LA.jload(d / "config.json"); ev = LA.jload(d / "eval.json"); M = read_csv(d / "metrics.csv")
    nv, nh = cfg["n_v"], cfg["nh"]; steps_all = sorted(M)
    sn = {int(k): v for k, v in ev["snaps"].items()}; ss = sorted(sn)
    r = dict(id=rid, dataset=cfg["dataset"], arm=cfg["arm"], nh=nh, nv=nv, ratio=nh / nv, seed=cfg["seed"], tag=cfg.get("tag", ""), steps=cfg["steps"],
             raw_probe=ev["raw_probe"], raw_probe_lr=ev.get("raw_probe_lr"))
    r["snap"] = {s: dict(probe=sn[s]["probe_val"], probe_lr=sn[s].get("probe_lr_val"), probe_train=sn[s]["probe_train"], recon=sn[s]["recon_val"],
                         recon_train=sn[s]["recon_train"], gen={k: sn[s]["gen"].get(k) for k in GEN_KEYS} if sn[s].get("gen") else None) for s in ss}
    pr = [sn[s]["probe_val"] for s in ss]; rc = [sn[s]["recon_val"] for s in ss]
    r["probe_gain_end"] = pr[-1] - pr[0]
    for f in (0.5, 0.9):
        r[f"t{int(f * 100)}_probe"] = interp_log(ss, pr, f, pr[0], pr[-1]); r[f"t{int(f * 100)}_recon"] = interp_log(ss, rc, f, rc[0], rc[-1])
    # transitions and heat from the training row's recording chains
    chi = [s for s in steps_all if not math.isnan(M[s].get("e_tot", float("nan")))]
    e = np.array([M[s]["e_tot"] for s in chi]); s30 = min(chi, key=lambda s: abs(s - LA.STEPS_LANDED))
    e30 = M[s30]["e_tot"]; on = next((s for s in chi if M[s]["e_tot"] >= 0.5 * e30), None)
    bf = [(s, M[s].get("bf_count", float("nan"))) for s in chi]
    r.update(onset_half_e=on, e_tot_30k=e30, e_tot_end=float(e[-1]),
             bf_count_30k=M[s30].get("bf_count"), bf_count_end=M[chi[-1]].get("bf_count"),
             bf_count_max=float(np.nanmax([b for _, b in bf])) if bf else float("nan"),
             bf_first1=next((s for s, b in bf if b >= 1), None), bf_first2=next((s for s, b in bf if b >= 2), None),
             bf_sv2_max=float(np.nanmax([M[s].get("bf_sv2", float("nan")) for s in chi])))
    sig = np.array([M[s]["sig_sigma_per_spin"] for s in chi]); r.update(sigma_init=float(sig[0]), sigma_30k=M[s30]["sig_sigma_per_spin"], sigma_end=float(sig[-1]),
                                                                          flips_init=M[chi[0]]["flips_per_sweep"], flips_end=M[chi[-1]]["flips_per_sweep"],
                                                                          dEh_init=M[chi[0]]["sig_dE_h"], dEh_end=M[chi[-1]]["sig_dE_h"],
                                                                          sigma_lin_init=M[chi[0]].get("sig_sigma_lin_cv"), sigma_lin_end=M[chi[-1]].get("sig_sigma_lin_cv"))
    tot = sig * (nv + nh); st = np.array(chi, dtype=float)
    r["entropy_produced_30k"] = float(np.trapezoid(tot[st <= LA.STEPS_LANDED], st[st <= LA.STEPS_LANDED]))
    r["entropy_produced_end"] = float(np.trapezoid(tot, st))
    r["weff1_end"] = M[chi[-1]].get("weff_p1"); r["weff2_end"] = M[chi[-1]].get("weff_p2"); r["q_v_end"] = M[chi[-1]].get("q_v"); r["q_h_end"] = M[chi[-1]].get("q_h")
    r["series"] = dict(step=chi, sigma=sig.tolist(), e_tot=e.tolist(), bf=[b for _, b in bf], flips=[M[s]["flips_per_sweep"] for s in chi])
    return r


def stats(vals):
    v = np.array([x for x in vals if x is not None and not (isinstance(x, float) and math.isnan(x))], dtype=float)
    if v.size == 0:
        return dict(mean=float("nan"), sd=float("nan"), se=float("nan"), n=0, vals=[])
    return dict(mean=float(v.mean()), sd=float(v.std(ddof=1)) if v.size > 1 else 0.0, se=float(v.std(ddof=1) / math.sqrt(v.size)) if v.size > 1 else float("nan"),
                n=int(v.size), vals=v.tolist())


def compare(a_vals, b_vals):
    """Per-seed difference a - b (seeds paired by index), its mean, SE, the 2 SE clause and the 3-of-3 sign clause."""
    d = np.array(a_vals, dtype=float) - np.array(b_vals, dtype=float)
    if d.size < 2:
        return None
    se = d.std(ddof=1) / math.sqrt(d.size)
    return dict(diff=float(d.mean()), se=float(se), z=float(d.mean() / se) if se > 0 else float("inf") * np.sign(d.mean()),
                beyond_2se=bool(abs(d.mean()) > 2 * se), same_sign_all=bool((d > 0).all() or (d < 0).all()), per_seed=d.tolist())


def value(r, metric, step):
    s = r["snap"].get(step)
    if s is None:
        return None
    if metric in ("probe", "probe_lr", "recon", "probe_train", "recon_train"):
        return s[metric]
    if metric == "probe_gain":
        return s["probe"] - r["snap"][0]["probe"]
    if metric == "recon_gain":
        return r["snap"][0]["recon"] - s["recon"]
    return (s["gen"] or {}).get(metric)


def readings(shape):
    """The declared reading steps of a shape: M1 at 30000 and 120000, M2 anchors A and B."""
    out = {"M1_30k": 30000, "M1_120k": 120000}
    for k, v in LA.compute_matched_steps(shape).items():
        out[f"M2_{k}"] = v["snap"]
    return out


def cmd_analyze(a):
    LA.install()
    rows = {}
    for d in sorted((ROOT / "runs").iterdir()):
        r = row_reading(d.name)
        if r:
            rows[d.name] = r
    ident = {rid: identity(rid) for rid in rows if (LA.LANDED / "runs" / rid).exists()}
    # main grid
    shapes7 = [k for k in LA.SHAPES if k.startswith("m7_")]
    tab = {}
    for shape in list(LA.SHAPES):
        ds, nh = LA.SHAPES[shape]
        for arm in LA.ARMS:
            rs = [rows.get(LA.row_id(shape, arm, s)) for s in LA.SEEDS]
            if not all(rs):
                continue
            ent = dict(shape=shape, arm=arm, ratio=LA.ratio_of(shape), n_seeds=len(rs))
            for name, st in readings(shape).items():
                for m in ("probe", "probe_gain", "probe_lr", "recon", "recon_gain", "probe_train") + GEN_KEYS:
                    ent[f"{name}:{m}"] = stats([value(r, m, st) for r in rs])
            for k in ("onset_half_e", "bf_count_30k", "bf_count_end", "bf_count_max", "bf_first1", "bf_first2", "bf_sv2_max", "sigma_init", "sigma_30k", "sigma_end",
                      "flips_init", "flips_end", "entropy_produced_30k", "entropy_produced_end", "t50_probe", "t90_probe", "t50_recon", "t90_recon", "probe_gain_end",
                      "raw_probe", "weff1_end", "weff2_end", "q_v_end", "q_h_end", "e_tot_30k", "e_tot_end"):
                ent[k] = stats([r[k] for r in rs])
            tab[f"{shape}:{arm}"] = ent
    # comparisons: each ratio against r 1 (per arm, per reading), and the temperature effect paper - rbm_1t per shape and reading
    comp = {}
    for arm in LA.ARMS:
        ref = [rows.get(LA.row_id("m7_h49", arm, s)) for s in LA.SEEDS]
        if not all(ref):
            continue
        for shape in shapes7:
            rs = [rows.get(LA.row_id(shape, arm, s)) for s in LA.SEEDS]
            if not all(rs) or shape == "m7_h49":
                continue
            for name in ("M1_30k", "M1_120k", "M2_A", "M2_B"):
                st = readings(shape).get(name); st_ref = readings("m7_h49")[name]
                if st is None:
                    continue
                for m in ("probe", "probe_gain", "recon", "kl_uniform", "nn_dist", "corr_err_rms"):
                    va = [value(r, m, st) for r in rs]; vb = [value(r, m, st_ref) for r in ref]
                    if None in va or None in vb:
                        continue
                    comp[f"{arm}:{shape}:{name}:{m}"] = compare(va, vb)
    temp = {}
    for shape in LA.SHAPES:
        rp = [rows.get(LA.row_id(shape, "paper", s)) for s in LA.SEEDS]; rr = [rows.get(LA.row_id(shape, "rbm_1t", s)) for s in LA.SEEDS]
        if not (all(rp) and all(rr)):
            continue
        for name, st in readings(shape).items():
            for m in ("probe", "probe_gain", "recon") + GEN_KEYS:
                va = [value(r, m, st) for r in rp]; vb = [value(r, m, st) for r in rr]
                if None in va or None in vb:
                    continue
                temp[f"{shape}:{name}:{m}"] = compare(va, vb)
        for k in ("onset_half_e", "t50_probe", "t90_probe", "t50_recon", "t90_recon", "entropy_produced_end"):
            temp[f"{shape}:{k}"] = compare([r[k] for r in rp], [r[k] for r in rr]) if None not in [r[k] for r in rp + rr] else None
    # M3 equal edges: (49, 784) vs (196, 196), (49, 196) vs (196, 49), relative to each resolution's raw probe
    m3 = {}
    for a7, a14 in (("m7_h784", "m14_h196"), ("m7_h196", "m14_h49")):
        for arm in LA.ARMS:
            r7 = [rows.get(LA.row_id(a7, arm, s)) for s in LA.SEEDS]; r14 = [rows.get(LA.row_id(a14, arm, s)) for s in LA.SEEDS]
            if not (all(r7) and all(r14)):
                continue
            for st in (30000, 120000):
                p7 = [value(r, "probe", st) for r in r7]; p14 = [value(r, "probe", st) for r in r14]
                rel7 = [value(r, "probe", st) - r["raw_probe"] for r in r7]; rel14 = [value(r, "probe", st) - r["raw_probe"] for r in r14]
                m3[f"{a7}_vs_{a14}:{arm}:{st}"] = dict(probe=compare(p7, p14), over_raw=compare(rel7, rel14), raw7=r7[0]["raw_probe"], raw14=r14[0]["raw_probe"])
    # rate bracket (Part 3): best ratio on probe at 30000 per rate
    rate = {}
    for tag, mult in [("", 1.0)] + list(LA.RATE_BRACKET.items()):
        best = []
        for shape in ("m7_h49", "m7_h98", "m7_h196", "m7_h392", "m7_h784"):
            r = rows.get(LA.row_id(shape, "paper", 0, tag))
            if r:
                best.append((shape, value(r, "probe", 30000), value(r, "recon", 30000), r["onset_half_e"]))
        rate[tag or "x1"] = dict(mult=mult, rows=best, best_probe=max(best, key=lambda x: x[1])[0] if best else None,
                                 best_recon=min(best, key=lambda x: x[2])[0] if best else None)
    verdict = decide(tab, comp, temp)
    out = dict(generated=LA.utcnow(), n_rows=len(rows), identity=ident,
               identity_worst=max((v["max_rel"] for v in ident.values() if v), default=None), table=tab, vs_r1=comp, temperature=temp, m3=m3, rate=rate,
               verdict=verdict, rows={k: {kk: vv for kk, vv in v.items() if kk not in ("series",)} for k, v in rows.items()})
    LA.jdump(out, ROOT / "analysis.json")
    LA.jdump({k: v["series"] for k, v in rows.items()}, ROOT / "series.json")
    write_tables(out)
    print(json.dumps(verdict, indent=1))


def decide(tab, comp, temp):
    """The declared rule (declared.json decision_rule) on the primary measure (ridge probe accuracy on validation)."""
    res = {}
    for arm in LA.ARMS:
        ok = {}
        for shape in LA.SHAPES:
            if not shape.startswith("m7_") or shape == "m7_h49":
                continue
            c1 = comp.get(f"{arm}:{shape}:M1_120k:probe"); c2 = comp.get(f"{arm}:{shape}:M2_A:probe")
            f = lambda c: bool(c and c["diff"] > 0 and c["beyond_2se"] and c["same_sign_all"])
            ok[shape] = dict(M1=f(c1), M2A=f(c2), M1_diff=c1 and c1["diff"], M2A_diff=c2 and c2["diff"])
        res[arm] = ok
    rec = []
    for shape, o in res.get("paper", {}).items():
        if o["M1"] and o["M2A"]:
            t = temp.get(f"{shape}:M1_120k:probe"); g = res.get("rbm_1t", {}).get(shape, {})
            kind = "temperature" if (t and t["diff"] > 0 and t["beyond_2se"] and t["same_sign_all"]) else ("geometry" if g.get("M1") and g.get("M2A") else "unattributed")
            rec.append(dict(shape=shape, kind=kind))
    m1 = [s for s, o in res.get("paper", {}).items() if o["M1"]]; m2 = [s for s, o in res.get("paper", {}).items() if o["M2A"]]
    status = "recommend" if rec else ("matching-dependent" if (m1 or m2) else "null")
    return dict(per_arm=res, recommended=rec, status=status, paper_M1_only=m1, paper_M2A_only=m2)


def f(x, fmt="{:.4f}"):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return fmt.format(x)


def ms(st, fmt="{:.4f}"):
    return f"{f(st['mean'], fmt)} ({f(st['sd'], fmt)})" if st and st["n"] else "n/a"


def write_tables(out):
    T = out["table"]; L = ["# e4_layer_asymmetry tables (generated by experiments/e4_layer_asymmetry_analysis.py analyze; mean (sd) over 3 seeds)", ""]
    L.append(f"Rows read: {out['n_rows']}. Identity against Part AF's landed rows (every shared column to 30000 updates): worst relative difference {f(out['identity_worst'], '{:.2e}')} over {sum(1 for v in out['identity'].values() if v)} rows.")
    L += ["", "## Per shape and arm: transitions, heat, speed", "",
          "| shape | r | arm | onset (half e_tot) | bf count 30k / end / max | bf first 2 | sigma init | sigma 30k | sigma end | entropy produced (120k) | t90 probe | t90 recon | w_eff1 end | w_eff2 end |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, e in T.items():
        L.append(f"| {e['shape']} | {e['ratio']:.3g} | {e['arm']} | {ms(e['onset_half_e'], '{:.0f}')} | {ms(e['bf_count_30k'], '{:.1f}')} / {ms(e['bf_count_end'], '{:.1f}')} / {ms(e['bf_count_max'], '{:.1f}')} | "
                 f"{ms(e['bf_first2'], '{:.0f}')} | {ms(e['sigma_init'], '{:.4g}')} | {ms(e['sigma_30k'], '{:.4g}')} | {ms(e['sigma_end'], '{:.4g}')} | {ms(e['entropy_produced_end'], '{:.4g}')} | "
                 f"{ms(e['t90_probe'], '{:.0f}')} | {ms(e['t90_recon'], '{:.0f}')} | {ms(e['weff1_end'], '{:.2f}')} | {ms(e['weff2_end'], '{:.2f}')} |")
    for name in ("M1_30k", "M1_120k", "M2_A", "M2_B"):
        L += ["", f"## Reading {name} (step per shape: M1 equal updates; M2 equal edge-updates, anchors A = (49, 49) at 30000, B = at 120000)", "",
              "| shape | r | arm | step | probe (ridge) | probe gain over step 0 | probe (logistic) | recon err | KL to uniform | classes | nn dist | corr err | label change | IACT mean mode | hops / 1000 | sigma (gen chains) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for key, e in T.items():
            st = readings(e["shape"]).get(name)
            if st is None:
                continue
            g = lambda m, fmt="{:.4f}": ms(e.get(f"{name}:{m}"), fmt)
            L.append(f"| {e['shape']} | {e['ratio']:.3g} | {e['arm']} | {st} | {g('probe')} | {g('probe_gain')} | {g('probe_lr')} | {g('recon')} | {g('kl_uniform', '{:.3f}')} | {g('n_classes_ge1pct', '{:.1f}')} | "
                     f"{g('nn_dist', '{:.3f}')} | {g('corr_err_rms', '{:.3f}')} | {g('label_change_rate', '{:.3f}')} | {g('iact_mmode_median', '{:.1f}')} | {g('hops_per_1000', '{:.2f}')} | {g('sigma_per_spin', '{:.3g}')} |")
    L += ["", "## Each ratio against r 1 (mnist7; per-seed difference shape minus (49, 49), mean (SE), 2 SE and 3 of 3 clauses)", "",
          "| arm | shape | reading | metric | diff | SE | beyond 2 SE | same sign 3/3 |", "|---|---|---|---|---|---|---|---|"]
    for k, c in out["vs_r1"].items():
        arm, shape, name, m = k.split(":")
        if c:
            L.append(f"| {arm} | {shape} | {name} | {m} | {c['diff']:+.4f} | {c['se']:.4f} | {c['beyond_2se']} | {c['same_sign_all']} |")
    L += ["", "## Temperature effect: paper minus rbm_1t at the same shape and seed", "", "| shape | reading / quantity | metric | diff | SE | beyond 2 SE | same sign 3/3 |", "|---|---|---|---|---|---|---|"]
    for k, c in out["temperature"].items():
        parts = k.split(":")
        if c and (len(parts) == 2 or parts[2] in ("probe", "probe_gain", "recon", "kl_uniform", "nn_dist", "corr_err_rms", "hops_per_1000", "iact_mmode_median", "sigma_per_spin")):
            L.append(f"| {parts[0]} | {parts[1]} | {parts[2] if len(parts) > 2 else ''} | {c['diff']:+.4g} | {c['se']:.3g} | {c['beyond_2se']} | {c['same_sign_all']} |")
    L += ["", "## M3 equal edge count across resolutions (probe, and probe over each resolution's raw-spin probe)", "", "| pair | arm | step | probe diff (7x7 - 14x14) | over-raw diff | raw 7x7 | raw 14x14 |", "|---|---|---|---|---|---|---|"]
    for k, c in out["m3"].items():
        pair, arm, st = k.split(":")
        L.append(f"| {pair} | {arm} | {st} | {c['probe']['diff']:+.4f} ({c['probe']['se']:.4f}) | {c['over_raw']['diff']:+.4f} ({c['over_raw']['se']:.4f}) | {c['raw7']:.4f} | {c['raw14']:.4f} |")
    L += ["", "## Part 3 rate bracket (paper, seed 0, 30000 updates)", ""]
    for tag, rr in out["rate"].items():
        L.append(f"- {tag}: " + "; ".join(f"{s} probe {f(p)} recon {f(rc)} onset {o}" for s, p, rc, o in rr["rows"]) + f"; best probe {rr['best_probe']}, best recon {rr['best_recon']}")
    L += ["", "## Verdict (declared rule)", "", "```", json.dumps(out["verdict"], indent=1), "```"]
    (ROOT / "tables.md").write_text("\n".join(L) + "\n")


def cmd_figures(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    A = LA.jload(ROOT / "analysis.json"); S = LA.jload(ROOT / "series.json"); rows = A["rows"]
    (ROOT / "figures").mkdir(exist_ok=True)
    shapes7 = [k for k in LA.SHAPES if k.startswith("m7_")]
    cmap = plt.get_cmap("viridis")
    fig, ax = plt.subplots(2, 3, figsize=(16, 9))
    for j, arm in enumerate(LA.ARMS):
        for i, shape in enumerate(shapes7):
            col = cmap(i / (len(shapes7) - 1)); lab = f"r {LA.ratio_of(shape):.3g}"
            for s in LA.SEEDS:
                r = rows.get(LA.row_id(shape, arm, s))
                if not r:
                    continue
                st = sorted(int(k) for k in r["snap"]); x = [max(t, 10) for t in st]
                ax[j, 0].plot(x, [r["snap"][str(t)]["probe"] for t in st], color=col, lw=1, label=lab if s == 0 else None)
                ax[j, 1].plot(x, [r["snap"][str(t)]["recon"] for t in st], color=col, lw=1, label=lab if s == 0 else None)
                q = S.get(r["id"])
                if q:
                    ax[j, 2].plot([max(t, 1) for t in q["step"]], q["sigma"], color=col, lw=0.8, label=lab if s == 0 else None)
        for k, (yl, sc) in enumerate((("probe accuracy (ridge, validation)", "linear"), ("reconstruction error (validation)", "linear"), ("sigma per spin per sweep", "log"))):
            ax[j, k].set_xscale("log"); ax[j, k].set_yscale(sc); ax[j, k].set_xlabel("updates"); ax[j, k].set_ylabel(yl); ax[j, k].set_title(arm)
        ax[j, 0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "curves.png", dpi=110); plt.close(fig)
    # readings against the ratio
    T = A["table"]
    fig, ax = plt.subplots(2, 4, figsize=(18, 8))
    for j, name in enumerate(("M1_30k", "M1_120k", "M2_A", "M2_B")):
        for arm, mk in (("paper", "o-"), ("rbm_1t", "s--")):
            xs, yp, ep, yr, er = [], [], [], [], []
            for shape in shapes7:
                e = T.get(f"{shape}:{arm}")
                if not e or f"{name}:probe" not in e:
                    continue
                xs.append(e["ratio"]); yp.append(e[f"{name}:probe"]["mean"]); ep.append(e[f"{name}:probe"]["sd"])
                yr.append(e[f"{name}:recon"]["mean"]); er.append(e[f"{name}:recon"]["sd"])
            ax[0, j].errorbar(xs, yp, ep, fmt=mk, label=arm, capsize=3); ax[1, j].errorbar(xs, yr, er, fmt=mk, label=arm, capsize=3)
        for i, yl in enumerate(("probe accuracy", "reconstruction error")):
            ax[i, j].set_xscale("log", base=2); ax[i, j].set_xlabel("r = N_h / N_v"); ax[i, j].set_ylabel(yl); ax[i, j].set_title(name); ax[i, j].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "vs_ratio.png", dpi=110); plt.close(fig)
    print("figures written")


def cmd_status(a):
    ev = (ROOT / "lane_events.txt").read_text().splitlines() if (ROOT / "lane_events.txt").exists() else []
    print(f"done {sum(' done ' in l for l in ev)}, failed {sum('FAILED' in l for l in ev)}, started {sum(' start ' in l for l in ev)} of {len(LA.row_list())}")


def register(sp):
    sp.add_parser("analyze").set_defaults(f=cmd_analyze)
    sp.add_parser("figures").set_defaults(f=cmd_figures)
    sp.add_parser("status").set_defaults(f=cmd_status)
