"""Fig. 1: the concept (a to c, drawn by fig1_fig12.py) and the learning run of the 196 x 784 logistic two-temperature RBM on
14 x 14 MNIST at tau = 2 (d to h). Data set chosen by fig_dataset.py (default data/v8_logistic). Writes figures/out_v7/fig1_concept.pdf.
"""
import numpy as np

import style_final as S
import style_uniform  # noqa: F401  (uniform text sizes)
import fig_dataset as D
import fig_runex_data as R
import fig1_fig12 as C

NAME = "fig1_concept"
W, TOP = 180.0, 64.0
GW, GH = 90.0, 44.0                     # the 2 x 2 grid of run panels
BOX = {"d": (0, TOP, W, 16), "e": (0, TOP + 16, GW, GH), "f": (GW, TOP + 16, GW, GH), "g": (0, TOP + 16 + GH, GW, GH), "h": (GW, TOP + 16 + GH, GW, GH)}
PAGE_H = TOP + 16 + 2 * GH               # 168 mm
AX_L, AX_W = 16.0, 160.0                 # the strip d spans the full width
GA_L, GA_T, GA_W, GA_H = 13.5, 2.5, 73.0, 31.0   # axes inside each grid box (x labels below)
# Nature Communications curve panels: train #274E87, test #D34F72, line 0.65 pt at alpha 0.7, round
# markers 2.2 pt without edge, frameless legend (handlelength 1.5, borderpad 0.25, labelspacing 0.25), y MaxNLocator(4), log x with
# LogFormatterMathtext; spines 0.55 pt and ticks 0.45 pt x 2.0 pt out (pad 1.5), minor 0.35 x 1.2, all #34383D (style_fig12)
TRAIN_COLOR, TEST_COLOR = "#274E87", "#D34F72"
CURVE_LW, CURVE_ALPHA, MARKER_SIZE = 0.65, 0.7, 2.2
LEG = dict(frameon=False, handlelength=1.5, borderpad=0.25, labelspacing=0.25)
TRAIN_CURVES_REPO = __import__("pathlib").Path(__file__).resolve().parents[2] / "data" / "v8_logistic" / "train_curves.json"
XLIM = (5, 3000)          # the transition and the plateau after it; later training (feature refinement) is not part of this figure
STRIP = (10, 30, 40, 50, 54, 60, 80, 200, 1000)
SIDE, STRIP_TOP = 10.0, 1.2


def axes(p):
    fig = S.panel_fig(*BOX[p][2:])
    ax = S.box(S.ax_mm(fig, GA_L, GA_T, GA_W, GA_H))
    ax.set_xscale("log")
    ax.set_xlim(*XLIM)
    ax.xaxis.set_major_formatter(__import__("matplotlib").ticker.LogFormatterMathtext(base=10))
    return fig, ax


def curve(ax, x, y, color, label, ls="-"):
    """One train or test curve in the curve style ("-o", 0.65 pt, alpha 0.7, 2.2 pt round markers without edge)."""
    ax.plot(x, y, marker="o", ls=ls, color=color, linewidth=CURVE_LW, markersize=MARKER_SIZE, markeredgewidth=0.0, alpha=CURVE_ALPHA, label=label)


def band(ax, st, m, lo, hi, color, ls="-", label=None):
    ok = st >= XLIM[0]
    ax.fill_between(st[ok], lo[ok], hi[ok], color=color, alpha=0.22, lw=0)
    ax.plot(st[ok], m[ok], color=color, ls=ls, lw=CURVE_LW, label=label)


def run_row():
    E = R.seeds("rbm_y1")
    st, cvm, _, _ = R.stack(E, "cv")
    _, chm, _, _ = R.stack(E, "ch")
    ic = int(np.nanargmax(np.where(st >= 5, np.sqrt(cvm * chm), -1)))
    tc = float(st[ic])
    S.val(NAME, "data set: %s, %s noise law" % (D.rel(D.DATA), D.LAW), D.rel(D.DATA), D.rel(D.DATA), "%s")
    S.val(NAME, "transition (dashed): peak of seed-mean sqrt(chi_v chi_h), update", tc, R.SRC_TXT.replace("<run>", "mnist14_rbm_y1_nh784_s{0,1,2}"), "%d")
    warns = []

    # d: the pattern as it forms
    w, h = BOX["d"][2:]
    fig = S.panel_fig(w, h)
    ax = S.ax_mm(fig, AX_L, 0, AX_W, h)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    run = S.npz("run_m14_rbm_y1.npz")
    uf = run["U1"][-1].astype(float)
    n = len(STRIP)
    gap = (AX_W - n * SIDE) / (n - 1)
    for j, t in enumerate(STRIP):
        i = int(np.argmin(np.abs(run["steps"] - t)))
        u = run["U1"][i].astype(float)
        u = u * np.sign((u * uf).sum())
        v = np.percentile(np.abs(u), 99)
        x0 = AX_L + j * (SIDE + gap)
        im = S.box(S.ax_mm(fig, x0, STRIP_TOP, SIDE, SIDE))
        im.imshow(u, cmap=S.FEAT_CMAP, vmin=-v, vmax=v, interpolation="nearest")
        im.set_xticks([])
        im.set_yticks([])
        im.set_xlabel("Update %d" % run["steps"][i], fontsize=S.FS_NOTE, labelpad=1.5)
    fig.text((AX_L - 1.2) / w, 1 - (STRIP_TOP + SIDE / 2) / h, "Learned\npattern", fontsize=S.FS_NOTE, ha="right", va="center", linespacing=1.1)
    warns += S.save_panel(fig, "fig1r_d")

    # e: alignment
    fig, ax = axes("e")
    for key, c, ls, lab in (("mv", S.HOT, "-", r"Visible, $N_v=196$ (hotter)"), ("mh", S.COLD, S.DASH, r"Hidden, $N_h=784$ (colder)")):
        band(ax, *R.stack(E, key), c, ls, lab)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.5, 1])
    ax.set_ylabel("Alignment $|m|$")
    ax.legend(loc="lower right", **dict(LEG, handlelength=1.8))
    ax.axvline(tc, color=S.AXIS, lw=0.6, ls=S.DASH, zorder=1)
    ax.set_xlabel(S.L_UPD)
    warns += S.save_panel(fig, "fig1r_e")

    # f: fluctuation
    fig, ax = axes("f")
    pk = {}
    for key, c, ls in (("cv", S.HOT, "-"), ("ch", S.COLD, S.DASH)):
        band(ax, *R.stack(E, key), c, ls)
        pk[key] = np.array([np.nanmax(r[key][r["weff"] < 1.9]) for r in E])
    ax.set_ylim(0, 10)
    ax.set_yticks([0, 5, 10])
    ax.set_ylabel(r"Fluctuation $\chi$")
    pv = S.val(NAME, "f: peak chi_v, mean of 3 seeds", pk["cv"].mean(), R.SRC_TXT + " (max chiabs_u1*196, weff < 1.9)", "%.1f")
    ph = S.val(NAME, "f: peak chi_h, mean of 3 seeds", pk["ch"].mean(), R.SRC_TXT + " (max chiabsh_u1*784, weff < 1.9)", "%.1f")
    rr = S.val(NAME, "f: chi_h/chi_v of the seed-mean peaks", pk["ch"].mean() / pk["cv"].mean(), R.SRC_TXT, "%.2f")
    S.val(NAME, "f: peak chi_v, chi_h per seed (not printed)", " / ".join("%.2f, %.2f" % (a, b) for a, b in zip(pk["cv"], pk["ch"])), R.SRC_TXT, "%s")
    ax.text(0.975, 0.94, "peaks: visible %s,\nhidden %s (ratio %s)" % (pv, ph, rr), transform=ax.transAxes, fontsize=S.FS_NOTE, ha="right", va="top")
    ax.axvline(tc, color=S.AXIS, lw=0.6, ls=S.DASH, zorder=1)
    ax.set_xlabel(S.L_UPD)
    warns += S.save_panel(fig, "fig1r_f")
    return warns + train_rows(tc)


def train_rows(tc):
    """g, loss; h, accuracy: the stored coupling checkpoints of the same three runs, evaluated by compute_train_curves.py."""
    import json
    if D.LAW != "logistic":
        raise SystemExit("fig1_run: the training curves (g, h) exist for the logistic machine only; build with --data <v8_logistic>")
    path = D.DATA / "train_curves.json"
    path = path if path.exists() else TRAIN_CURVES_REPO
    T = json.load(open(path))
    src = D.rel(path) + " (code/compute_train_curves.py on the runs' stored W, a, b)"
    st = np.array(T["step"], float)
    m = {k: np.mean(np.array([r[k] for r in T["seeds"]], float), 0) for k in ("ce_train", "ce_test", "err_train", "err_test", "probe_train", "probe_test")}
    sp = lambda k: np.array([r[k] for r in T["seeds"]], float)
    ok = st >= XLIM[0]
    warns = []
    # g: loss
    fig, ax = axes("g")
    curve(ax, st[ok], m["ce_train"][ok], TRAIN_COLOR, "Train")
    curve(ax, st[ok], m["ce_test"][ok], TEST_COLOR, "Test")
    ax.yaxis.set_major_locator(__import__("matplotlib").ticker.MaxNLocator(nbins=4))
    ax.set_ylim(0, 0.6)
    ax.set_yticks([0, 0.3, 0.6])
    ax.set_ylabel("Loss")
    ax.legend(loc="lower left", **LEG)
    ax.axvline(tc, color=S.AXIS, lw=0.6, ls=S.DASH, zorder=1)
    ax.set_xlabel(S.L_UPD)
    warns += S.save_panel(fig, "fig1r_g")
    # h: accuracy, pixels (reconstruction) and digit class (linear probe)
    fig, ax = axes("h")
    curve(ax, st[ok], 1 - m["err_train"][ok], TRAIN_COLOR, "Train")
    curve(ax, st[ok], 1 - m["err_test"][ok], TEST_COLOR, "Test")
    curve(ax, st[ok], m["probe_train"][ok], TRAIN_COLOR, None, ls=S.DASH)
    curve(ax, st[ok], m["probe_test"][ok], TEST_COLOR, None, ls=S.DASH)
    ax.set_ylim(0.5, 1.0)
    ax.set_yticks([0.5, 0.75, 1.0])
    ax.set_ylabel("Accuracy")
    ax.legend(loc="lower right", **LEG)
    x0 = 6.5
    ax.text(x0, m["probe_test"][ok][0] - 0.025, "dashed: digit class\n(linear probe)", fontsize=S.FS_NOTE, ha="left", va="top", linespacing=1.1)
    ax.text(150, 0.80, "solid: pixels\n(reconstruction)", fontsize=S.FS_NOTE, ha="left", va="top", linespacing=1.1)
    ax.axvline(tc, color=S.AXIS, lw=0.6, ls=S.DASH, zorder=1)
    ax.set_xlabel(S.L_UPD)
    warns += S.save_panel(fig, "fig1r_h")
    i0, i1 = int(np.argmax(ok)), len(st) - 1
    for k, lab in (("ce", "g: reconstruction cross-entropy per pixel"), ("err", "h: reconstruction error per pixel (1 - accuracy)"), ("probe", "h: linear-probe digit accuracy")):
        for part in ("train", "test"):
            v = sp(f"{k}_{part}")
            S.val(NAME, f"{lab}, {part}, start (update {int(st[i0])}; not printed)", "%.3f (%.3f to %.3f)" % (v[:, i0].mean(), v[:, i0].min(), v[:, i0].max()), src, "%s")
            S.val(NAME, f"{lab}, {part}, end (update {int(st[i1])}; not printed)", "%.3f (%.3f to %.3f)" % (v[:, i1].mean(), v[:, i1].min(), v[:, i1].max()), src, "%s")
    S.val(NAME, "h: linear probe on the raw pixels, train / test (reference, not plotted)", "%.3f / %.3f" % (np.mean([r["pixel_probe_train"] for r in T["seeds"]]), np.mean([r["pixel_probe_test"] for r in T["seeds"]])), src, "%s")
    return warns


def main():
    w = C.panel_a() + C.panel_b() + C.panel_c() + run_row()
    place = [(f"fig1_{p}", C.BOXES[p][0], C.BOXES[p][1], p) for p in "abc"]
    place += [(f"fig1r_{p}", BOX[p][0], BOX[p][1], p) for p in "defgh"]
    S.assemble(NAME, W, PAGE_H, place)
    S.dump_numbers(NAME, {NAME})
    return w


if __name__ == "__main__":
    D.from_argv()
    main()
