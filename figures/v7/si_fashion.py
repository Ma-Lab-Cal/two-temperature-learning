"""Supplementary figure si_fashion: the feature cascade on Fashion-MNIST and predicted against measured onsets of later
patterns. Writes figures/out_v7/si_fashion.pdf.
"""
import numpy as np
from matplotlib.lines import Line2D

import style_v7_fig34 as S

NAME = "si_fashion"
SRC_C = "data/v6/cascade.json"
H = 50.0
WA, WB = 72.0, 48.0
TOP_A = 11.0
BOX_A = (11.0, 9.0, 2.0, TOP_A)
BOX_B = (11.0, 9.0, 2.5, 3.0)


def panel_a():
    C = S.load_json(S.V6 / "cascade.json")
    Fl = S.load_json(S.V6 / "cascade_flips.json")
    fig, d = S.panel(WA, H, BOX_A)
    st, Hh, F = np.array(C["step"]), np.array(C["H"]), np.array(Fl["F"])
    assert np.allclose(st, Fl["step"])
    ok = st > 0
    d.plot(st[ok], F[ok], color=S.GRAY, lw=S.LW_THIN, zorder=2)
    d.plot(st[ok], Hh[ok], color=S.INK, lw=S.LW, zorder=3)
    d.set_xscale("log")
    xlo, xhi = 200, 2.1e4
    d.set_xlim(xlo, xhi)
    d.set_ylim(0.2, 1.08)
    d.set_xlabel(S.L_UPD)
    d.set_ylabel("Per sweep (start = 1)")
    h = [Line2D([], [], color=S.INK, lw=S.LW, label="Heat"), Line2D([], [], color=S.GRAY, lw=S.LW_THIN, label="Unit flips")]
    d.legend(handles=h, loc="lower left", fontsize=S.FS_MIN, handlelength=1.4)
    z = S.npz("fashion_rbm_t.npz")
    Ust, U = z["Ust"], z["U"].astype(float)
    ax_w = WA - BOX_A[0] - BOX_A[2]
    A = 8.0
    for k, (key, t_show) in enumerate((("t@0", 1700), ("t@1", 4200), ("t@2", 12000))):
        o = C["onsets"][key]["meas"]
        d.axvline(o, color=S.GRAY_LIGHT, lw=0.6, zorder=0)
        S.val(NAME, "a: measured onset %d (grey line, not printed)" % (k + 1), o, SRC_C + " (onsets.%s.meas)" % key, "%d")
        xc = BOX_A[0] + ax_w * np.log(o / xlo) / np.log(xhi / xlo)
        ins = S.add_mm(fig, WA, H, xc - A / 2, H - TOP_A + 1.2, A, A)
        i = int(np.argmin(np.abs(Ust - t_show)))
        u = U[i, k]
        v = np.percentile(np.abs(u), 99)
        ins.imshow(u, cmap=S.FEAT_CMAP, vmin=-v, vmax=v, interpolation="nearest")
        S.image_frame(ins)
        ins.text(-0.12, 0.5, "%d" % (k + 1), transform=ins.transAxes, ha="right", va="center", fontsize=S.FS_SMALL)
    fig.text(1.0 / WA, 1 - 6.0 / H, "Learned\npatterns", ha="left", va="center", fontsize=S.FS_MIN, linespacing=1.0)
    for t in (3000, 10000):
        i = int(np.argmin(np.abs(st - t)))
        S.val(NAME, "a: heat at update %d (not printed)" % t, Hh[i], SRC_C + " (H at step %d)" % st[i])
    return S.save_panel(fig, "si_fashion_a")


def panel_b():
    C = S.load_json(S.V6 / "cascade.json")
    fig, e = S.panel(WB, H, BOX_B)
    mk = {"t@1": ("s", "Second", S.INK), "t@2": ("^", "Third", S.INK)}
    xs = []
    for r in C["test"]:
        for key, (m, _, col) in mk.items():
            q = r.get(key)
            if not q or q.get("pred") is None or q.get("meas") is None:
                continue
            e.plot(q["pred"], q["meas"], m, ms=S.MS - 0.6, mfc="white" if key == "t@1" else col, mec=col, mew=0.5, zorder=4)
            xs += [q["pred"], q["meas"]]
    lo, hi = 1000, 15000
    assert min(xs) > lo and max(xs) < hi
    t = np.geomspace(lo, hi, 20)
    e.fill_between(t, t * 0.88, t * 1.12, color="#e4e4e4", lw=0, zorder=1)
    e.plot(t, t, color=S.INK, lw=S.LW_GUIDE, zorder=2)
    e.set_xscale("log")
    e.set_yscale("log")
    e.set_xlim(lo, hi)
    e.set_ylim(lo, hi)
    for ax in (e.xaxis, e.yaxis):
        S.log_axis(ax, [2000, 5000, 10000], ["2,000", "5,000", "10,000"])
    e.set_xlabel("Predicted onset (updates)")
    e.set_ylabel("Measured onset (updates)")
    v = C["test_verdict"]
    n2 = S.val(NAME, "b: second onsets in band (printed)", "%d/%d" % (round(v["P1"]["frac"] * v["P1"]["n"]), v["P1"]["n"]), SRC_C + " (test_verdict.P1)", "%s")
    n3 = S.val(NAME, "b: third onsets in band (printed)", "%d/%d" % (round(v["P2"]["frac"] * v["P2"]["n"]), v["P2"]["n"]), SRC_C + " (test_verdict.P2)", "%s")
    S.val(NAME, "b: test machines x seeds (not printed)", len(C["test"]), SRC_C + " (test)", "%d")
    h = [Line2D([], [], ls="", marker=m, ms=S.MS - 0.6, mfc="white" if key == "t@1" else col, mec=col, mew=0.5,
                label="%s pattern, %s in band" % (lab, n2 if key == "t@1" else n3)) for key, (m, lab, col) in mk.items()]
    e.legend(handles=h, loc="upper left", fontsize=S.FS_MIN, handletextpad=0.1, labelspacing=0.25, borderaxespad=0.3)
    return S.save_panel(fig, "si_fashion_b")


def main():
    w = panel_a() + panel_b()
    S.dump_numbers(NAME)
    S.assemble(NAME, WA + WB, H, [("si_fashion_a", 0, 0), ("si_fashion_b", WA, 0)], [("a", 0.5, 0.5), ("b", WA + 0.5, 0.5)])
    return w


if __name__ == "__main__":
    main()
