"""Mean-field class figure (fig_si1): finite-size scans of the two-temperature RBM, probit and logistic noise. Data: data/e4_mf_class.
"""
import glob, json, math, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import special
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ncstyle as S  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import rc  # noqa: E402

R = Path(__file__).resolve().parents[3] / "data" / "e4_mf_class"; F = R
S.setup()
VIS, HID = "s", "h"     # visible square, hidden hexagon (manuscript convention)


def load(p):
    return json.load(open(p))


def quartic_density(y, c):
    a = c / 2
    return np.exp(-a * y ** 4) / (2 * special.gamma(1.25) / a ** 0.25)


def law_ls(law):
    return "-" if law == "probit" else "--"


def fig_si1():
    fs = {(d["law"], d["tau"], d["r"]): d for d in (load(p) for p in sorted(glob.glob(str(R / "fss" / "fss_*.json"))))}
    summ = {(s["law"], s["tau"], s["r"]): s for s in load(R / "fss_summary.json")}
    fig, axs = plt.subplots(2, 3, figsize=(7.1, 4.4))
    ax = axs[0, 0]; d = fs[("probit", 4.0, 1.0)]
    rows = [x for x in d["rows"] if x["N"] in (1000, 10000, 100000, 1000000, 10000000)]
    for i, x in enumerate(rows):
        X = [p["X"] for p in x["scan"]]
        t = 0.3 + 0.7 * i / (len(rows) - 1)
        ax.plot(X, [p["v"]["U"] for p in x["scan"]], color=plt.get_cmap("Greys")(t), lw=0.8, label=r"$N_*=10^{%d}$" % round(math.log10(x["N"])))
        ax.plot(X, [p["h"]["U"] for p in x["scan"]], color=plt.get_cmap("Blues")(t), lw=0.8, ls="--")
    ax.axhline(rc.U_STAR, color=S.BLACK, lw=0.5, ls=":"); ax.axvline(0, color=S.GREY, lw=0.4, ls=":")
    ax.set_xlim(-3, 4); ax.set_ylim(0, 0.7); ax.set_xlabel(r"$X=(g-1)/\sqrt{c_vv_v}$"); ax.set_ylabel(r"Binder cumulant $U$")
    ax.text(-2.8, rc.U_STAR + 0.02, r"$U^*=0.2705$", ha="left", fontsize=5)
    ax.text(-2.8, 0.62, "solid: visible\ndashed: hidden (colder)", fontsize=4.5, va="top")
    ax.legend(loc="lower right", fontsize=4.3); S.title(ax, r"probit, $\tau=4$, $r=1$")
    ax = axs[0, 1]
    for (law, tau, r), s in summ.items():
        col = S.tau_color(tau)
        ax.plot(s["N"], np.abs(np.array(s["U_v"]) - rc.U_STAR), color=col, lw=0.5, ls=law_ls(law), alpha=0.9)
        ax.plot(s["N"], np.abs(np.array(s["U_h"]) - rc.U_STAR), color=col, lw=0.3, ls=law_ls(law), alpha=0.5)
    NN = np.array([1e2, 1e7]); ax.plot(NN, 0.6 * NN ** -0.5, color=S.BLACK, lw=0.7, ls=":"); ax.text(3e5, 2.2e-3, r"$\propto N_*^{-1/2}$", fontsize=5)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel(r"$N_*$"); ax.set_ylabel(r"$|U_\ell(g_c)-U^*|$")
    S.title(ax, r"every law, $\tau$, $r$ (colour: $\tau$)")
    ax = axs[0, 2]
    keys = [("peak_v", 0.5, S.BLACK, r"$\chi^c_{\rm peak}$"), ("mabs_v", -0.25, S.HOT, r"$\langle|m|\rangle_{g_c}$"), ("shift_v", -0.5, S.COLD, "shift"),
            ("width_v", -0.5, S.GREEN, "width"), ("tau_int_v", 0.5, S.PINK, r"$\tau_{\rm int}$")]
    for key, e, col, lab in keys:
        for j, ((law, tau, r), s) in enumerate(summ.items()):
            N = np.array(s["N"], float); y = np.abs(np.array(s[key], float))
            loc = np.log(y[1:] / y[:-1]) / np.log(N[1:] / N[:-1]) / e
            ax.plot(np.sqrt(N[1:] * N[:-1]), loc, color=col, lw=0.35, alpha=0.6, label=lab if j == 0 else None)
    ax.axhline(1, color=S.BLACK, lw=0.5, ls=":"); ax.set_xscale("log"); ax.set_ylim(0.8, 1.2)
    ax.set_xlabel(r"$N_*$"); ax.set_ylabel("local exponent / mean-field value"); ax.legend(fontsize=4.3, loc="upper right", ncol=2)
    S.title(ax, "finite-size exponents")
    ax = axs[1, 0]; y = np.linspace(-3, 3, 301)
    for (law, tau, r), dd in fs.items():
        x = dd["rows"][-1]; xg = np.array(x["crit"]["x_grid"]); Px = np.array(x["crit"]["P_x"])
        k = (x["Nv"] * tau / x["N"]) ** 0.25
        ax.plot(k * xg, Px / k, color=S.tau_color(tau), lw=0.5, alpha=0.7, ls=law_ls(law))
    ax.plot(y, quartic_density(y, rc.CUBIC["probit"]), color=S.BLACK, lw=0.9, ls=":")
    ax.plot(y, quartic_density(y, rc.CUBIC["logistic"]), color=S.BLACK, lw=0.9, ls="-.")
    ax.set_xlim(-3.2, 3.2); ax.set_xlabel(r"$y=m_v\sqrt{N_v}/N_{v,\rm eff}^{1/4}$"); ax.set_ylabel(r"$P(y)$ at $g_c$")
    ax.text(0, 0.04, "dotted: $e^{-\\pi y^4/24}$ (probit)\ndash-dot: $e^{-y^4/6}$ (logistic)", ha="center", fontsize=4.5)
    S.title(ax, "critical distribution, largest size")
    ax = axs[1, 1]
    for (law, tau, r), s in summ.items():
        ax.plot(s["N"], s["kappa"], color=S.tau_color(tau), lw=0.5, ls=law_ls(law))
    ax.set_xscale("log"); ax.set_xlabel(r"$N_*$"); ax.set_ylabel(r"$\kappa=\tau_{\rm int}\sqrt{c_vv_v}$ (sweeps)"); ax.set_ylim(1.6, 2.4)
    pb = load(R / "protocol_bias.json")
    ax2 = ax.inset_axes([0.42, 0.62, 0.55, 0.33])
    for tau, col in [(1.0, S.GREY), (2.0, S.COLD_LIGHT), (4.0, S.COLD)]:
        rr = [o for o in pb if o["tau"] == tau]
        for name, mk in [("bachtis", "o"), ("stationary", "s")]:
            ax2.errorbar([o["N"] for o in rr], [o[name]["peak_v_mean"] / o["exact_peak_v"] - 1 for o in rr], yerr=[o[name]["peak_v_se"] / o["exact_peak_v"] for o in rr],
                         fmt=mk + "-", color=col, ms=1.5, lw=0.4, mfc="white" if name == "stationary" else col)
    ax2.axhline(0, color=S.BLACK, lw=0.4); ax2.set_xscale("log"); ax2.tick_params(labelsize=4)
    ax2.set_ylabel("protocol bias", fontsize=4.3); ax2.set_xlabel("N", fontsize=4.3, labelpad=0)
    S.title(ax, "relaxation at $g_c$")
    ax = axs[1, 2]; tl = load(R / "tl_exponents.json")
    for o in tl:
        col = S.tau_color(o["tau"])
        od = [x for x in o["rows"] if x["side"] == "ordered"]; dd = [x for x in o["rows"] if x["side"] == "disordered"]
        a0 = od[0]["mabs_v"] / math.sqrt(od[0]["eps"]); b0 = dd[0]["chi_v"] * dd[0]["eps"]; c0 = od[0]["chic_v"] * od[0]["eps"]
        ax.plot([x["eps"] for x in od], [x["mabs_v"] / math.sqrt(x["eps"]) / a0 for x in od], marker="o", ms=1.4, lw=0.4, color=col, ls=law_ls(o["law"]))
        ax.plot([x["eps"] for x in dd], [x["chi_v"] * x["eps"] / b0 for x in dd], marker="s", ms=1.4, lw=0.4, color=col, ls=law_ls(o["law"]), mfc="white")
        ax.plot([x["eps"] for x in od], [x["chic_v"] * x["eps"] / c0 for x in od], marker="^", ms=1.4, lw=0.4, color=col, ls=law_ls(o["law"]), mfc="white")
    ax.axhline(1, color=S.BLACK, lw=0.5, ls=":")
    ax.set_xscale("log"); ax.set_xlabel(r"$|g-1|$"); ax.set_ylabel("scaled by the value at $|g-1|=10^{-3}$"); ax.set_ylim(0.7, 1.15)
    ax.text(1.2e-3, 0.76, r"o: $\langle|m_v|\rangle/|g-1|^{1/2}$" "\n" r"s: $\chi_v(1-g)$ (disordered)" "\n" r"$\triangle$: $\chi^c_v(g-1)$ (ordered)", fontsize=4.5)
    S.title(ax, r"$N_*=10^9$: $\beta=1/2$, $\gamma=\gamma'=1$")
    for a, l in zip(axs.flat, "abcdef"):
        S.panel(a, l, x=-0.2, y=1.03)
    fig.tight_layout(w_pad=0.9, h_pad=0.9)
    F.mkdir(exist_ok=True); fig.savefig(F / "si_mf_class.pdf"); fig.savefig(F / "si_mf_class.png", dpi=300); plt.close(fig)
    print("wrote si_mf_class")


def fig_si2():
    fsum = load(R / "full_summary.json"); cells = fsum["cells"]
    fig, axs = plt.subplots(2, 3, figsize=(7.1, 4.4))
    ax = axs[0, 0]
    cur = sorted([c for c in cells if c["machine"] == "probit" and c["tau_nominal"] == 4.0], key=lambda c: c["N"])
    for i, c in enumerate(cur):
        cv = [r for r in c["curve"] if r["w"] > 1.09]
        t = 0.3 + 0.7 * i / max(len(cur) - 1, 1)
        ax.errorbar([r["w"] for r in cv], [r["U_v_planted"] for r in cv], yerr=[r["U_v_planted_se"] for r in cv], color=plt.get_cmap("Greys")(t), lw=0.7, marker=VIS, ms=1.4, label=f"N={c['N']}")
    ax.axhline(rc.U_STAR, color=S.BLACK, lw=0.5, ls=":"); ax.axvline(((1 + math.pi * 0.2) * (1 + math.pi * 0.0125)) ** 0.25, color=S.HOT, lw=0.5, ls="--")
    ax.text(1.1395, 0.03, "annealed $w_c$", ha="right", fontsize=4.5, color=S.HOT)
    ax.set_xlim(1.10, 1.21); ax.set_ylim(0, 0.65); ax.set_xlabel(r"$w_{\rm eff}$"); ax.set_ylabel(r"$U_v$ (planted direction)"); ax.legend(fontsize=4.3, loc="upper left")
    S.title(ax, r"full simulation, $\tau=4$, $N_v=N_h$")
    ax = axs[0, 1]
    bulk = {t: load(R / f"bulk_chain_tau{t:g}.json") for t in (1, 2, 4) if (R / f"bulk_chain_tau{t:g}.json").exists()}
    for tau, col in [(1.0, S.GREY), (2.0, S.COLD_LIGHT), (4.0, S.COLD)]:
        xs = [x for x in fsum["crossings"] if x["machine"] == "probit" and abs(math.sqrt(x["beta_h"] / x["beta_v"]) - tau) < 1e-6 and x["obs"] == "U_v_planted"]
        ax.errorbar([math.sqrt(x["N_pair"][0] * x["N_pair"][1]) for x in xs], [x["U_x"] for x in xs], yerr=[x["U_se"] for x in xs], fmt=VIS, color=col, ms=2.4, lw=0.45, label=r"full, $\tau=%g$" % tau)
        xh = [x for x in fsum["crossings"] if x["machine"] == "probit" and abs(math.sqrt(x["beta_h"] / x["beta_v"]) - tau) < 1e-6 and x["obs"] == "U_h_planted"]
        ax.errorbar([math.sqrt(x["N_pair"][0] * x["N_pair"][1]) for x in xh], [x["U_x"] for x in xh], yerr=[x["U_se"] for x in xh], fmt=HID, color=col, ms=2.4, lw=0.45, mfc="white")
        if tau in bulk:
            b = bulk[tau]["rows"]
            ax.plot([math.sqrt(b[i - 1]["N"] * b[i]["N"]) for i in range(1, len(b))], [b[i]["cross_prev"]["v"]["U"] for i in range(1, len(b))], color=col, lw=0.7)
            ax.plot([math.sqrt(b[i - 1]["N"] * b[i]["N"]) for i in range(1, len(b))], [b[i]["cross_prev"]["h"]["U"] for i in range(1, len(b))], color=col, lw=0.7, ls="--")
    ax.axhline(rc.U_STAR, color=S.BLACK, lw=0.5, ls=":"); ax.set_xscale("log"); ax.set_xlabel(r"$N$ (geometric mean of the pair)"); ax.set_ylabel("U at the crossing")
    ax.legend(fontsize=4.3, loc="upper right"); S.title(ax, "Binder crossings (lines: annealed bulk)")
    ax = axs[0, 2]
    for tau, col in [(1.0, S.GREY), (2.0, S.COLD_LIGHT), (4.0, S.COLD)]:
        cc = sorted([c for c in cells if c["machine"] == "probit" and c["tau_nominal"] == tau and "u1" in c], key=lambda c: c["N"])
        ax.errorbar([c["N"] for c in cc], [c["u1"]["pv"][0] for c in cc], yerr=[c["u1"]["pv"][0] * c["u1"]["pv"][1] for c in cc], fmt=VIS + "-", color=col, ms=2.2, lw=0.6)
        ax.errorbar([c["N"] for c in cc], [c["u1"]["ph"][0] for c in cc], yerr=[c["u1"]["ph"][0] * c["u1"]["ph"][1] for c in cc], fmt=HID + "--", color=col, ms=2.4, lw=0.6, mfc="white")
    NN = np.array([400, 10000]); ax.plot(NN, 0.4 * NN ** 0.5, color=S.BLACK, lw=0.6, ls=":"); ax.text(1500, 30, r"$\propto N^{1/2}$", fontsize=5)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel(r"$N=N_v=N_h$"); ax.set_ylabel(r"connected peak $\chi^c_{\ell}$ (along $u_1$, $v_1$)")
    S.title(ax, "full simulation peaks")
    ax = axs[1, 0]
    summ = {(s["law"], s["tau"], s["r"]): s for s in load(R / "fss_summary.json")}
    for tau, col in [(2.0, S.COLD_LIGHT), (4.0, S.COLD)]:
        s = summ[("probit", tau, 1.0)]
        ax.plot(s["N"], np.array(s["ratio_at_vpeak"]) / tau, color=col, lw=0.9, label=r"rank one, $\tau=%g$" % tau)
        if tau in bulk:
            b = bulk[tau]; ax.plot([x["N"] for x in b["rows"]], [x["peak_v"]["ratio_h_over_v_at_vpeak"] / tau for x in b["rows"]], color=col, lw=0.9, ls="--", label="annealed bulk" if tau == 2 else None)
            te = tau * math.sqrt((1 + math.pi * b["dv"] ** 2 / 2) / (1 + math.pi * b["dh"] ** 2 / 2)); ax.axhline(te / tau, color=col, lw=0.4, ls=":")
        cc = sorted([c for c in cells if c["machine"] == "probit" and c["tau_nominal"] == tau and "u1" in c], key=lambda c: c["N"])
        ax.errorbar([c["N"] for c in cc], [c["ratio"] / tau for c in cc], yerr=[c["ratio_se"] / tau for c in cc], fmt=HID, color=col, ms=2.6, lw=0.45, label="full simulation" if tau == 2 else None)
    for tau, pts in {2.0: [(500, 1.675), (1000, 1.722), (2000, 1.743)], 4.0: [(500, 2.807), (1000, 2.865), (2000, 2.968)]}.items():
        ax.plot([p[0] for p in pts], [p[1] / tau for p in pts], VIS, color=S.COLD_LIGHT if tau == 2 else S.COLD, ms=2.4, mfc="white", label="run D1 (draft)" if tau == 2 else None)
    ax.set_xscale("log"); ax.set_xlabel(r"$N=N_v=N_h$"); ax.set_ylabel(r"$(\chi^c_h/\chi^c_v)/\tau$ at the visible peak"); ax.set_ylim(0.64, 1.02)
    ax.text(2e6, 0.915, r"$\tau_{\rm eff}/\tau$", fontsize=4.5, color=S.COLD_LIGHT); ax.text(2e6, 0.81, r"$\tau_{\rm eff}/\tau$", fontsize=4.5, color=S.COLD)
    ax.legend(fontsize=4.2, loc="lower right"); S.title(ax, "equal sizes, split noise levels")
    ax = axs[1, 1]; gc = load(R / "general_cells.json")
    for c in gc["cells"]:
        col = S.tau_color(c["tau"]); mk = "o" if c["img"] == "7x7" else "D"
        ax.plot(c["bulk"]["ratio"], c["measured"], mk, color=col, ms=2.4, mec=S.BLACK, mew=0.3)
        ax.plot(c["tau"], c["measured"], mk, color="none", ms=2.4, mec=col, mew=0.4)
    lim = [0.25, 16]; ax.plot(lim, lim, color=S.BLACK, lw=0.5, ls=":")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel(r"prediction (filled: annealed-bulk chain; open: $\tau$)"); ax.set_ylabel("measured peak ratio (training)")
    sm = gc["summary"]; ax.text(0.3, 9, "fit measured: $\\tau^{%.2f}r^{%.2f}$\nfit chain: $\\tau^{%.2f}r^{%.2f}$" % (sm["fit_measured"]["coef"][1], sm["fit_measured"]["coef"][2], sm["fit_bulk"]["coef"][1], sm["fit_bulk"]["coef"][2]), fontsize=4.5)
    S.title(ax, "general-grid cells")
    ax = axs[1, 2]
    hh = sorted([h for h in fsum["heat"] if h["tau_nominal"] == 4.0], key=lambda h: h["N"])
    wx = float(np.mean([x["w_x"] for x in fsum["crossings"] if x["machine"] == "probit" and abs(x["beta_h"] - 0.4) < 1e-9 and x["obs"] == "U_v_planted"]))
    for h in hh:
        h["w_c"] = wx       # centre the collapse on the measured visible Binder crossing of the full simulation
    for i, h in enumerate(hh):
        t = 0.35 + 0.65 * i / max(len(hh) - 1, 1)
        ax.plot(h["w"], h["Q_over_Q0"], color=plt.get_cmap("Oranges")(t), marker="o", ms=1.3, lw=0.7, label=f"N={h['N']}")
    if hh:
        ax.axvline(hh[0]["w_c"], color=S.GREY, lw=0.4, ls=":")
        a2 = ax.inset_axes([0.14, 0.12, 0.42, 0.38])
        for i, h in enumerate(hh):
            t = 0.35 + 0.65 * i / max(len(hh) - 1, 1)
            w = np.array(h["w"]); a2.plot((w - h["w_c"]) * math.sqrt(h["N"]), (1 - np.array(h["Q_over_Q0"])) * math.sqrt(h["N"]), color=plt.get_cmap("Oranges")(t), lw=0.6)
        a2.set_xlim(-2, 3.5); a2.set_ylim(-0.5, 8); a2.tick_params(labelsize=4)
        a2.set_xlabel(r"$(w-w_c)\sqrt{N}$", fontsize=4.3, labelpad=0); a2.set_ylabel(r"$(1-Q/Q_0)\sqrt{N}$", fontsize=4.3, labelpad=0)
    ax.set_xlim(0.95, 1.25); ax.set_xlabel(r"$w_{\rm eff}$"); ax.set_ylabel(r"$Q/Q_0$"); ax.legend(fontsize=4.3, loc="upper right"); S.title(ax, r"heat flow, $\tau=4$")
    for a, l in zip(axs.flat, "abcdef"):
        S.panel(a, l, x=-0.2, y=1.03)
    fig.tight_layout(w_pad=0.9, h_pad=0.9)
    fig.savefig(F / "si_bulk.pdf"); fig.savefig(F / "si_bulk.png", dpi=300); plt.close(fig)
    print("wrote si_bulk")


if __name__ == "__main__":
    which = sys.argv[1:] or ["si1", "si2"]
    if "si1" in which:
        fig_si1()
    if "si2" in which:
        fig_si2()
