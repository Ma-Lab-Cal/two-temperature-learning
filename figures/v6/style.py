"""Helper style and data readers shared with the v7 scripts (Open Sans at final size, panel letters 8 pt bold).
"""
import json
import math
import os
import sys
from pathlib import Path

import matplotlib as mpl  # noqa: E402

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import colors, font_manager  # noqa: E402

HERE = Path(__file__).resolve().parent
FIGS = HERE.parent
PAPERS = FIGS.parent
REPO = PAPERS.parent
DATA = PAPERS / "data" / "v52"
NEW = PAPERS / "data" / "new"
EXT = PAPERS / "data"
OUT = FIGS / "out_v6"

for _f in (Path.home() / ".local/share/fonts").glob("*.[ot]tf"):
    try:
        font_manager.fontManager.addfont(str(_f))
    except Exception:
        pass

# ---- sizes (pt, final print size) ------------------------------------------------------------------------------------------------
FS_PANEL = 8.0
FS_LABEL = 6.0
FS_TICK = 5.0
FS_LEG = 5.5
FS_NOTE = 5.5
FS_MIN = 5.0
LW = 1.0
LW_THIN = 0.6
LW_GUIDE = 0.6
LW_AX = 0.6
DASH = (0, (3.2, 1.6))
DOT = (0, (1, 1.3))
MS = 3.2
MS_HEX = 3.8
MS_SMALL = 2.2
MEW = 0.45
RUN_MEW = 1.0
FULL_MM = 183.0
COL_MM = 88.0

# ---- colours --------------------------------------------------------------------------------------------------------------------------
BLUE = "#4878a8"
BLUE_LIGHT = "#a9c1db"
BLUE_DARK = "#2f5682"
ORANGE = "#d9892b"
ORANGE_LIGHT = "#f2c792"
ORANGE_DARK = "#b06414"
GREEN = "#5f9d5d"
GREEN_LIGHT = "#bcd9b4"
GREEN_DARK = "#3f7f2d"
GRAY = "#7a7a7a"
GRAY_LIGHT = "#c4c4c4"
GRAY_PALE = "#ececec"
INK = "#2b2b2b"
PURPLE = "#6a51a3"
ROSE = "#c45c84"
BLACK = "#000000"
TEXT = "#000000"
COLD, HOT = BLUE, ORANGE
CIRCUIT, MODEL, ONE_T, PROBIT, LOGISTIC = GREEN, INK, GRAY, INK, ROSE
BAND = "#e9e9e9"
TAU_CMAP = colors.LinearSegmentedColormap.from_list("tau6", [mpl.colormaps["Purples"](0.28 + 0.72 * i / 255) for i in range(256)])
TAU_LOG2 = (-4.0, 4.0)                        # tau from 1/16 to 16 spans the map
HEAT_CMAP = "magma"
FEAT_CMAP = "PRGn"
CLOUD_CMAP = colors.LinearSegmentedColormap.from_list("cloud", ["#ffffff", "#d6d6d6", "#7d7d7d", "#2e2e2e", "#000000"])
SPIN_CMAP = colors.ListedColormap(["#ffffff", "#1c1c1c"])

# ---- notation -------------------------------------------------------------------------------------------------------------------------
L_TAU = r"Temperature ratio $\tau=T_v/T_h$"
L_R = r"Layer ratio $r=N_h/N_v$"
L_WEFF = r"Effective coupling $w_{\rm eff}$"
L_Q = r"Heat flow $Q/Q_0$"
L_E = r"Ordered overlap $e$"
L_CHI = r"Susceptibility $\chi$"
L_RATIO = r"$\chi_h/\chi_v$"
L_UPD = "Training update"


def tau_color(tau):
    lo, hi = TAU_LOG2
    return TAU_CMAP((math.log2(tau) - lo) / (hi - lo))


def tau_label(tau):
    return {0.5: "1/2", 0.25: "1/4", 0.125: "1/8", 0.0625: "1/16", 2.0: "2", 4.0: "4", 8.0: "8", 1.0: "1", 16.0: "16"}.get(round(float(tau), 6), "%g" % tau)


def layer_colors(tau):
    """(visible, hidden) colours of a machine at tau = T_v/T_h: colder layer BLUE, hotter ORANGE, GRAY at one temperature."""
    if abs(tau - 1) < 1e-9:
        return GRAY, GRAY
    return (HOT, COLD) if tau > 1 else (COLD, HOT)


def nstar(nv, nh, tau):
    return (1.0 + tau) / (tau / nh + 1.0 / nv)


# ---- figure, axes and panel letters ---------------------------------------------------------------------------------------------------
def setup():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Open Sans", "Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": FS_LABEL, "axes.labelsize": FS_LABEL, "axes.titlesize": FS_LABEL, "legend.fontsize": FS_LEG,
        "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK,
        "axes.linewidth": LW_AX, "xtick.major.width": LW_AX, "ytick.major.width": LW_AX, "xtick.minor.width": 0.45, "ytick.minor.width": 0.45,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "xtick.major.pad": 1.6, "ytick.major.pad": 1.6, "axes.labelpad": 2.0, "axes.titlepad": 2.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": BLACK, "axes.labelcolor": TEXT,
        "xtick.color": BLACK, "ytick.color": BLACK, "text.color": TEXT,
        "lines.linewidth": LW, "lines.markersize": MS, "lines.markeredgewidth": MEW,
        "legend.frameon": False, "legend.handlelength": 1.4, "legend.handletextpad": 0.4, "legend.borderaxespad": 0.2,
        "legend.labelspacing": 0.25, "legend.columnspacing": 0.9,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "mathtext.fontset": "custom", "mathtext.rm": "Open Sans", "mathtext.it": "Open Sans:italic", "mathtext.bf": "Open Sans:bold",
        "mathtext.sf": "Open Sans", "mathtext.fallback": "stixsans",
        "figure.facecolor": "white", "savefig.facecolor": "white", "axes.unicode_minus": True,
    })


def figure(h_mm, w_mm=FULL_MM):
    setup()
    fig = plt.figure(figsize=(w_mm / 25.4, h_mm / 25.4))
    fig._wmm, fig._hmm = w_mm, h_mm
    return fig


def axmm(fig, x, y, w, h, **kw):
    """Axes at (x, y) mm from the top-left corner of the figure, size (w, h) mm."""
    return fig.add_axes([x / fig._wmm, 1 - (y + h) / fig._hmm, w / fig._wmm, h / fig._hmm], **kw)


def letter(fig, x_mm, y_mm, s):
    """Panel letter, 8 pt bold lower case, its top-left corner at (x, y) mm from the figure's top-left corner."""
    fig.text(x_mm / fig._wmm, 1 - y_mm / fig._hmm, s, fontsize=FS_PANEL, fontweight="bold", ha="left", va="top", color=BLACK)


def frame(ax, lw=0.6, color=BLACK):
    """Image panel: no ticks, thin black frame on all four sides."""
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(lw)
        sp.set_color(color)


def blank(ax, xlim=(0, 10), ylim=(0, 10)):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")


def text(ax, x, y, s, color=TEXT, size=FS_NOTE, ha="left", va="center", transform=None, **kw):
    return ax.text(x, y, s, color=color, fontsize=size, ha=ha, va=va, transform=transform or ax.transData, **kw)


def head(ax, s, size=FS_LABEL, **kw):
    """Short panel label above the axes (not a sentence)."""
    return ax.set_title(s, fontsize=size, pad=kw.pop("pad", 2.5), **kw)


def log_axis(axis, ticks, labels=None, minor=False):
    axis.set_major_locator(mpl.ticker.FixedLocator(ticks))
    axis.set_major_formatter(mpl.ticker.FixedFormatter(labels or ["%g" % t for t in ticks]))
    if not minor:
        axis.set_minor_locator(mpl.ticker.NullLocator())


def pow10(axis, lo, hi):
    axis.set_major_locator(mpl.ticker.LogLocator(base=10, numticks=12))
    axis.set_major_formatter(mpl.ticker.LogFormatterMathtext())
    axis.set_minor_locator(mpl.ticker.LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=12))
    axis.set_minor_formatter(mpl.ticker.NullFormatter())


def marker(layer):
    return ("s", MS) if layer == "v" else ("h", MS_HEX)


def colorbar(fig, cax, cmap, vmin, vmax, ticks, labels=None, label=None, orientation="horizontal", log2=False):
    norm = colors.Normalize(vmin, vmax)
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation=orientation)
    cb.set_ticks(ticks)
    if labels:
        cb.set_ticklabels(labels)
    cb.ax.tick_params(labelsize=FS_TICK, length=1.8, width=0.45, pad=1.2)
    cb.outline.set_linewidth(0.5)
    if label:
        cb.set_label(label, fontsize=FS_NOTE, labelpad=1.5)
    return cb


def tau_colorbar(fig, cax, orientation="vertical", label=r"$\tau$", ticks=(1 / 16, 1 / 4, 1, 4, 16)):
    lo, hi = TAU_LOG2
    cb = colorbar(fig, cax, TAU_CMAP, lo, hi, [math.log2(t) for t in ticks], [tau_label(t) for t in ticks], label, orientation)
    return cb


# ---- data -----------------------------------------------------------------------------------------------------------------------------
def load_json(p):
    with open(p) as f:
        return json.load(f)


def npz(name):
    z = np.load(DATA / name, allow_pickle=False)
    return {k: z[k] for k in z.files}


def general2t_curves():
    """The landed general-2t rows (not the circuit arm): dicts with w, cv, ch, st and the peaks pv, ph; ex marks the running example."""
    R = load_json(DATA / "general2t_curves.json")["runs"]
    out = []
    for name, c in R.items():
        if c["arm"] == "paper":
            continue
        arr = lambda k: np.array([np.nan if x is None else x for x in c[k]], float)
        w, cv, ch, st = arr("weff"), arr("chiv"), arr("chih"), arr("step")
        ok = np.isfinite(w) & (w < 1.9)
        out.append(dict(name=name, nv=c["nv"], nh=c["nh"], tau=c["tau"], arm=c["arm"], seed=c["seed"], w=w[ok], cv=cv[ok], ch=ch[ok], st=st[ok],
                        pv=float(np.nanmax(cv[ok])), ph=float(np.nanmax(ch[ok])), ex=(c["nv"] == 196 and c["nh"] == 784 and c["arm"] == "rbm_y1")))
    return out


# ---- numbers written on the figures ----------------------------------------------------------------------------------------------------
_NUMS = []


def val(fig_name, label_, value, source, fmt="%.2f"):
    """Log a number written on a figure with the stored file it comes from; returns the formatted string."""
    s = fmt % value if isinstance(value, (float, int, np.floating, np.integer)) and "%s" not in fmt else (fmt % value)
    _NUMS.append(dict(figure=fig_name, label=label_, shown=s, source=source))
    return s


def ext(p):
    """Path of a file outside the repository, as written in the numbers table."""
    return str(p).replace(str(PAPERS) + "/", "")


def rel(p):
    try:
        return str(Path(p).resolve().relative_to(REPO))
    except ValueError:
        return ext(p)


# ---- checks and saving --------------------------------------------------------------------------------------------------------------
def check(fig):
    """Text between 5 and 7 pt (panel letters 8 pt), nothing outside the figure, no two texts overlapping."""
    from matplotlib.text import Text
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    dpi = fig.dpi
    W, H = fig.get_size_inches() * 72
    skip = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            tol = 1e-9 + 1e-6 * abs(hi - lo)
            for tk in axis.majorTicks + axis.minorTicks:
                for lab in (tk.label1, tk.label2):
                    try:
                        loc = tk.get_loc()
                    except Exception:
                        continue
                    if (not ax.axison) or loc is None or loc < lo - tol or loc > hi + tol:
                        skip.add(id(lab))
    items = []
    for t in fig.findobj(Text):
        s = t.get_text().strip()
        if not s or not t.get_visible() or id(t) in skip:
            continue
        bb = t.get_window_extent(rend)
        b = (bb.x0 * 72 / dpi, bb.y0 * 72 / dpi, bb.x1 * 72 / dpi, bb.y1 * 72 / dpi)
        if b[2] - b[0] < 0.5 or b[3] - b[1] < 0.5:
            continue
        items.append((t, s, b))
    warns = []
    for t, s, b in items:
        size = t.get_fontsize()
        is_letter = len(s) == 1 and t.get_fontweight() in ("bold", 700) and abs(size - FS_PANEL) < 1e-6
        if not is_letter and not (FS_MIN - 1e-6 <= size <= 7.0 + 1e-6):
            warns.append("size %.2f pt: %r" % (size, s[:40]))
        if b[0] < -0.5 or b[1] < -0.5 or b[2] > W + 0.5 or b[3] > H + 0.5:
            warns.append("outside figure: %r" % s[:40])
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, c = items[i][2], items[j][2]
            ox = min(a[2], c[2]) - max(a[0], c[0])
            oy = min(a[3], c[3]) - max(a[1], c[1])
            if ox > 0.6 and oy > 0.6:
                warns.append("overlap %.1fx%.1f pt: %r / %r" % (ox, oy, items[i][1][:30], items[j][1][:30]))
    return warns


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    warns = check(fig)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=400)
    plt.close(fig)
    nums = [n for n in _NUMS if n["figure"] == name]
    d = HERE / "_numbers"
    d.mkdir(exist_ok=True)
    json.dump(nums, open(d / f"{name}.json", "w"), indent=1)
    print("wrote %s (%d numbers logged, %d warnings)" % (name, len(nums), len(warns)))
    for w in warns:
        print("   WARN", w)
    return warns
