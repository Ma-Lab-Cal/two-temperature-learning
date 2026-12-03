"""The two-temperature theory scout (task clln-e4-rkm-theory, RESEARCH_PLAN.md effort 4, the RKM thread).

The binarized Kirchhoff machine (clln_edges/rkm.py TwinRKM, the paper's form) updates its hidden comparators with threshold noise
sigma_t,h = (v0/2) / sqrt(beta N_v) and its visible ones with sigma_t,v = (v0/2) / sqrt(beta N_h) (results/e4_rkm_disorder/derivation.md):
written as inverse temperatures, beta_h is proportional to sqrt(beta N_v) and beta_v to sqrt(beta N_h), so off the diagonal no single
energy generates both conditionals, the chain breaks detailed balance and its stationary state is a two-temperature non-equilibrium
steady state. This driver holds the mean-field theory of that chain (Part 2 of the report, `predict`), its declaration (`declare`), the
static planted-coupling rows that check it (`static`, `queue`: block-Gibbs chains on W = W_0 + lambda xi eta^T, the layer magnetizations
along the planted mode, the layer susceptibilities, on the circuit, the matched probit RBM with two betas and the plain logistic RBM),
the learning rows at a fixed product beta_h beta_v (`learn`, on the disorder scout's Run with the two-beta ProbitRBM) and the analysis.

The mean-field theory (the report's Part 2, in the notation of the predictions file): along a planted direction (xi, eta) the layer
magnetizations m_v = xi . s / N_v and m_h = eta . tau / N_h obey, in the large-size limit with the random bulk W_0 averaged as a Gaussian
field of variance D^2 in threshold-noise units,
    m_h = F_h(m_v) = erf( (sqrt(pi) / 2) K_h^0 m_v / sqrt(1 + D_h^2) ),   m_v = F_v(m_h) = erf( (sqrt(pi) / 2) K_v^0 m_h / sqrt(1 + D_v^2) )
(the probit machines; the logistic RBM has F_h(m) = E_z tanh(K_h^0 m + D_h z)), with the bare per-layer gains K_h^0 = sqrt(2 / pi) g_h lambda N_v,
K_v^0 = sqrt(2 / pi) g_v lambda N_h (g_h = sqrt(beta_h N_v) / M_h the comparator's gain on the field, M_h the conductance normalization or
the probit's frozen c_h). The renormalized gains K_h = K_h^0 / sqrt(1 + D_h^2), K_v = K_v^0 / sqrt(1 + D_v^2) have the round-trip product
g = K_h K_v and the ratio rho = K_h / K_v = sqrt(beta_h N_v / (beta_v N_h)) (the circuit and the probit; the logistic RBM N_v / N_h).
Paramagnetic instability at g = 1 (the product alone). Ordered state: the fixed point of F_v o F_h; near onset m_h / m_v -> K_h = sqrt(g rho).
Paramagnetic layer susceptibilities (the stationary variance of the linear two-step chain with the spins' conditional variances 1 - q):
    chi_v = N_v var(m_v) = [(1 - q_v) + K_v^2 (1 - q_h) N_v / N_h] / (1 - g^2),   chi_h = [(1 - q_h) + K_h^2 (1 - q_v) N_h / N_v] / (1 - g^2),
so chi_h / chi_v -> (1 + g / rho) / (1 + g rho) (times the bulk factors), 1 / rho at the onset; the equilibrium RBM gives (1 - q_h) / (1 - q_v)
at every g (1 without the bulk). Finite-size peak of the composed cubic map at g = 1: chi_v,peak = 0.934 sqrt(N_v), chi_h,peak = 0.934 sqrt(N_h)
for the probit machines (each layer its own size; the logistic RBM 1.17 sqrt(N_v N_h / (N_v + N_h)) on both layers).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clln_edges import rkm  # noqa: E402
from clln_edges.paths import results_dir  # noqa: E402

EXP = "e4_rkm_theory"
ROOT = results_dir(EXP)
COORD = Path("coord/clln_edges_rkm_theory_agent.json")
PACE_SH = "results/e8_ngspice_28x28_opt/pace.sh"

BETA = 0.1
V0 = rkm.V0
SIGMA0 = 1e-3          # S, the circuit's and the probit's init
G_LEAK = 1e-4          # S, the circuit's leak (the collapse scout's setting)
BULK_WEFF_INIT = 0.632  # the plain RBM's init rule: sigma_rbm = 0.632 / (sqrt N_v + sqrt N_h) (the Bachtis scout; derivation.md item 3)
MACHINES = ("circuit", "probit", "rbm")
WORKING_SHAPES = {"w0p5": (125, 500), "w1": (250, 250), "w2": (500, 125)}      # amendment 1: N 100 to 500 for the non-exponent quantities
BRIEF_SHAPES = {"a": (500, 2000), "d1000": (1000, 1000), "b": (2000, 500)}       # the brief's shapes: the scaling statements
GAINS_ORDERED = (1.2, 1.5, 2.0)
GAINS_PARA = (0.3, 0.6, 0.85)                                                   # amendment 2: targets of the loop's top eigenvalue g_top (kind para)
SPLITS = {"s1": (0.1, 0.1), "s4": (0.2, 0.05), "s025": (0.05, 0.2)}            # (beta_h, beta_v) at the product 0.01
SPLIT_SHAPE = (250, 250)                                                        # the equal-size shape of the split rows (amendment 1)
N_REAL_WORK = 6
N_REAL_BRIEF = 1
CHAINS = 256
SWEEPS = 600
BURN = 200
CHAINS_BIG = 128
SWEEPS_BIG = 400
BURN_BIG = 120
ONSET_GRID = tuple(round(0.6 + 0.05 * i, 2) for i in range(19))                # w_eff^2 bare round-trip gains 0.6 to 1.5 for the onset scan
ONSET_FINE = tuple(round(0.50 + 0.025 * i, 3) for i in range(25))               # amendment 3: 0.50 to 1.10 in steps of 0.025, 6 realizations, the 1/chi extrapolation


def jdump(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=float)


def jload(path):
    with open(path) as f:
        return json.load(f)


def log(path, msg):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    line = f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {msg}"
    with open(path, "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# the mean-field theory (Part 2)
# ---------------------------------------------------------------------------------------------------------------------
_GH = np.polynomial.hermite_e.hermegauss(80)


def gauss_expect(f):
    """E_z f(z) for z ~ N(0, 1) by 80-point Gauss-Hermite quadrature (probabilists')."""
    x, w = _GH
    return float(np.sum(w * f(x)) / math.sqrt(2 * math.pi))


def probit_layer(K0, D2):
    """One probit layer with bare gain K0 and bulk-field variance D2 (threshold-noise units): the magnetization map, its slope at 0
    (the renormalized gain K), the spins' mean squared conditional mean q (E erf^2(D z / sqrt 2) = (2/pi) asin(D2 / (1 + D2))) and the
    slope-suppression factor at a mode-1 operating field a (the cascade's S)."""
    K = K0 / math.sqrt(1.0 + D2)
    q = (2.0 / math.pi) * math.asin(D2 / (1.0 + D2))
    from scipy.special import erf as _erf

    def F(m):
        return float(_erf((math.sqrt(math.pi) / 2.0) * K0 * m / math.sqrt(1.0 + D2)))

    def S(a):
        return math.exp(-a * a / (2.0 * (1.0 + D2)))

    return dict(F=F, K=K, q=q, S=S, kind="probit", K0=K0, D2=D2)


def logistic_layer(K0, D2):
    """One logistic (tanh) layer: F(m) = E_z tanh(K0 m + D z), slope K0 (1 - q), q = E tanh^2(D z)."""
    D = math.sqrt(max(D2, 0.0))
    q = gauss_expect(lambda z: np.tanh(D * z) ** 2)
    K = K0 * (1.0 - q)

    def F(m):
        return gauss_expect(lambda z: np.tanh(K0 * m + D * z))

    def S(a):
        return gauss_expect(lambda z: 1.0 - np.tanh(a + D * z) ** 2) / (1.0 - q)

    return dict(F=F, K=K, q=q, S=S, kind="logistic", K0=K0, D2=D2)


def ordered_fixed_point(Lh, Lv):
    """The ordered branch of m_v = F_v(F_h(m_v)) by bisection on (0, 1]; (m_v, m_h), zeros when g <= 1."""
    g = Lh["K"] * Lv["K"]
    if g <= 1.0:
        return 0.0, 0.0, g
    h = lambda m: Lv["F"](Lh["F"](m)) - m          # noqa: E731
    lo, hi = 1e-9, 1.0
    if h(hi) > 0:
        return 1.0, Lh["F"](1.0), g
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if h(mid) > 0:
            lo = mid
        else:
            hi = mid
    mv = 0.5 * (lo + hi)
    return mv, Lh["F"](mv), g


def para_susceptibilities(Lh, Lv, n_v, n_h):
    """The stationary variances of the linearized two-step chain: chi_v = N_v var(m_v), chi_h = N_h var(m_h) (the module docstring)."""
    Kh, Kv, qh, qv = Lh["K"], Lv["K"], Lh["q"], Lv["q"]
    g = Kh * Kv
    if g >= 1.0:
        return dict(chi_v=float("inf"), chi_h=float("inf"), ratio=float("nan"), g=g)
    chi_v = ((1 - qv) + Kv * Kv * (1 - qh) * n_v / n_h) / (1 - g * g)
    chi_h = ((1 - qh) + Kh * Kh * (1 - qv) * n_h / n_v) / (1 - g * g)
    return dict(chi_v=chi_v, chi_h=chi_h, ratio=chi_h / chi_v, g=g)


def folded_mean(lam, sigma):
    """E|N(0, sigma^2) + lam| / sigma: the circuit's conductance normalization per coupling with a planted amplitude lam."""
    from scipy.special import erf as _erf
    r = lam / sigma
    return math.sqrt(2 / math.pi) * math.exp(-r * r / 2) + r * _erf(r / math.sqrt(2))


def layers_for(machine, n_v, n_h, lam, beta_h, beta_v, sigma0=SIGMA0, sigma_rbm=None, bulk=True):
    """The two layers' maps for a planted amplitude lam on each machine (ensemble-averaged forms):
    probit: g_h = sqrt(beta_h N_v) / c_h, c_h = N_v sigma0 sqrt(2/pi); K_h^0 = sqrt(2/pi) g_h lam N_v = sqrt(beta_h N_v) lam / sigma0; D_h^2 = pi beta_h / 2.
    circuit: the same with M_h = N_v sigma0 fold(lam / sigma0) in place of c_h (the planted part raises the normalization) and the leak.
    rbm (logistic): K_h^0 = lam N_v, D_h^2 = N_v sigma_rbm^2."""
    if machine == "rbm":
        s = sigma_rbm if sigma_rbm is not None else BULK_WEFF_INIT / (math.sqrt(n_v) + math.sqrt(n_h))
        s = s if bulk else 0.0
        return logistic_layer(lam * n_v, n_v * s * s), logistic_layer(lam * n_h, n_h * s * s)
    if machine == "probit":
        c_h = n_v * sigma0 * math.sqrt(2 / math.pi); c_v = n_h * sigma0 * math.sqrt(2 / math.pi)
    else:
        c_h = n_v * sigma0 * folded_mean(lam, sigma0) + G_LEAK; c_v = n_h * sigma0 * folded_mean(lam, sigma0) + G_LEAK
    g_h = math.sqrt(beta_h * n_v) / c_h; g_v = math.sqrt(beta_v * n_h) / c_v
    Kh0 = math.sqrt(2 / math.pi) * g_h * lam * n_v; Kv0 = math.sqrt(2 / math.pi) * g_v * lam * n_h
    Dh2 = g_h * g_h * n_v * sigma0 * sigma0 if bulk else 0.0; Dv2 = g_v * g_v * n_h * sigma0 * sigma0 if bulk else 0.0
    return probit_layer(Kh0, Dh2), probit_layer(Kv0, Dv2)


def lam_for_gain(machine, n_v, n_h, g_target, beta_h, beta_v, bare=False, **kw):
    """The planted amplitude that puts the RENORMALIZED round-trip gain g = K_h K_v (or the bare w_eff^2 = K_h^0 K_v^0) at g_target, by bisection."""
    def gain(lam):
        Lh, Lv = layers_for(machine, n_v, n_h, lam, beta_h, beta_v, **kw)
        return (Lh["K0"] * Lv["K0"]) if bare else (Lh["K"] * Lv["K"])
    lo, hi = 1e-12, 1.0
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        if gain(mid) < g_target:
            lo = mid
        else:
            hi = mid
    return math.sqrt(lo * hi)


def predict_row(machine, n_v, n_h, g_target, beta_h=BETA, beta_v=BETA, second_mode_gain=None, **kw):
    """Every Part 2 number for one (machine, shape, gain): lam, the bare and renormalized gains, rho, the ordered magnetizations and their
    ratio, the paramagnetic susceptibilities and ratio, the onset in bare w_eff^2, the cascade's second-mode threshold at this operating
    point, the finite-size peak heights."""
    lam = lam_for_gain(machine, n_v, n_h, g_target, beta_h, beta_v, **kw)
    Lh, Lv = layers_for(machine, n_v, n_h, lam, beta_h, beta_v, **kw)
    mv, mh, g = ordered_fixed_point(Lh, Lv)
    out = dict(machine=machine, n_v=n_v, n_h=n_h, beta_h=beta_h, beta_v=beta_v, g_target=g_target, lam=lam, K_h0=Lh["K0"], K_v0=Lv["K0"],
               D_h2=Lh["D2"], D_v2=Lv["D2"], q_h=Lh["q"], q_v=Lv["q"], K_h=Lh["K"], K_v=Lv["K"], g=g, weff2_bare=Lh["K0"] * Lv["K0"],
               rho=Lh["K"] / Lv["K"], m_v=mv, m_h=mh, ratio_m=(mh / mv if mv > 0 else float("nan")),
               ratio_m_onset=math.sqrt(Lh["K"] / Lv["K"]) if abs(g - 1) < 1e-9 else math.sqrt(g * Lh["K"] / Lv["K"]) / math.sqrt(g),
               onset_weff2_bare=(Lh["K0"] * Lv["K0"]) / g if g > 0 else float("nan"),
               peak_chi_v=(0.934 * math.sqrt(n_v) if machine != "rbm" else 1.17 * math.sqrt(n_v * n_h / (n_v + n_h))),
               peak_chi_h=(0.934 * math.sqrt(n_h) if machine != "rbm" else 1.17 * math.sqrt(n_v * n_h / (n_v + n_h))))
    out.update({f"para_{k}": v for k, v in para_susceptibilities(Lh, Lv, n_v, n_h).items()})
    if mv > 0:
        a_h = (math.sqrt(math.pi) / 2) * Lh["K0"] * mv if Lh["kind"] == "probit" else Lh["K0"] * mv
        a_v = (math.sqrt(math.pi) / 2) * Lv["K0"] * mh if Lv["kind"] == "probit" else Lv["K0"] * mh
        Sh, Sv = Lh["S"](a_h), Lv["S"](a_v)
        out.update(S_h=Sh, S_v=Sv, cascade_g2_threshold=1.0 / (Sh * Sv), cascade_ratio_g2_over_g1=1.0 / (Sh * Sv * g))
    return out


def cmd_predict(a):
    """Part 2 as numbers: the brief's shapes and the working shapes, the three machines, the ordered gains, the paramagnetic gains, the
    splits at equal size, the onset and the cascade threshold; predictions.json and predictions.md."""
    rows = []
    shapes = dict(BRIEF_SHAPES); shapes.update(WORKING_SHAPES); shapes["split"] = SPLIT_SHAPE
    for key, (n_v, n_h) in shapes.items():
        for machine in MACHINES:
            for g in GAINS_ORDERED + GAINS_PARA:
                r = predict_row(machine, n_v, n_h, g); r["shape"] = key; r["split"] = "s1"; rows.append(r)
    for sk, (bh, bv) in SPLITS.items():
        for machine in ("probit", "circuit"):
            for g in GAINS_ORDERED + GAINS_PARA:
                r = predict_row(machine, SPLIT_SHAPE[0], SPLIT_SHAPE[1], g, bh, bv); r["shape"] = "split"; r["split"] = sk; rows.append(r)
    # the onset in bare w_eff^2 at every split (the probit, with and without the bulk) and the plain RBM
    onset = {}
    for sk, (bh, bv) in SPLITS.items():
        for machine in ("probit", "circuit"):
            r = predict_row(machine, SPLIT_SHAPE[0], SPLIT_SHAPE[1], 1.0, bh, bv)
            onset[f"{machine}_{sk}"] = dict(weff2_bare=r["onset_weff2_bare"], weff_bare=math.sqrt(r["onset_weff2_bare"]), D_h2=r["D_h2"], D_v2=r["D_v2"], rho=r["rho"])
        r = predict_row("probit", SPLIT_SHAPE[0], SPLIT_SHAPE[1], 1.0, bh, bv, bulk=False)
        onset[f"probit_nobulk_{sk}"] = dict(weff2_bare=r["onset_weff2_bare"], note="no bulk (W_0 = 0): the onset at the bare product 1")
    r = predict_row("rbm", SPLIT_SHAPE[0], SPLIT_SHAPE[1], 1.0)
    onset["rbm_s1"] = dict(weff2_bare=r["onset_weff2_bare"], weff_bare=math.sqrt(r["onset_weff2_bare"]), q_h=r["q_h"], q_v=r["q_v"])
    for key, (n_v, n_h) in BRIEF_SHAPES.items():
        for machine in MACHINES:
            r = predict_row(machine, n_v, n_h, 1.0)
            onset[f"{machine}_{key}"] = dict(weff2_bare=r["onset_weff2_bare"], weff_bare=math.sqrt(r["onset_weff2_bare"]), rho=r["rho"], ratio_m_onset=math.sqrt(r["rho"]),
                                              chi_ratio_onset=(1 - r["q_h"] + r["K_h"] ** 2 * (1 - r["q_v"]) * n_h / n_v) / (1 - r["q_v"] + r["K_v"] ** 2 * (1 - r["q_h"]) * n_v / n_h),
                                              peak_chi_v=r["peak_chi_v"], peak_chi_h=r["peak_chi_h"])
    out = dict(rows=rows, onset=onset, generated=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               notes=["g is the renormalized round-trip gain K_h K_v (the quantity in the fixed-point equations); weff2_bare = K_h^0 K_v^0 is the scouts' w_eff^2 along the planted direction",
                      "the circuit's conductance normalization is the folded-normal mean N sigma0 fold(lam / sigma0) plus the leak; the probit's is frozen at c = N sigma0 sqrt(2/pi)",
                      "the plain RBM's bulk is the Bachtis init sigma_rbm = 0.632 / (sqrt N_v + sqrt N_h); its layer maps are E_z tanh(K0 m + D z)",
                      "para_chi_* are the stationary variances of the linearized alternating chain (infinite size); the ratio's onset limit is 1 / rho for the two-temperature machines and (1 - q_h) / (1 - q_v) for the equilibrium RBM at every g",
                      "cascade_g2_threshold: a second orthogonal planted mode orders when its own round-trip gain exceeds 1 / (S_h S_v) at the mode-1 operating point"])
    jdump(out, ROOT / "predictions.json")
    write_predictions_md(out)
    print(json.dumps(onset, indent=1))


def write_predictions_md(P):
    L = ["# Part 2 predictions as numbers (predictions.json; `e4_rkm_theory.py predict`)", "",
         "g the renormalized round-trip gain, rho = K_h / K_v, m the ordered layer magnetizations along the planted mode, chi the paramagnetic layer susceptibilities (N var m), the ratio chi_h / chi_v.", "",
         "| shape | N_v | N_h | split | machine | g | lam | w_eff^2 bare | rho | m_v | m_h | m_h / m_v | chi_v | chi_h | chi_h / chi_v | S_h | S_v | g2 threshold |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in P["rows"]:
        f = lambda k, fmt="{:.3f}": (fmt.format(r[k]) if k in r and isinstance(r[k], (int, float)) and math.isfinite(r[k]) else "-")  # noqa: E731
        L.append(f"| {r['shape']} | {r['n_v']} | {r['n_h']} | {r['split']} | {r['machine']} | {r['g_target']} | {f('lam', '{:.3e}')} | {f('weff2_bare')} | {f('rho')} | {f('m_v')} | {f('m_h')} | {f('ratio_m')} | {f('para_chi_v', '{:.2f}')} | {f('para_chi_h', '{:.2f}')} | {f('para_ratio')} | {f('S_h')} | {f('S_v')} | {f('cascade_g2_threshold')} |")
    L += ["", "## The onset in the bare w_eff^2 (the scouts' effective coupling squared) and the onset-limit ratios", "", "| key | w_eff^2 bare at g = 1 | w_eff bare | rho | m_h / m_v at onset | chi_h / chi_v at onset | peak chi_v | peak chi_h |", "|---|---|---|---|---|---|---|---|"]
    for k, v in P["onset"].items():
        g = lambda kk, fmt="{:.3f}": (fmt.format(v[kk]) if kk in v and isinstance(v[kk], (int, float)) and math.isfinite(v[kk]) else "-")  # noqa: E731
        L.append(f"| {k} | {g('weff2_bare')} | {g('weff_bare')} | {g('rho')} | {g('ratio_m_onset')} | {g('chi_ratio_onset')} | {g('peak_chi_v', '{:.1f}')} | {g('peak_chi_h', '{:.1f}')} |")
    (ROOT / "predictions.md").write_text("\n".join(L) + "\n")


# ---------------------------------------------------------------------------------------------------------------------
# the static planted-coupling rows (Part 3)
# ---------------------------------------------------------------------------------------------------------------------
def run_id(machine, n_v, n_h, g, real, split="s1", kind="ord", bulk=True):
    gtag = ("{:g}".format(g)).replace(".", "p")
    return f"{kind}_{machine}_nv{n_v}_nh{n_h}_g{gtag}_{split}{'' if bulk else '_nobulk'}_r{real}"


def planted_vectors(n_v, n_h, real):
    rng = np.random.default_rng(7919 * real + 17)
    xi = rng.choice([-1.0, 1.0], size=n_v); eta = rng.choice([-1.0, 1.0], size=n_h)
    return xi, eta


def build_model(machine, n_v, n_h, lam, real, beta_h, beta_v, bulk=True, device="cpu"):
    """The machine with W = W_0 + lam xi eta^T (W_0 the init of seed `real`, zero when bulk is False), the planted vectors and the
    per-layer bare gains and bulk variances read from the ACTUAL matrix (the matrix-exact mean-field input)."""
    import torch
    xi, eta = planted_vectors(n_v, n_h, real)
    xi_t = torch.tensor(xi, dtype=torch.float64); eta_t = torch.tensor(eta, dtype=torch.float64)
    P = lam * xi_t[:, None] * eta_t[None, :]
    if machine == "rbm":
        s = BULK_WEFF_INIT / (math.sqrt(n_v) + math.sqrt(n_h))
        m = rkm.BinaryRBM(n_v, n_h, s if bulk else 0.0, real, device=device, dtype=torch.float32)
        W0 = m.W.double().clone(); m.W = (W0 + P).to(m.dtype)
        Kh0 = float(lam * n_v); Kv0 = float(lam * n_h)
        Dh2 = float((W0 ** 2).sum(0).mean()); Dv2 = float((W0 ** 2).sum(1).mean())
        half = 1.0
        xi_u, eta_u = xi_t.to(m.dtype), eta_t.to(m.dtype)
        Wd = m.W.double(); qh_lin = logistic_layer(1.0, Dh2)["q"]; qv_lin = logistic_layer(1.0, Dv2)["q"]
        Jlin = Wd * (1.0 - qh_lin); Jplin = Wd * (1.0 - qv_lin)
    elif machine == "probit":
        m = rkm.ProbitRBM(n_v, n_h, SIGMA0, real, BETA, device=device, dtype=torch.float32, beta_h=beta_h, beta_v=beta_v)
        W0 = (m.W.double().clone() if bulk else torch.zeros(n_v, n_h, dtype=torch.float64)); m.W = (W0 + P).to(m.dtype)
        Kh0 = float(math.sqrt(2 / math.pi) * m.g_h * lam * n_v); Kv0 = float(math.sqrt(2 / math.pi) * m.g_v * lam * n_h)
        Dh2 = float(m.g_h ** 2 * (W0 ** 2).sum(0).mean()); Dv2 = float(m.g_v ** 2 * (W0 ** 2).sum(1).mean())
        half = 1.0
        xi_u, eta_u = xi_t.to(m.dtype), eta_t.to(m.dtype)
        Wd = m.W.double()
        Jlin = math.sqrt(2 / math.pi) * m.g_h * Wd / math.sqrt(1 + Dh2); Jplin = math.sqrt(2 / math.pi) * m.g_v * Wd / math.sqrt(1 + Dv2)
    else:
        cfg = rkm.RKMConfig(n_v=n_v, n_h=n_h, law="linear", form="binarized", v0=V0, beta_paper=BETA, beta_h=beta_h, beta_v=beta_v,
                            g_leak=G_LEAK, sigma0=SIGMA0, seed=real)
        m = rkm.TwinRKM(cfg, rkm.LinearLaw(), device=device)
        W0 = m.W.double().clone() if bulk else torch.zeros(n_v, n_h, dtype=torch.float64); m.W = (W0 + P).to(m.dtype)
        Mh = m.W.abs().sum(0) + m.b.abs() + G_LEAK; Mv = m.W.abs().sum(1) + m.a.abs() + G_LEAK
        gh = math.sqrt(beta_h * n_v) / Mh; gv = math.sqrt(beta_v * n_h) / Mv            # per-node comparator gains on the field (spin units)
        Kh0 = float(math.sqrt(2 / math.pi) * (eta_t * gh * (m.W.T @ xi_t)).mean()); Kv0 = float(math.sqrt(2 / math.pi) * (xi_t * gv * (m.W @ eta_t)).mean())
        Dh2 = float((gh ** 2 * (W0 ** 2).sum(0)).mean()); Dv2 = float((gv ** 2 * (W0 ** 2).sum(1)).mean())
        half = 0.5 * V0
        xi_u, eta_u = xi_t.to(m.dtype), eta_t.to(m.dtype)
        Wd = m.W.double()
        Jlin = math.sqrt(2 / math.pi) * Wd * gh[None, :] / math.sqrt(1 + Dh2); Jplin = math.sqrt(2 / math.pi) * Wd * gv[:, None] / math.sqrt(1 + Dv2)
    kind = "logistic" if machine == "rbm" else "probit"
    Lh = (logistic_layer if kind == "logistic" else probit_layer)(Kh0, Dh2); Lv = (logistic_layer if kind == "logistic" else probit_layer)(Kv0, Dv2)
    lin = linear_chain(Jlin.numpy(), Jplin.numpy(), Lh["q"], Lv["q"], xi / math.sqrt(n_v), eta / math.sqrt(n_h))
    return m, dict(xi=xi_u, eta=eta_u, half=half, K_h0=Kh0, K_v0=Kv0, D_h2=Dh2, D_v2=Dv2, K_h=Lh["K"], K_v=Lv["K"], g=Lh["K"] * Lv["K"],
                   weff2_bare=Kh0 * Kv0, rho=Lh["K"] / Lv["K"], q_h=Lh["q"], q_v=Lv["q"], layers=(Lh, Lv), linear=lin)


def linear_chain(J, Jp, qh, qv, u, v):
    """The matrix-exact LINEAR mean field of the alternating chain on the row's own matrix: s' = Jp (J^T s + n_h) + n_v with cov(n_h) = (1 - q_h) I,
    cov(n_v) = (1 - q_v) I; the stationary covariance solves Sigma = G Sigma G^T + (1 - q_h) Jp Jp^T + (1 - q_v) I with G = Jp J^T (symmetric PSD:
    the two maps are the same W up to per-node gains), solved in G's eigenbasis; chi_v = u^T Sigma u (u = xi / sqrt N_v), chi_h likewise on the hidden
    chain; g_top the top eigenvalue of G (the planted direction's gain WITH the bulk's coherent loop), u_top_overlap its eigenvector's overlap with u."""
    G = Jp @ J.T
    lam, V = np.linalg.eigh(0.5 * (G + G.T))
    Q = V.T @ ((1 - qh) * (Jp @ Jp.T) + (1 - qv) * np.eye(G.shape[0])) @ V
    denom = 1.0 - lam[:, None] * lam[None, :]
    out = dict(g_top=float(lam[-1]), u_top_overlap=float(abs(V[:, -1] @ u)), trace_over_n=float(lam.mean()), lam_second=float(lam[-2]))
    if lam[-1] < 1.0:
        S = Q / denom
        uV = V.T @ u
        out["chi_v"] = float(uV @ S @ uV)
        Gh = J.T @ Jp
        lh, Vh = np.linalg.eigh(0.5 * (Gh + Gh.T))
        Qh = Vh.T @ ((1 - qv) * (J.T @ J) + (1 - qh) * np.eye(Gh.shape[0])) @ Vh
        Sh = Qh / (1.0 - lh[:, None] * lh[None, :])
        vV = Vh.T @ v
        out["chi_h"] = float(vV @ Sh @ vV); out["ratio"] = out["chi_h"] / out["chi_v"]
    else:
        out.update(chi_v=float("inf"), chi_h=float("inf"), ratio=float("nan"))
    return out


def onset_matrix_exact(machine, n_v, n_h, real, beta_h, beta_v, bulk=True, lam_lo=None, lam_hi=None):
    """The planted amplitude at which the top eigenvalue of the row's own linear loop G crosses 1, and the bare w_eff^2 and rank-one g there:
    the bulk-corrected (coherent-loop) onset of the realization (a prediction from the matrix, no chains)."""
    lo = lam_lo or lam_for_gain(machine, n_v, n_h, 0.3, beta_h, beta_v, bulk=bulk); hi = lam_hi or lam_for_gain(machine, n_v, n_h, 1.6, beta_h, beta_v, bulk=bulk)
    for _ in range(40):
        mid = math.sqrt(lo * hi)
        _, info = build_model(machine, n_v, n_h, mid, real, beta_h, beta_v, bulk)
        if info["linear"]["g_top"] < 1.0:
            lo = mid
        else:
            hi = mid
    lam = math.sqrt(lo * hi)
    _, info = build_model(machine, n_v, n_h, lam, real, beta_h, beta_v, bulk)
    return dict(lam=lam, weff2_bare=info["weff2_bare"], g_rank_one=info["g"], g_top=info["linear"]["g_top"], rho=info["rho"])


def lam_matrix_exact(machine, n_v, n_h, g_target, real, beta_h, beta_v, bulk=True, gain_def="rank1"):
    """lam from the ensemble formula, then corrections on the matrix-exact gain of the row's own matrix: gain_def rank1 (the renormalized
    rank-one g = K_h K_v, secant steps), bare (w_eff^2 = K_h^0 K_v^0, secant steps) or top (the top eigenvalue of the linear loop G, the
    bulk's coherent feedback included; bisection in lam)."""
    lam = lam_for_gain(machine, n_v, n_h, g_target, beta_h, beta_v, bulk=bulk, bare=(gain_def == "bare"))
    if gain_def in ("rank1", "bare"):
        key = "g" if gain_def == "rank1" else "weff2_bare"
        for _ in range(3):
            _, info = build_model(machine, n_v, n_h, lam, real, beta_h, beta_v, bulk)
            lam = lam * math.sqrt(g_target / info[key])
        return lam
    lo, hi = lam * 0.5, lam * 1.2
    for _ in range(28):
        mid = math.sqrt(lo * hi)
        _, info = build_model(machine, n_v, n_h, mid, real, beta_h, beta_v, bulk)
        if info["linear"]["g_top"] < g_target:
            lo = mid
        else:
            hi = mid
    return math.sqrt(lo * hi)


def chain_stats(m, info, n_v, n_h, chains, sweeps, burn, seed):
    """Block-Gibbs chains from random states; the magnetization series along (xi, eta) and their moments."""
    import torch
    gen = torch.Generator().manual_seed(100000 + seed)
    half = info["half"]; dtype = m.W.dtype
    x = (2 * (torch.rand(chains, n_v, generator=gen) < 0.5).to(dtype) - 1) * half
    mv, mh = [], []
    t0 = time.time()
    for t in range(sweeps):
        x, y = m.gibbs(x, 1, gen)
        mv.append(((x / half) @ info["xi"]) / n_v); mh.append(((y / half) @ info["eta"]) / n_h)
    Mv = torch.stack(mv).double().numpy(); Mh = torch.stack(mh).double().numpy()         # (T, B)
    seconds = time.time() - t0
    A, Bh = Mv[burn:], Mh[burn:]
    out = dict(seconds=seconds, sweeps=sweeps, chains=chains, burn=burn)
    for name, M, n in (("v", A, n_v), ("h", Bh, n_h)):
        f = M.reshape(-1)
        out[f"mabs_{name}"] = float(np.abs(f).mean()); out[f"mrms_{name}"] = float(np.sqrt((f * f).mean())); out[f"mmean_{name}"] = float(f.mean())
        out[f"chi_{name}"] = float(n * f.var()); out[f"chiabs_{name}"] = float(n * ((f * f).mean() - np.abs(f).mean() ** 2))
        out[f"tau_{name}"] = rkm.integrated_autocorr(M)
        out[f"binder_{name}"] = float((f ** 4).mean() / max((f * f).mean() ** 2, 1e-30))
    out["ratio_mabs"] = out["mabs_h"] / out["mabs_v"] if out["mabs_v"] > 0 else float("nan")
    out["ratio_reg"] = float((A * Bh).mean() / max((A * A).mean(), 1e-30))                 # <m_h m_v> / <m_v^2>: the sign-aligned ratio
    out["ratio_chi"] = out["chi_h"] / out["chi_v"] if out["chi_v"] > 0 else float("nan")
    out["ratio_chiabs"] = out["chiabs_h"] / out["chiabs_v"] if out["chiabs_v"] > 0 else float("nan")
    out["flip_rate_v"] = float((np.sign(A[1:]) != np.sign(A[:-1])).mean())
    out["m_v_chain_means_absmean"] = float(np.abs(A.mean(0)).mean())
    return out


def cmd_static(a):
    """One static row: machine, shape, gain (renormalized), realization, split, with or without the bulk; result.json in runs/<id>."""
    import torch
    torch.set_num_threads(1)
    n_v, n_h = a.nv, a.nh
    bh, bv = SPLITS[a.split]
    rid = run_id(a.machine, n_v, n_h, a.gain, a.real, a.split, a.kind, not a.nobulk)
    d = ROOT / "runs" / rid; d.mkdir(parents=True, exist_ok=True)
    if (d / "result.json").exists() and not a.fresh:
        print("exists", rid); return
    big = max(n_v, n_h) >= 1000
    chains = a.chains or (CHAINS_BIG if big else CHAINS); sweeps = a.sweeps or (SWEEPS_BIG if big else SWEEPS); burn = a.burn or (BURN_BIG if big else BURN)
    t0 = time.time()
    gain_def = a.gain_def or {"onset": "bare", "para": "top"}.get(a.kind, "rank1")
    lam = lam_matrix_exact(a.machine, n_v, n_h, a.gain, a.real, bh, bv, not a.nobulk, gain_def)
    m, info = build_model(a.machine, n_v, n_h, lam, a.real, bh, bv, not a.nobulk)
    Lh, Lv = info.pop("layers")
    pred = dict(ensemble=predict_row(a.machine, n_v, n_h, a.gain, bh, bv, bulk=not a.nobulk))
    mv, mh, g = ordered_fixed_point(Lh, Lv)
    pred["matrix_exact"] = dict(m_v=mv, m_h=mh, g=g, ratio_m=(mh / mv if mv > 0 else float("nan")), **{f"para_{k}": v for k, v in para_susceptibilities(Lh, Lv, n_v, n_h).items()})
    lin = info["linear"]
    pred["matrix_exact"].update(lin_chi_v=lin.get("chi_v"), lin_chi_h=lin.get("chi_h"), lin_ratio=lin.get("ratio"), g_top=lin["g_top"], u_top_overlap=lin["u_top_overlap"])
    # the loop-corrected ordered state: the planted direction's gain with the bulk's coherent feedback is g_top; scale both layers by sqrt(g_top / g)
    f = math.sqrt(lin["g_top"] / g) if g > 0 else 1.0
    kind_fn = probit_layer if Lh["kind"] == "probit" else logistic_layer
    Lh2, Lv2 = kind_fn(Lh["K0"] * f, Lh["D2"]), kind_fn(Lv["K0"] * f, Lv["D2"])
    mv2, mh2, g2 = ordered_fixed_point(Lh2, Lv2)
    pred["matrix_exact_loop"] = dict(m_v=mv2, m_h=mh2, g=g2, ratio_m=(mh2 / mv2 if mv2 > 0 else float("nan")))
    xi, eta = info.pop("xi"), info.pop("eta")
    stats = chain_stats(m, dict(xi=xi, eta=eta, half=info["half"]), n_v, n_h, chains, sweeps, burn, a.real)
    rec = dict(id=rid, machine=a.machine, n_v=n_v, n_h=n_h, gain=a.gain, gain_def=gain_def, real=a.real, split=a.split, beta_h=bh, beta_v=bv, bulk=not a.nobulk, kind=a.kind, lam=lam,
               matrix=info, prediction=pred, stats=stats, seconds_total=time.time() - t0, torch_threads=torch.get_num_threads())
    jdump(rec, d / "result.json")
    print(json.dumps(dict(id=rid, g=info["g"], g_top=info["linear"]["g_top"], rho=info["rho"], mabs_v=stats["mabs_v"], mabs_h=stats["mabs_h"], ratio_reg=stats["ratio_reg"], pred_ratio=pred["matrix_exact_loop"]["ratio_m"],
                          chi_v=stats["chi_v"], chi_h=stats["chi_h"], ratio_chi=stats["ratio_chi"], pred_ratio_chi=pred["matrix_exact"].get("lin_ratio"), s=round(stats["seconds"], 1))))


def cmd_bench(a):
    """The cost of a static row at the working size and at the brief's size, per machine (CPU, one thread)."""
    import torch
    torch.set_num_threads(1)
    out = {}
    for machine in MACHINES:
        for (n_v, n_h) in ((250, 250), (1000, 1000), (2000, 500)):
            lam = lam_for_gain(machine, n_v, n_h, 1.5, BETA, BETA)
            m, info = build_model(machine, n_v, n_h, lam, 0, BETA, BETA)
            info.pop("layers")
            t = time.time(); st = chain_stats(m, info, n_v, n_h, 64, 20, 5, 0); dt = (time.time() - t) / 20
            out[f"{machine}_{n_v}x{n_h}"] = dict(seconds_per_sweep_64_chains=dt, projected_row_s=dt * (SWEEPS if max(n_v, n_h) < 1000 else SWEEPS_BIG) * ((CHAINS if max(n_v, n_h) < 1000 else CHAINS_BIG) / 64))
            print(machine, n_v, n_h, f"{dt:.3f} s per sweep at 64 chains", flush=True)
    jdump(out, ROOT / "bench.json")


# ---------------------------------------------------------------------------------------------------------------------
# the learning rows at a fixed product (Part 3b, the first-transition estimator)
# ---------------------------------------------------------------------------------------------------------------------
LEARN_STEPS = 2500
LEARN_STEPS_SPLIT = {"s1": 2500, "s4": 2500, "s025": 4000}        # amendment 4: the hotter-hidden split learns the mode more slowly (the data term samples the hidden layer at beta_h)
LEARN_EVERY = 5


def effective_coupling_two_beta(model, U, k, is_rbm, beta_paper):
    """The disorder scout's w_eff with the probit's own betas (J = sqrt(2 beta_h N_v / pi) W / c_h, J' = sqrt(2 beta_v N_h / pi) W / c_v)."""
    from experiments import e4_rkm_collapse as C
    if isinstance(model, rkm.ProbitRBM):
        import torch
        W = model.W.detach().double()
        J = math.sqrt(2 * model.beta_h * model.n_v / math.pi) * W / model.c_h
        Jp = math.sqrt(2 * model.beta_v * model.n_h / math.pi) * W / model.c_v
        G = (Jp @ J.T).cpu().numpy()
        return [math.sqrt(max(float(U[:, al] @ G @ U[:, al]), 0.0)) for al in range(k)]
    return C.effective_coupling(model, U, k, is_rbm, beta_paper)


def learn_install():
    """The disorder driver's Run on this task's root with the two-beta effective coupling (never at import)."""
    from experiments import e4_rkm_bachtis as B
    from experiments import e4_rkm_collapse as C
    from experiments import e4_rkm_disorder as D
    D.install()
    root = ROOT / "learn"; root.mkdir(parents=True, exist_ok=True)
    D.ROOT = root; B.ROOT = root; C.ROOT = root; C.COORD = COORD; D.COORD = COORD
    C.effective_coupling = effective_coupling_two_beta
    # the rates: the disorder scout's sized rate for rbm_t on planted500 (rates.json of that task), copied once
    rp = root / "rates.json"
    if not rp.exists():
        src = results_dir("e4_rkm_disorder") / "rates.json"
        jdump(jload(src), rp)
    return D, B, C


def cmd_learn(a):
    """One learning row: the two-beta ProbitRBM (split) on the planted dataset of the split shape at the disorder scout's sized rate, chi every
    LEARN_EVERY updates to LEARN_STEPS (the first transition's rise resolved on every split without a per-split pilot)."""
    import torch
    torch.set_num_threads(1)
    D, B, C = learn_install()
    n_v, n_h = SPLIT_SHAPE
    ds = f"planted{n_v}"
    if ds not in C.DATASETS:
        C.DATASETS[ds] = dict(kind="planted", n_v=n_v, c=(0.6, 0.5, 0.35, 0.25), noise=0.6, n_samples=10000, seed=0)
    bh, bv = SPLITS[a.split]
    steps = a.steps or LEARN_STEPS_SPLIT.get(a.split, LEARN_STEPS)
    S = dict(D.run_setting(ds, n_h, "rbm_t")); S["chi_schedule"] = [(steps, LEARN_EVERY)]; S["chi_every"] = LEARN_EVERY
    S["steps"] = S["steps_mnist"] = steps; S["sizes"] = {ds: [n_h]}
    rates = D.get_rates()
    if ds not in rates:
        rates[ds] = dict(rates["planted500"])
    tag = f"theory_{a.split}" + (f"_l{steps}" if steps != LEARN_STEPS else "")
    r = D.Run(ds, "rbm_t", n_h, a.seed, "cpu", S, rates, steps=steps, tag=tag, every=LEARN_EVERY)
    if (r.dir / "log.txt").exists() and "done" in open(r.dir / "log.txt").read() and not a.fresh:
        print("exists", r.id); return
    r.model.set_betas(bh, bv)
    r.config.update(split=a.split, beta_h=bh, beta_v=bv, probit=dict(c_h=r.model.c_h, c_v=r.model.c_v, g_h=r.model.g_h, g_v=r.model.g_v, sigma_h_spin=r.model.sigma_h, sigma_v_spin=r.model.sigma_v,
                                                                   weff_init_predicted=math.sqrt(math.sqrt(bh * bv)) * (math.sqrt(n_v) + math.sqrt(n_h)) / (n_v * n_h) ** 0.25))
    D.jdump(r.config, r.dir / "config.json")
    r.train()
    rec = learn_record(r.dir)
    jdump(rec, r.dir / "first_transition.json"); print(json.dumps(rec, default=str))


def learn_record(run_dir):
    """The first-transition estimator on a learning row (the Bachtis scout's first_window / peak_first through the disorder machinery):
    w_eff at the visible and hidden chi peaks along u1, the peak heights, their ratio, the departures."""
    from experiments import e4_rkm as base
    from experiments import e4_rkm_bachtis as B
    from experiments import e4_rkm_offdiag as O
    import csv
    cfg = jload(Path(run_dir) / "config.json")
    with open(Path(run_dir) / "metrics.csv") as f:
        rows = list(csv.DictReader(f))
    M = {k: np.array([float(r[k]) if r[k] not in ("", None) else np.nan for r in rows]) for k in rows[0]}
    depd = base.departures(M, cfg)
    cur = B.curves_of(M, cfg, {int(b): v["step"] for b, v in depd.items() if v["departed"]})
    pf = B.peak_first(cur["u1"])
    rec = dict(id=cfg["id"], split=cfg.get("split"), beta_h=cfg.get("beta_h"), beta_v=cfg.get("beta_v"), n_v=cfg["n_v"], nh=cfg["nh"], peak_first=pf,
               departures={int(b): v["step"] for b, v in depd.items()}, weff_u1_end=float(M["weff_u1"][-1]), n_chi=int(np.isfinite(M["chi_u1"]).sum()))
    if pf and pf.get("chih_peak"):
        rec["chih_over_chi"] = pf["chih_peak"] / pf["chi_peak"]
    if pf:
        try:
            rec["under_resolved"] = bool(O.under_resolved(cur["u1"], pf)) if hasattr(O, "under_resolved") else None
        except Exception as e:  # noqa: BLE001
            rec["under_resolved"] = str(e)
    return rec


# ---------------------------------------------------------------------------------------------------------------------
# the declaration and the queue
# ---------------------------------------------------------------------------------------------------------------------
def static_rows(part):
    """The static rows of a part in their declared order: lists of argv for `static`."""
    rows = []
    if part == "3a":
        for key, (n_v, n_h) in WORKING_SHAPES.items():
            for g in GAINS_ORDERED:
                for machine in MACHINES:
                    for real in range(N_REAL_WORK):
                        rows.append(["static", "--machine", machine, "--nv", str(n_v), "--nh", str(n_h), "--gain", str(g), "--real", str(real), "--kind", "ord"])
    elif part == "3c":
        for key, (n_v, n_h) in WORKING_SHAPES.items():
            for g in GAINS_PARA:
                for machine in MACHINES:
                    for real in range(N_REAL_WORK):
                        rows.append(["static", "--machine", machine, "--nv", str(n_v), "--nh", str(n_h), "--gain", str(g), "--real", str(real), "--kind", "para"])
    elif part == "3b_static":
        n_v, n_h = SPLIT_SHAPE
        for sk in SPLITS:
            for g in GAINS_ORDERED + GAINS_PARA:
                for machine in ("probit", "circuit"):
                    for real in range(N_REAL_WORK):
                        rows.append(["static", "--machine", machine, "--nv", str(n_v), "--nh", str(n_h), "--gain", str(g), "--real", str(real), "--split", sk, "--kind", "split"])
        for sk in SPLITS:
            for g in ONSET_GRID:
                for real in range(3):
                    rows.append(["static", "--machine", "probit", "--nv", str(n_v), "--nh", str(n_h), "--gain", str(g), "--real", str(real), "--split", sk, "--kind", "onset", "--nobulk"])
                    rows.append(["static", "--machine", "probit", "--nv", str(n_v), "--nh", str(n_h), "--gain", str(g), "--real", str(real), "--split", sk, "--kind", "onset"])
    elif part == "onset_fine":
        n_v, n_h = SPLIT_SHAPE
        for g in ONSET_FINE:
            for real in range(N_REAL_WORK):
                for machine, sk in (("probit", "s1"), ("probit", "s4"), ("circuit", "s1"), ("rbm", "s1")):
                    rows.append(["static", "--machine", machine, "--nv", str(n_v), "--nh", str(n_h), "--gain", str(g), "--real", str(real), "--split", sk, "--kind", "onsetf", "--sweeps", "1000", "--burn", "300"])
                rows.append(["static", "--machine", "probit", "--nv", str(n_v), "--nh", str(n_h), "--gain", str(g), "--real", str(real), "--split", "s4", "--kind", "onsetf", "--nobulk", "--sweeps", "1000", "--burn", "300"])
    elif part == "3a_brief":
        for key, (n_v, n_h) in BRIEF_SHAPES.items():
            for g in GAINS_ORDERED:
                for machine in MACHINES:
                    for real in range(N_REAL_BRIEF):
                        rows.append(["static", "--machine", machine, "--nv", str(n_v), "--nh", str(n_h), "--gain", str(g), "--real", str(real), "--kind", "ord"])
    elif part == "3c_brief":
        for key, (n_v, n_h) in BRIEF_SHAPES.items():
            for g in (0.6, 0.9):
                for machine in MACHINES:
                    rows.append(["static", "--machine", machine, "--nv", str(n_v), "--nh", str(n_h), "--gain", str(g), "--real", "0", "--kind", "para"])
    elif part == "3a_third":
        for key, (n_v, n_h) in WORKING_SHAPES.items():
            for g in GAINS_ORDERED:
                for machine in MACHINES:
                    for real in range(N_REAL_WORK, N_REAL_WORK + 3):
                        rows.append(["static", "--machine", machine, "--nv", str(n_v), "--nh", str(n_h), "--gain", str(g), "--real", str(real), "--kind", "ord"])
    return rows


LANES = {
    "A": ["3a", "3c", "3b_static", "3a_third"],
    "B": ["learn", "onset_fine", "3a_brief", "3c_brief"],
}


def cmd_declare(a):
    onset = jload(ROOT / "predictions.json")["onset"] if (ROOT / "predictions.json").exists() else {}
    dec = dict(
        task="clln-e4-rkm-theory", declared=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), branch="clln-e4-rkm-theory from clln-e4-rkm-disorder fe058ce2",
        question="Which published ordered-disordered results on RBMs rest on one temperature or a Gibbs measure, what a two-temperature bipartite chain changes at mean-field level, and whether the sharpest predictions hold on the existing machinery.",
        machines=dict(circuit="rkm.TwinRKM, linear law, binarized form, beta_paper 0.1, sigma0 1e-3 S, g_leak 1e-4 S, v0 1 V; per-layer betas through RKMConfig.beta_h / beta_v (the paper's comparator when both equal beta_paper)",
                      probit="rkm.ProbitRBM with set_betas(beta_h, beta_v): the circuit's conditionals with the normalization frozen at c = N sigma0 sqrt(2/pi), no leak (the disorder scout's matched RBM at beta_h = beta_v)",
                      rbm="rkm.BinaryRBM, +-1 spins, logistic conditionals at one temperature, init sigma_rbm = 0.632 / (sqrt N_v + sqrt N_h) (the Bachtis scout's rule)"),
        planted_coupling="W = W_0 + lambda xi eta^T, xi in {+-1}^N_v and eta in {+-1}^N_h drawn from default_rng(7919 real + 17), W_0 the machine's own init of seed `real`; lambda set by `lam_matrix_exact` so that the matrix-exact renormalized round-trip gain g = K_h K_v equals the row's gain (the bare w_eff^2 = K_h^0 K_v^0 recorded beside it)",
        chains="block-Gibbs chains from uniform random visible states: 256 chains x 600 sweeps (burn 200) at the working sizes, 128 x 400 (burn 120) at N >= 1000; m_v = xi . s / N_v and m_h = eta . tau / N_h per sweep (tau the hidden sample of the sweep); <|m|>, the sign-aligned ratio <m_h m_v> / <m_v^2>, chi = N var(m) pooled over chains and sweeps, the connected chiabs, the Binder ratio, Sokal tau",
        amendments=[dict(n=1, at="2026-10-27T05:42Z (author, relayed by coordinator)", text="smaller networks for every quantity that is not a finite-size exponent: the working shapes are (125, 500), (250, 250), (500, 125) with 6 realizations (the brief's aspect ratios 1/4, 1, 4 at N 100 to 500) and the split rows at (250, 250); the brief's shapes (500, 2000), (1000, 1000), (2000, 500) are run once each as the scaling statement (the finite-size trend of the magnetization and susceptibility ratios); the learning rows at (250, 250)")],
        parts=dict(
            part3a=dict(rows="ord: working shapes x gains 1.2, 1.5, 2.0 x three machines x 6 realizations (162 rows); brief shapes x gains x machines x 1 realization (27 rows)",
                        predictions=dict(
                            P1="the sign-aligned ratio m_h / m_v (ratio_reg) of the circuit and the probit equals the matrix-exact mean-field value within 0.10 (absolute) at g 1.5 and 2.0 on every working shape, and within 0.15 at g 1.2 (finite-size rounding near onset); it is larger than 1 at (500, 125) (the hidden layer the colder one: rho = sqrt(N_v / N_h) = 2) and smaller than 1 at (125, 500), with the ensemble values of predictions.json",
                            P2="the plain RBM's ratio at the same g follows ITS mean-field value with rho_rbm = N_v / N_h = 4 (resp. 1/4) before its bulk, 3.61 (resp. 0.277) with it: at g 1.2 on (500, 125) the RBM's ratio exceeds the circuit's by more than 0.3 and at (125, 500) falls under it by more than 0.15; at (250, 250) all three machines read 1.00 within 0.03",
                            P3="the brief's shapes repeat the working shapes' ratios within 0.05 (the ratio is a property of the aspect ratio and the gain, not of N)"),
                        cut_order="the brief's shapes first (lane B, after the learning rows), then the third realizations (3a_third, lane A last)"),
            part3b=dict(rows="split: (250, 250), (beta_h, beta_v) in (0.1, 0.1), (0.2, 0.05), (0.05, 0.2) (product 0.01) x gains 1.2, 1.5, 2.0 and 0.3, 0.6, 0.9 x probit and circuit x 6 realizations (216 rows); onset: the probit at the three splits over the bare-gain grid 0.6 to 1.5 (19 points) with and without the bulk (3 realizations); learn: the two-beta ProbitRBM trained on planted250 (the disorder scout's rbm_t row with set_betas, its sized rate, chi every 5 updates to 2500) at the three splits, seeds 0 and 1 (6 rows), read by the Bachtis first-transition estimator",
                        predictions=dict(
                            P4="the onset in the bare product w_eff^2 does not depend on the split: without the bulk the chi_v peak of the onset scan sits at the same grid point (within one step, 0.05) for the three splits, at 1.0 plus a finite-size shift under 0.15 (the ensemble onset of the no-bulk probit is the bare product 1 at every split, predictions.json onset probit_nobulk_*); with the bulk at the predicted 1.157 (0.1, 0.1) and 1.191 (the two unequal splits) within one grid step",
                            P5="at equal sizes the unequal splits order unequally: ratio_reg = m_h / m_v reads above 1 at (0.2, 0.05) (rho = 2: the hidden layer colder) and below 1 at (0.05, 0.2) (rho = 1/2), each within 0.10 of the matrix-exact value at g 1.5 and 2.0, while (0.1, 0.1) reads 1.00 within 0.03: what no one-temperature RBM shows at N_v = N_h",
                            P6="the learning rows' first-transition peak sits at the same w_eff for the three splits within the disorder scout's realization spread (w_at_peak within 0.04 of each other) and the hidden-over-visible peak ratio chih_peak / chi_peak reads about 0.5 at (0.2, 0.05), about 2 at (0.05, 0.2) and 1.0 at (0.1, 0.1) (each within 30 percent; the training-time peaks of the disorder scout read 0.48 and 2.07 for rho 2 and 1/2)"),
                        cut_order="the learning rows' seed 1 is cut before the onset rows; the onset rows before the split rows at g 0.3 and 0.6"),
            part3c=dict(rows="para: working shapes x gains 0.3, 0.6, 0.9 x three machines x 6 realizations (162 rows); brief shapes at g 0.6 and 0.9 x machines x 1 realization (18 rows)",
                        predictions=dict(
                            P7="the paramagnetic ratio chi_h / chi_v of the circuit and the probit moves with g: from near 1 at g 0.3 toward 1 / rho at g 0.9 (predictions.json para_ratio per row), each row within 20 percent of the matrix-exact value; at (500, 125) it reads 0.72, 0.59, 0.52 and at (125, 500) 1.39, 1.69, 1.93 at g 0.3, 0.6, 0.9 (the ensemble values; the numbers of predictions.json govern)",
                            P8="the plain RBM's ratio stays FLAT in g at (1 - q_h) / (1 - q_v) (within 10 percent across the three gains; 1.00 at (250, 250), 0.90 at (500, 125) and 1.11 at (125, 500) from its bulk, predictions.json), the equilibrium fluctuation-response symmetry the two-temperature chain breaks",
                            P9="the brief's shapes repeat the working shapes' ratios within 0.1 at g 0.9"),
                        why_most_discriminating="chi_h / chi_v is an equilibrium identity of the one-temperature RBM at every coupling strength (both layers' responses to a planted field are 1 / (1 - g)), already seen broken in the disorder scout's training-time peaks (2.07 / 0.48 against the plain RBM's 1.20 / 0.83); the static version removes the training dynamics and the finite-size peak from the reading"),
        ),
        reading_rules=["every prediction is read against the matrix-exact mean-field value of the row's own planted matrix (prediction.matrix_exact in result.json) and against the ensemble value (prediction.ensemble, predictions.json); a row whose chains show sign flips (flip_rate_v above 0.02) reads the magnetization through the sign-aligned ratio, never <m>",
                       "a prediction is MET when the stated bound holds on the mean over realizations and the sign of every realization agrees; PARTIAL when the sign holds and the bound fails; NOT MET otherwise",
                       "the equilibrium control is the plain RBM at the same renormalized g; the probit at beta_h = beta_v is the matched RBM of the disorder scout"],
        compute="CPU only, CUDA hidden, two single-thread lanes on cores 28 (lane A: 3a, 3c, 3b static, 3a third realizations) and 29 (lane B: the learning rows, then the brief's shapes); no pace rule; the replica's pace logged every 30 min read-only",
        onset_predictions=onset,
        literature_first="Part 1 (the literature map) and Part 2 (the derivation) were written before the first row was read; predictions.json was generated by `predict` before `declare`",
    )
    jdump(dec, ROOT / "declared.json"); print("declared", ROOT / "declared.json")


def cmd_amend(a):
    dec = jload(ROOT / "declared.json")
    dec.setdefault("amendments", []).append(dict(n=len(dec["amendments"]) + 1, at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), text=a.text))
    jdump(dec, ROOT / "declared.json"); print("amended", len(dec["amendments"]))


def refresh_side_channels(state):
    """Every 30 min: the replica's pace (read-only) into pace_log.txt and the coordination file."""
    now = time.time()
    if now - state.get("t", 0) < 1800:
        return
    state["t"] = now
    try:
        out = subprocess.run(["bash", PACE_SH, "0.5"], capture_output=True, text=True, timeout=120).stdout
    except Exception as e:  # noqa: BLE001
        out = f"pace.sh failed: {e}"
    with open(ROOT / "pace_log.txt", "a") as f:
        f.write(f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {out.strip()}\n")
    write_coord()


def write_coord():
    COORD.parent.mkdir(parents=True, exist_ok=True)
    jdump(dict(agent="clln_edges_rkm_theory_agent", task="clln-e4-rkm-theory: two-temperature RBM theory scout (static planted-coupling rows, learning rows at a fixed product; CPU only)",
               proc_pattern="e4_rkm_theory", updated=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               using=dict(cpu_cores=2, gpu_procs=0, gpu_note="none; CUDA hidden; single-thread torch lanes pinned to cores 28 and 29"),
               granted_to_peer=dict(cpu_cores=30, gpu_procs=14), requests_to_peer=[],
               marginal_utility="low: two single-thread lanes suffice (rows N <= 2000); the RKM priority, no pace rule, the replica's pace logged read-only every 30 min"), COORD)


def cmd_queue(a):
    """Run a lane's parts in order in THIS process (one torch thread), skipping finished rows; the side channels every 30 min."""
    import torch
    torch.set_num_threads(1)
    state = {}
    lane_log = ROOT / "logs" / f"lane{a.lane}.txt"
    for part in (a.parts or LANES[a.lane]):
        if part == "learn":
            for seed in (0, 1):
                for sk in SPLITS:
                    refresh_side_channels(state)
                    log(lane_log, f"learn {sk} seed {seed}")
                    main(["learn", "--split", sk, "--seed", str(seed)])
            continue
        rows = static_rows(part)
        if getattr(a, "reverse", False):
            rows = rows[::-1]
        log(lane_log, f"part {part}: {len(rows)} rows{' (reversed)' if getattr(a, 'reverse', False) else ''}")
        for argv in rows:
            refresh_side_channels(state)
            main(argv)
        log(lane_log, f"part {part} done")
    log(lane_log, f"lane {a.lane} done")


# ---------------------------------------------------------------------------------------------------------------------
# the analysis
# ---------------------------------------------------------------------------------------------------------------------
def finished_rows():
    out = []
    for p in sorted((ROOT / "runs").glob("*/result.json")):
        out.append(jload(p))
    return out


def gstats(vals):
    v = np.array([x for x in vals if x is not None and np.isfinite(x)], dtype=float)
    if v.size == 0:
        return dict(n=0)
    return dict(n=int(v.size), mean=float(v.mean()), sd=float(v.std(ddof=1)) if v.size > 1 else 0.0, min=float(v.min()), max=float(v.max()), values=v.tolist())


def group_rows(rows, keys):
    G = {}
    for r in rows:
        G.setdefault(tuple(r[k] for k in keys), []).append(r)
    return G


def cmd_analyze(a):
    rows = finished_rows()
    P = jload(ROOT / "predictions.json")
    res = dict(n_rows=len(rows), generated=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    # ---- Part 3a / 3b-split / 3c: per (kind, machine, shape, gain, split) the measured means against the predictions
    table = []
    for key, rs in sorted(group_rows(rows, ("kind", "machine", "n_v", "n_h", "gain", "split", "bulk")).items()):
        kind, machine, n_v, n_h, g, split, bulk = key
        e = dict(kind=kind, machine=machine, n_v=n_v, n_h=n_h, gain=g, split=split, bulk=bulk, n=len(rs))
        for q in ("ratio_reg", "ratio_mabs", "mabs_v", "mabs_h", "chi_v", "chi_h", "chiabs_v", "chiabs_h", "ratio_chi", "ratio_chiabs", "flip_rate_v", "tau_v", "tau_h", "binder_v"):
            e[q] = gstats([r["stats"][q] for r in rs])
        e["g_matrix"] = gstats([r["matrix"]["g"] for r in rs]); e["rho_matrix"] = gstats([r["matrix"]["rho"] for r in rs]); e["weff2_bare"] = gstats([r["matrix"]["weff2_bare"] for r in rs])
        e["g_top"] = gstats([r["prediction"]["matrix_exact"]["g_top"] for r in rs])
        e["pred_ratio_m_rank1"] = gstats([r["prediction"]["matrix_exact"]["ratio_m"] for r in rs]); e["pred_m_v_rank1"] = gstats([r["prediction"]["matrix_exact"]["m_v"] for r in rs]); e["pred_m_h_rank1"] = gstats([r["prediction"]["matrix_exact"]["m_h"] for r in rs])
        e["pred_ratio_m_exact"] = gstats([r["prediction"]["matrix_exact_loop"]["ratio_m"] for r in rs]); e["pred_m_v_exact"] = gstats([r["prediction"]["matrix_exact_loop"]["m_v"] for r in rs])
        e["pred_m_h_exact"] = gstats([r["prediction"]["matrix_exact_loop"]["m_h"] for r in rs])
        e["pred_ratio_chi_rank1"] = gstats([r["prediction"]["matrix_exact"]["para_ratio"] for r in rs]); e["pred_chi_v_rank1"] = gstats([r["prediction"]["matrix_exact"]["para_chi_v"] for r in rs]); e["pred_chi_h_rank1"] = gstats([r["prediction"]["matrix_exact"]["para_chi_h"] for r in rs])
        e["pred_ratio_chi_exact"] = gstats([r["prediction"]["matrix_exact"].get("lin_ratio") for r in rs]); e["pred_chi_v_exact"] = gstats([r["prediction"]["matrix_exact"].get("lin_chi_v") for r in rs])
        e["pred_chi_h_exact"] = gstats([r["prediction"]["matrix_exact"].get("lin_chi_h") for r in rs])
        en = rs[0]["prediction"]["ensemble"]
        e["pred_ensemble"] = dict(ratio_m=en.get("ratio_m"), m_v=en.get("m_v"), m_h=en.get("m_h"), para_ratio=en.get("para_ratio"), para_chi_v=en.get("para_chi_v"), para_chi_h=en.get("para_chi_h"), rho=en.get("rho"), onset_weff2_bare=en.get("onset_weff2_bare"))
        table.append(e)
    res["table"] = table
    # ---- verdicts
    V = {}
    def get(kind, machine, n_v, n_h, g, split="s1", bulk=True):
        for e in table:
            if (e["kind"], e["machine"], e["n_v"], e["n_h"], e["gain"], e["split"], e["bulk"]) == (kind, machine, n_v, n_h, g, split, bulk):
                return e
        return None
    # P1: circuit and probit ratio within 0.10 (0.15 at g 1.2) of the matrix-exact value, sign vs 1 per shape
    p1 = []
    for key, (n_v, n_h) in WORKING_SHAPES.items():
        for g in GAINS_ORDERED:
            for machine in ("circuit", "probit"):
                e = get("ord", machine, n_v, n_h, g)
                if not e or e["n"] == 0:
                    continue
                tol = 0.15 if g == 1.2 else 0.10
                dev = abs(e["ratio_reg"]["mean"] - e["pred_ratio_m_exact"]["mean"])
                want_sign = np.sign(math.sqrt(n_v / n_h) - 1.0)
                signs_ok = all((np.sign(v - 1.0) == want_sign) for v in e["ratio_reg"]["values"]) if want_sign != 0 else all(abs(v - 1.0) < 0.1 for v in e["ratio_reg"]["values"])
                p1.append(dict(shape=key, machine=machine, g=g, measured=e["ratio_reg"]["mean"], sd=e["ratio_reg"]["sd"], predicted=e["pred_ratio_m_exact"]["mean"], dev=dev, tol=tol, within=dev <= tol, signs_ok=bool(signs_ok), n=e["n"]))
    V["P1"] = dict(rows=p1, met=bool(p1) and all(r["within"] and r["signs_ok"] for r in p1), partial=bool(p1) and all(r["signs_ok"] for r in p1))
    # P2: the plain RBM against the circuit at g 1.2 on the off-diagonal shapes; the diagonal at 1
    p2 = []
    for key, (n_v, n_h) in WORKING_SHAPES.items():
        er = get("ord", "rbm", n_v, n_h, 1.2); ec = get("ord", "circuit", n_v, n_h, 1.2)
        if er and ec and er["n"] and ec["n"]:
            if n_v > n_h:
                ok = er["ratio_reg"]["mean"] - ec["ratio_reg"]["mean"] > 0.3
            elif n_v < n_h:
                ok = ec["ratio_reg"]["mean"] - er["ratio_reg"]["mean"] > 0.15
            else:
                ok = all(abs(get("ord", m, n_v, n_h, 1.2)["ratio_reg"]["mean"] - 1.0) < 0.03 for m in MACHINES if get("ord", m, n_v, n_h, 1.2))
            p2.append(dict(shape=key, rbm=er["ratio_reg"]["mean"], circuit=ec["ratio_reg"]["mean"], rbm_pred=er["pred_ratio_m_exact"]["mean"], ok=bool(ok)))
    V["P2"] = dict(rows=p2, met=bool(p2) and all(r["ok"] for r in p2))
    # P3: the brief's shapes against the working shapes
    p3 = []
    for (wk, (wv, wh)), (bk, (bv_, bh_)) in zip(WORKING_SHAPES.items(), BRIEF_SHAPES.items()):
        for g in GAINS_ORDERED:
            for machine in MACHINES:
                ew = get("ord", machine, wv, wh, g); eb = get("ord", machine, bv_, bh_, g)
                if ew and eb and ew["n"] and eb["n"]:
                    p3.append(dict(machine=machine, g=g, working=ew["ratio_reg"]["mean"], brief=eb["ratio_reg"]["mean"], ok=abs(ew["ratio_reg"]["mean"] - eb["ratio_reg"]["mean"]) <= 0.05, shapes=[wk, bk]))
    V["P3"] = dict(rows=p3, met=bool(p3) and all(r["ok"] for r in p3), n=len(p3))
    # P4: the onset scan: the chi_v peak location per split, with and without the bulk
    p4 = {}
    for bulk in (False, True):
        for sk in SPLITS:
            pts = [(e["gain"], e["chi_v"]["mean"], e["chi_h"]["mean"], e["chiabs_v"]["mean"]) for e in table if e["kind"] == "onset" and e["split"] == sk and e["bulk"] == bulk and e["n"]]
            if len(pts) < 5:
                continue
            pts.sort(); gs = np.array([p[0] for p in pts]); cv = np.array([p[1] for p in pts]); ch = np.array([p[2] for p in pts]); ca = np.array([p[3] for p in pts])
            i = int(np.argmax(cv)); j = int(np.argmax(ch)); k = int(np.argmax(ca))
            pred = P["onset"].get(f"probit_{'' if bulk else 'nobulk_'}{sk}", {}).get("weff2_bare")
            ome = jload(ROOT / "onset_matrix_exact.json") if (ROOT / "onset_matrix_exact.json").exists() else {}
            pred_me = ome.get(f"probit_{sk}_{'bulk' if bulk else 'nobulk'}", {}).get("mean")
            pred = pred_me if pred_me is not None else pred
            p4[f"{'bulk' if bulk else 'nobulk'}_{sk}"] = dict(grid=gs.tolist(), chi_v=cv.tolist(), chi_h=ch.tolist(), chiabs_v=ca.tolist(), peak_chi_v_at=float(gs[i]), peak_chi_h_at=float(gs[j]), peak_chiabs_v_at=float(gs[k]),
                                                             peak_chi_v=float(cv[i]), peak_chi_h=float(ch[j]), predicted_onset=pred)
    fine = {}
    for key, rs in group_rows([r for r in rows if r["kind"] == "onsetf"], ("machine", "split", "bulk")).items():
        machine, sk, bulk = key
        pts = {}
        for r in rs:
            pts.setdefault(r["gain"], []).append(r)
        gs = np.array(sorted(pts)); cv = np.array([np.mean([r["stats"]["chi_v"] for r in pts[g]]) for g in gs]); ch = np.array([np.mean([r["stats"]["chi_h"] for r in pts[g]]) for g in gs])
        lv = np.array([np.mean([r["prediction"]["matrix_exact"].get("lin_chi_v") or np.inf for r in pts[g]]) for g in gs])
        gtop = np.array([np.mean([r["prediction"]["matrix_exact"]["g_top"] for r in pts[g]]) for g in gs])
        wb = np.array([np.mean([r["matrix"]["weff2_bare"] for r in pts[g]]) for g in gs])          # the bare w_eff^2 of the grid points (the fine rows' grid is the rank-one g: kind onsetf is not in the gain_def table)
        ca_ = np.array([np.mean([r["stats"]["chiabs_v"] for r in pts[g]]) for g in gs])
        # the Curie-Weiss extrapolation: 1 / chi_v linear in the bare gain on the paramagnetic side (points with chi_v under 6 and at least 4 of them)
        sel = (cv < 6.0) & (cv > 0)
        rec = dict(grid=gs.tolist(), grid_is="rank-one g (gain_def rank1); weff2_bare gives the bare scale", weff2_bare=wb.tolist(), chi_v=cv.tolist(), chi_h=ch.tolist(), chiabs_v=ca_.tolist(),
                   lin_chi_v=[float(x) if np.isfinite(x) else None for x in lv], g_top=gtop.tolist(), ratio_measured_over_lin=[float(c / l) if np.isfinite(l) and l > 0 else None for c, l in zip(cv, lv)],
                   peak_chi_v_at=float(gs[int(np.argmax(cv))]), peak_chiabs_v_at=float(gs[int(np.argmax(ca_))]), peak_chi_v=float(cv.max()), n_real=len(rs) // max(len(gs), 1))
        if sel.sum() >= 4:
            a_, b_ = np.polyfit(gs[sel], 1.0 / cv[sel], 1); rec["onset_extrapolated"] = float(-b_ / a_)
            ab, bb = np.polyfit(wb[sel], 1.0 / cv[sel], 1); rec["onset_extrapolated_bare"] = float(-bb / ab)
            # the same extrapolation restricted to the far paramagnet (chi_v under 3.5), where the curvature of 1 / chi matters less
            sel3 = (cv < 3.5) & (cv > 0)
            if sel3.sum() >= 4:
                a3_, b3_ = np.polyfit(wb[sel3], 1.0 / cv[sel3], 1); rec["onset_extrapolated_bare_far"] = float(-b3_ / a3_)
                sel4 = sel3 & np.isfinite(lv) & (lv > 0)
                if sel4.sum() >= 4:
                    a4_, b4_ = np.polyfit(wb[sel4], 1.0 / lv[sel4], 1); rec["onset_extrapolated_lyapunov_bare_far"] = float(-b4_ / a4_)
            j2 = np.where(gtop >= 1.0)[0]
            rec["onset_g_top_crossing_bare"] = float(wb[j2[0]]) if j2.size else None
            sel2 = sel & np.isfinite(lv) & (lv > 0)
            if sel2.sum() >= 4:
                a2, b2 = np.polyfit(gs[sel2], 1.0 / lv[sel2], 1); rec["onset_extrapolated_lyapunov"] = float(-b2 / a2)
            # the g_top = 1 crossing of the matrix (the loop-corrected linear onset)
            j = np.where(gtop >= 1.0)[0]
            rec["onset_g_top_crossing"] = float(gs[j[0]]) if j.size else None
        fine[f"{machine}_{sk}_{'bulk' if bulk else 'nobulk'}"] = rec
    if fine:
        V["P4_fine"] = fine
    if p4:
        for pre in ("nobulk", "bulk"):
            locs = [v["peak_chiabs_v_at"] for k, v in p4.items() if k.startswith(pre)]
            if locs:
                p4[f"{pre}_spread"] = float(max(locs) - min(locs))
                p4[f"{pre}_same_point"] = bool(max(locs) - min(locs) <= 0.051)
    V["P4"] = dict(scan=p4, same_point_both_arms=bool(p4) and p4.get("nobulk_same_point", False) and p4.get("bulk_same_point", False), met=bool(p4) and p4.get("nobulk_same_point", False) and all(abs(v["peak_chiabs_v_at"] - (v["predicted_onset"] or 1.0)) <= 0.051 + (0.15 if k.startswith("nobulk") else 0.0) for k, v in p4.items() if isinstance(v, dict)), note="amendment 5: the location clause is read on the connected chiabs peak (the pooled chi_v has no peak inside the grid above the onset); the finite-size peak sits about one N^-1/2 above the onset, so the bulk arm's absolute clause (one grid step, no finite-size allowance) is the strict one; the fine scan's 1/chi extrapolation (P4_fine) is the location estimator")
    # P5: the split rows at equal size (probit and circuit)
    p5 = []
    for sk, (bh, bv) in SPLITS.items():
        for g in GAINS_ORDERED:
            for machine in ("probit", "circuit"):
                e = get("split", machine, SPLIT_SHAPE[0], SPLIT_SHAPE[1], g, sk)
                if not e or not e["n"]:
                    continue
                rho = math.sqrt(bh / bv); want = np.sign(rho - 1.0)
                vals = e["ratio_reg"]["values"]
                if want == 0:
                    ok = abs(e["ratio_reg"]["mean"] - 1.0) <= 0.03
                else:
                    ok = all(np.sign(v - 1.0) == want for v in vals) and (g == 1.2 or abs(e["ratio_reg"]["mean"] - e["pred_ratio_m_exact"]["mean"]) <= 0.10)
                p5.append(dict(split=sk, machine=machine, g=g, measured=e["ratio_reg"]["mean"], sd=e["ratio_reg"]["sd"], predicted=e["pred_ratio_m_exact"]["mean"], rho=rho, ok=bool(ok), n=e["n"]))
    V["P5"] = dict(rows=p5, met=bool(p5) and all(r["ok"] for r in p5))
    # P6: the learning rows
    p6 = []
    for p in sorted((ROOT / "learn" / "runs").glob("*theory_*/first_transition.json")) if (ROOT / "learn" / "runs").exists() else []:
        rec = jload(p)
        if rec.get("peak_first"):
            cfg_steps = jload(p.parent / "config.json")["steps"]
            p6.append(dict(id=rec["id"], split=rec["split"], w_at_peak=rec["peak_first"]["w_at_peak"], chi_peak=rec["peak_first"]["chi_peak"], chih_peak=rec["peak_first"].get("chih_peak"),
                           chih_over_chi=rec.get("chih_over_chi"), step_at_peak=rec["peak_first"]["step_at_peak"], under_resolved=rec.get("under_resolved"), steps=cfg_steps,
                           at_budget_end=bool(rec["peak_first"]["step_at_peak"] >= cfg_steps - 2 * LEARN_EVERY)))
    if p6:
        ws = [r["w_at_peak"] for r in p6]
        # the onset-limit ratio at EQUAL sizes is rho = sqrt(beta_h / beta_v) (derivation.md 4.1, predictions.json split rows para_ratio): 2 at (0.2, 0.05), 0.5 at (0.05, 0.2)
        want = {sk: math.sqrt(bh / bv) for sk, (bh, bv) in SPLITS.items()}
        resolved = [r for r in p6 if not r.get("at_budget_end")]
        ratio_ok = bool(resolved) and all(r["chih_over_chi"] is not None and abs(r["chih_over_chi"] / want[r["split"]] - 1.0) <= 0.3 for r in resolved)
        ws = [r["w_at_peak"] for r in resolved] or ws
        V["P6"] = dict(rows=p6, want=want, w_spread=float(max(ws) - min(ws)), same_w=bool(max(ws) - min(ws) <= 0.04), ratio_ok=bool(ratio_ok), met=bool(max(ws) - min(ws) <= 0.04 and ratio_ok), n_resolved=len(resolved))
    else:
        V["P6"] = dict(rows=[], met=None)
    # P7 / P8: the paramagnetic ratio against g
    p7 = []; p8 = []
    for key, (n_v, n_h) in WORKING_SHAPES.items():
        for machine in MACHINES:
            series = []
            for g in GAINS_PARA:
                e = get("para", machine, n_v, n_h, g)
                if e and e["n"]:
                    series.append(dict(g=g, measured=e["ratio_chi"]["mean"], sd=e["ratio_chi"]["sd"], predicted=e["pred_ratio_chi_exact"]["mean"], chi_v=e["chi_v"]["mean"], chi_h=e["chi_h"]["mean"],
                                       pred_chi_v=e["pred_chi_v_exact"]["mean"], pred_chi_h=e["pred_chi_h_exact"]["mean"], within20=abs(e["ratio_chi"]["mean"] / e["pred_ratio_chi_exact"]["mean"] - 1.0) <= 0.2))
            if not series:
                continue
            if machine == "rbm":
                vals = [s["measured"] for s in series]
                p8.append(dict(shape=key, series=series, flat=bool(max(vals) / min(vals) - 1.0 <= 0.10), within10_of_pred=all(abs(s["measured"] / s["predicted"] - 1.0) <= 0.10 for s in series)))
            else:
                p7.append(dict(shape=key, machine=machine, series=series, all_within20=all(s["within20"] for s in series),
                               moves_toward_1_over_rho=(n_v == n_h) or (abs(series[-1]["measured"] - 1.0) > abs(series[0]["measured"] - 1.0) and np.sign(series[-1]["measured"] - 1.0) == np.sign(math.sqrt(n_h / n_v) - 1.0))))
    V["P7"] = dict(rows=p7, met=bool(p7) and all(r["all_within20"] and r["moves_toward_1_over_rho"] for r in p7))
    V["P8"] = dict(rows=p8, met=bool(p8) and all(r["flat"] for r in p8), within10_of_pred=bool(p8) and all(r["within10_of_pred"] for r in p8))
    p9 = []
    for (wk, (wv, wh)), (bk, (bv_, bh_)) in zip(WORKING_SHAPES.items(), BRIEF_SHAPES.items()):
        for machine in MACHINES:
            ew = get("para", machine, wv, wh, 0.6); eb = get("para", machine, bv_, bh_, 0.6)      # g_top 0.6 is the gain common to the working and the brief shapes (amendment 2)
            if ew and eb and ew["n"] and eb["n"]:
                p9.append(dict(machine=machine, working=ew["ratio_chi"]["mean"], brief=eb["ratio_chi"]["mean"], ok=abs(ew["ratio_chi"]["mean"] - eb["ratio_chi"]["mean"]) <= 0.1, shapes=[wk, bk]))
    V["P9"] = dict(rows=p9, met=bool(p9) and all(r["ok"] for r in p9), n=len(p9))
    res["verdicts"] = V
    res["verdict_summary"] = {k: (v.get("met") if isinstance(v, dict) else None) for k, v in V.items()}
    jdump(res, ROOT / "analysis.json")
    write_tables(res)
    print(json.dumps(res["verdict_summary"], indent=1))


def f3(x, fmt="{:.3f}"):
    try:
        return fmt.format(x) if x is not None and np.isfinite(x) else "-"
    except Exception:  # noqa: BLE001
        return "-"


def write_tables(res):
    L = ["# Static rows (analysis.json table; `e4_rkm_theory.py analyze`): the measured layer magnetizations and susceptibilities along the planted mode against the matrix-exact mean field", "",
         "ratio_m = <m_h m_v> / <m_v^2> (sign-aligned), pred the matrix-exact fixed point of the row's own planted matrix; chi = N var(m) pooled over chains and sweeps after the burn; mean (sd) over realizations.", "",
         "| kind | machine | N_v | N_h | split | bulk | g | n | g matrix | rho | m_v | pred m_v | m_h | pred m_h | ratio_m | pred ratio_m | chi_v | pred | chi_h | pred | chi_h / chi_v | pred | flips | tau_v |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for e in res["table"]:
        s = lambda q, fmt="{:.3f}": (f"{f3(e[q]['mean'], fmt)} ({f3(e[q]['sd'], fmt)})" if e[q].get("n") else "-")  # noqa: E731
        L.append(f"| {e['kind']} | {e['machine']} | {e['n_v']} | {e['n_h']} | {e['split']} | {int(e['bulk'])} | {e['gain']} | {e['n']} | {f3(e['g_matrix'].get('mean'))} | {f3(e['rho_matrix'].get('mean'))} | {s('mabs_v')} | {f3(e['pred_m_v_exact'].get('mean'))} | {s('mabs_h')} | {f3(e['pred_m_h_exact'].get('mean'))} | {s('ratio_reg')} | {f3(e['pred_ratio_m_exact'].get('mean'))} | {s('chi_v', '{:.2f}')} | {f3(e['pred_chi_v_exact'].get('mean'), '{:.2f}')} | {s('chi_h', '{:.2f}')} | {f3(e['pred_chi_h_exact'].get('mean'), '{:.2f}')} | {s('ratio_chi')} | {f3(e['pred_ratio_chi_exact'].get('mean'))} | {f3(e['flip_rate_v'].get('mean'), '{:.4f}')} | {f3(e['tau_v'].get('mean'), '{:.1f}')} |")
    V = res["verdicts"]
    L += ["", "# Verdicts (analysis.json verdicts)", "", "| prediction | met |", "|---|---|"]
    for k, v in res["verdict_summary"].items():
        L.append(f"| {k} | {v} |")
    if V.get("P4", {}).get("scan"):
        L += ["", "## P4: the onset scan (the chi_v peak location in the bare round-trip gain w_eff^2)", "", "| arm | peak chi_v at | peak chi_h at | peak chiabs_v at | predicted onset | peak chi_v | peak chi_h |", "|---|---|---|---|---|---|---|"]
        for k, v in V["P4"]["scan"].items():
            if isinstance(v, dict):
                L.append(f"| {k} | {v['peak_chi_v_at']} | {v['peak_chi_h_at']} | {v['peak_chiabs_v_at']} | {f3(v['predicted_onset'])} | {f3(v['peak_chi_v'], '{:.1f}')} | {f3(v['peak_chi_h'], '{:.1f}')} |")
    if V.get("P4_fine"):
        L += ["", "## P4 fine onset scan (amendment 3): the 1/chi_v extrapolation from the paramagnetic side against the Lyapunov linear chain's own extrapolation and the g_top = 1 crossing", "",
              "the grid of these rows is the rank-one g (the bare w_eff^2 of each point is recorded); onsets in the BARE w_eff^2: by the 1/chi_v extrapolation over chi_v under 6, over chi_v under 3.5 (the far paramagnet), the Lyapunov chain's own far extrapolation, and the g_top = 1 crossing of the matrices", "",
              "| arm | n real | connected chiabs peak at (rank-one g) | onset, extrapolation (bare) | onset, far extrapolation (bare) | Lyapunov far extrapolation (bare) | g_top = 1 crossing (bare) | rank-one onset (slope only, bare) |", "|---|---|---|---|---|---|---|---|"]
        for k, v in V["P4_fine"].items():
            L.append(f"| {k} | {v['n_real']} | {v['peak_chiabs_v_at']} | {f3(v.get('onset_extrapolated_bare'))} | {f3(v.get('onset_extrapolated_bare_far'))} | {f3(v.get('onset_extrapolated_lyapunov_bare_far'))} | {f3(v.get('onset_g_top_crossing_bare'))} | {f3((v['weff2_bare'][0] / v['grid'][0]) if v['grid'][0] else None)} |")
    if V.get("P6", {}).get("rows"):
        L += ["", "## P6: the learning rows (the Bachtis first-transition estimator on the two-beta probit at a fixed product); the predicted onset-limit ratio chih / chi is rho = sqrt(beta_h / beta_v)", "", "| row | split | predicted ratio | w_eff at peak | chi peak | chih peak | chih / chi | step at peak | budget | at budget end |", "|---|---|---|---|---|---|---|---|---|---|"]
        for r in V["P6"]["rows"]:
            L.append(f"| {r['id']} | {r['split']} | {f3(V['P6']['want'][r['split']], '{:.2f}')} | {f3(r['w_at_peak'])} | {f3(r['chi_peak'], '{:.1f}')} | {f3(r['chih_peak'], '{:.1f}')} | {f3(r['chih_over_chi'], '{:.2f}')} | {r['step_at_peak']} | {r['steps']} | {r['at_budget_end']} |")
    (ROOT / "tables.md").write_text("\n".join(L) + "\n")


def cmd_figures(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res = jload(ROOT / "analysis.json"); T = res["table"]
    (ROOT / "figures").mkdir(exist_ok=True)
    # Figure 1: the magnetization ratio against g per shape and machine (working shapes), measured against the mean field
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, (key, (n_v, n_h)) in zip(axes, WORKING_SHAPES.items()):
        for machine, mk in zip(MACHINES, ("o", "s", "^")):
            es = sorted([e for e in T if e["kind"] == "ord" and e["machine"] == machine and (e["n_v"], e["n_h"]) == (n_v, n_h) and e["n"]], key=lambda e: e["gain"])
            if not es:
                continue
            g = [e["gain"] for e in es]
            ax.errorbar(g, [e["ratio_reg"]["mean"] for e in es], yerr=[e["ratio_reg"]["sd"] for e in es], marker=mk, linestyle="none", label=f"{machine} measured", capsize=3)
            ax.plot(g, [e["pred_ratio_m_exact"]["mean"] for e in es], linestyle="--", marker=mk, markerfacecolor="none", label=f"{machine} mean field")
        ax.axhline(1.0, color="gray", linewidth=0.5); ax.set_title(f"(N_v, N_h) = ({n_v}, {n_h})"); ax.set_xlabel("round-trip gain g")
    axes[0].set_ylabel("m_h / m_v along the planted mode"); axes[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "fig1_magnetization_ratio.png", dpi=130); plt.close(fig)
    # Figure 2: the paramagnetic susceptibility ratio against g_top
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, (key, (n_v, n_h)) in zip(axes, WORKING_SHAPES.items()):
        for machine, mk in zip(MACHINES, ("o", "s", "^")):
            es = sorted([e for e in T if e["kind"] == "para" and e["machine"] == machine and (e["n_v"], e["n_h"]) == (n_v, n_h) and e["n"]], key=lambda e: e["gain"])
            if not es:
                continue
            g = [e["gain"] for e in es]
            ax.errorbar(g, [e["ratio_chi"]["mean"] for e in es], yerr=[e["ratio_chi"]["sd"] for e in es], marker=mk, linestyle="none", label=f"{machine} measured", capsize=3)
            ax.plot(g, [e["pred_ratio_chi_exact"]["mean"] for e in es], linestyle="--", marker=mk, markerfacecolor="none", label=f"{machine} mean field")
        ax.axhline(1.0, color="gray", linewidth=0.5); ax.set_title(f"(N_v, N_h) = ({n_v}, {n_h})"); ax.set_xlabel("round-trip gain g")
    axes[0].set_ylabel("chi_h / chi_v (paramagnet)"); axes[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "fig2_susceptibility_ratio.png", dpi=130); plt.close(fig)
    # Figure 3: the onset scan and the split rows
    sc = res["verdicts"].get("P4", {}).get("scan", {})
    if sc:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for k, v in sc.items():
            if not isinstance(v, dict):
                continue
            ax = axes[0] if k.startswith("nobulk") else axes[1]
            ax.plot(v["grid"], v["chi_v"], marker="o", label=f"{k} chi_v"); ax.plot(v["grid"], v["chi_h"], marker="x", linestyle=":", label=f"{k} chi_h")
            if v.get("predicted_onset"):
                ax.axvline(v["predicted_onset"], color="gray", linewidth=0.5)
        for ax, t in zip(axes, ("no bulk", "with the bulk")):
            ax.set_title(f"onset scan, {t}"); ax.set_xlabel("bare round-trip gain w_eff^2"); ax.set_ylabel("chi along the planted mode"); ax.legend(fontsize=6)
        fig.tight_layout(); fig.savefig(ROOT / "figures" / "fig3_onset_scan.png", dpi=130); plt.close(fig)
    es = [e for e in T if e["kind"] == "split" and e["n"]]
    if es:
        fig, ax = plt.subplots(figsize=(6, 4))
        for sk, mk in zip(SPLITS, ("o", "s", "^")):
            for machine, ls in (("probit", "-"), ("circuit", "--")):
                ee = sorted([e for e in es if e["split"] == sk and e["machine"] == machine and e["gain"] > 1], key=lambda e: e["gain"])
                if ee:
                    ax.errorbar([e["gain"] for e in ee], [e["ratio_reg"]["mean"] for e in ee], yerr=[e["ratio_reg"]["sd"] for e in ee], marker=mk, linestyle=ls, label=f"{machine} {SPLITS[sk]}", capsize=3)
                    ax.plot([e["gain"] for e in ee], [e["pred_ratio_m_exact"]["mean"] for e in ee], marker=mk, markerfacecolor="none", linestyle=":", color="gray")
        ax.axhline(1.0, color="gray", linewidth=0.5); ax.set_xlabel("round-trip gain g"); ax.set_ylabel("m_h / m_v at (250, 250)"); ax.legend(fontsize=7); ax.set_title("two temperatures at equal size (gray: mean field)")
        fig.tight_layout(); fig.savefig(ROOT / "figures" / "fig4_split_rows.png", dpi=130); plt.close(fig)
    print("figures written")


def exact_two_step_kernel(W, beta_h, beta_v, link, gain_h=1.0, gain_v=1.0):
    """The visible chain's two-step kernel T(s -> s') = sum_tau p_v(s' | tau) p_h(tau | s) on a tiny system by enumeration; link 'logistic'
    (P(tau = +) = sigmoid(2 beta_h h)) or 'probit' (P(tau = +) = Phi(gain_h h), the comparator with its threshold noise)."""
    from scipy.special import erf as _erf
    n_v, n_h = W.shape
    S = np.array([[1 - 2 * ((k >> i) & 1) for i in range(n_v)] for k in range(2 ** n_v)], dtype=float)
    Tm = np.array([[1 - 2 * ((k >> j) & 1) for j in range(n_h)] for k in range(2 ** n_h)], dtype=float)
    Hh = S @ W; Hv = Tm @ W.T                                     # fields (2^Nv, Nh), (2^Nh, Nv)
    if link == "logistic":
        ph = 1 / (1 + np.exp(-2 * beta_h * Hh)); pv = 1 / (1 + np.exp(-2 * beta_v * Hv))
    else:
        ph = 0.5 * (1 + _erf(gain_h * Hh / math.sqrt(2))); pv = 0.5 * (1 + _erf(gain_v * Hv / math.sqrt(2)))
    Ph = np.prod(np.where(Tm[None, :, :] > 0, ph[:, None, :], 1 - ph[:, None, :]), axis=2)      # (2^Nv, 2^Nh): p_h(tau | s)
    Pv = np.prod(np.where(S[None, :, :] > 0, pv[:, None, :], 1 - pv[:, None, :]), axis=2)       # (2^Nh, 2^Nv): p_v(s | tau)
    return Ph @ Pv, Ph, Pv


def kolmogorov_affinity(T):
    """The largest cycle affinity over 3-cycles |log(T12 T23 T31 / (T13 T32 T21))| (0 for every reversible chain) and the entropy production
    rate of the stationary chain sum pi_i T_ij log(pi_i T_ij / (pi_j T_ji))."""
    n = T.shape[0]
    w, V = np.linalg.eig(T.T); pi = np.real(V[:, np.argmax(np.real(w))]); pi = pi / pi.sum()
    aff = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                aff = max(aff, abs(math.log(T[i, j] * T[j, k] * T[k, i] / (T[i, k] * T[k, j] * T[j, i]))))
    F = pi[:, None] * T
    ep = float(np.sum(F * np.log(F / F.T)))
    return dict(max_cycle_affinity=float(aff), entropy_production=ep, pi=pi.tolist())


def cmd_derive(a):
    """Part 2's exact check on a tiny system (N_v = N_h = 3, one random W): which chains are reversible. Logistic at equal betas (the RBM's
    block Gibbs sampler: reversible), logistic at unequal betas (the two-temperature chain), the probit comparator at equal and at unequal
    gains (the comparator link alone), plus the circuit's own conductance normalization."""
    rng = np.random.default_rng(3); W = rng.standard_normal((3, 3)) * 0.8
    out = {}
    for name, link, bh, bv in (("logistic_equal", "logistic", 0.7, 0.7), ("logistic_unequal", "logistic", 1.0, 0.49), ("probit_equal", "probit", 1.0, 1.0), ("probit_unequal", "probit", 1.4, 0.7)):
        T, Ph, Pv = exact_two_step_kernel(W, bh, bv, link, gain_h=bh, gain_v=bv)
        out[name] = dict(beta_h=bh, beta_v=bv, **kolmogorov_affinity(T))
    # the two-step kernel at equal betas with the RBM's marginal pi(s) proportional to prod_j 2 cosh(beta (W^T s)_j): detailed balance exactly
    T, Ph, Pv = exact_two_step_kernel(W, 0.7, 0.7, "logistic")
    S = np.array([[1 - 2 * ((k >> i) & 1) for i in range(3)] for k in range(8)], dtype=float)
    pi_rbm = np.prod(2 * np.cosh(0.7 * (S @ W)), axis=1); pi_rbm /= pi_rbm.sum()
    out["logistic_equal_rbm_marginal_balance"] = float(np.max(np.abs(pi_rbm[:, None] * T - (pi_rbm[:, None] * T).T)))
    out["note"] = ["max_cycle_affinity 0 means the Kolmogorov criterion holds (a reversible chain, a Gibbs stationary state); the entropy production is that of the visible two-step chain",
                   "the probit comparator breaks reversibility at EQUAL gains: no joint measure has probit conditionals on both layers (the conditionals are not compatible in Besag's sense), so the circuit's binarized machine is a non-equilibrium chain already on the diagonal, and the two temperatures add to it off the diagonal"]
    jdump(out, ROOT / "derivation_check.json"); print(json.dumps(out, indent=1))


def cmd_coord(a):
    write_coord(); print("coord written")


def cmd_pace(a):
    refresh_side_channels({}); print(open(ROOT / "pace_log.txt").read().splitlines()[-1])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("predict").set_defaults(fn=cmd_predict)
    sub.add_parser("declare").set_defaults(fn=cmd_declare)
    p = sub.add_parser("amend"); p.add_argument("--text", required=True); p.set_defaults(fn=cmd_amend)
    sub.add_parser("bench").set_defaults(fn=cmd_bench)
    p = sub.add_parser("static"); p.add_argument("--machine", choices=MACHINES, required=True); p.add_argument("--nv", type=int, required=True); p.add_argument("--nh", type=int, required=True)
    p.add_argument("--gain", type=float, required=True); p.add_argument("--real", type=int, default=0); p.add_argument("--split", default="s1", choices=list(SPLITS)); p.add_argument("--kind", default="ord")
    p.add_argument("--nobulk", action="store_true"); p.add_argument("--gain-def", dest="gain_def", choices=["rank1", "bare", "top"]); p.add_argument("--chains", type=int); p.add_argument("--sweeps", type=int); p.add_argument("--burn", type=int); p.add_argument("--fresh", action="store_true"); p.set_defaults(fn=cmd_static)
    p = sub.add_parser("learn"); p.add_argument("--split", required=True, choices=list(SPLITS)); p.add_argument("--seed", type=int, default=0); p.add_argument("--steps", type=int); p.add_argument("--fresh", action="store_true"); p.set_defaults(fn=cmd_learn)
    p = sub.add_parser("queue"); p.add_argument("--lane", required=True, choices=list(LANES)); p.add_argument("--parts", nargs="*"); p.add_argument("--reverse", action="store_true"); p.set_defaults(fn=cmd_queue)
    sub.add_parser("analyze").set_defaults(fn=cmd_analyze)
    sub.add_parser("figures").set_defaults(fn=cmd_figures)
    sub.add_parser("coord").set_defaults(fn=cmd_coord)
    sub.add_parser("derive").set_defaults(fn=cmd_derive)
    sub.add_parser("pace").set_defaults(fn=cmd_pace)
    a = ap.parse_args(argv); a.fn(a)


if __name__ == "__main__":
    main()
