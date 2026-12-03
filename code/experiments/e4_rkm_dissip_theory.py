"""Task clln-e4-rkm-dissip-theory: the dissipation per flip of the binarized Kirchhoff machine, derived (RESEARCH_PLAN.md 13.1, docs/E4_PHASE.md Parts S and V).

Three parts, all CPU, three single-thread lanes (cores 12, 13, 14):
  Part 1  the derivation of the dissipation scout's post hoc law sigma_lin / sigma_lin(0) = 1 - k (m_v m_h) with k about 2 and of the flips law
          1 - f, from the two-temperature heat flow with one (or two) ordered modes; its checks: `enum` (exact alternating chains at N_v + N_h <= 16,
          the identities and the formula), `static` (planted coupling matrices at the landed shapes on 128-chain records, the per-layer decomposition
          of the heat into its mean and fluctuation parts, the bulk variance and the response slope against the formula; CHECK rows, no training),
          `landed` (the formula evaluated on the dissipation scout's recorded (m_v, m_h) series against its recorded sigma_lin, flips and per-flip series).
  Part 2  Baiesi and Rosso's bipartite non-reciprocal chain (arXiv:2512.11415; LITERATURE CONTROL, not a machine of this project): their model with free
          w-bar and with w-bar tied to the two-temperature constraint, trained by THEIR approximate likelihood gradient with persistent chains (their
          Sec. III), sigma per double step on the small layer's composed chain (their eq. 29) and the full alternating chain's entropy production.
  Part 3  the second-transition reader of the dissipation scout's Part 3 rewritten: the second window starts at the first mode's saturation (its
          ordered energy within 5 percent of its plateau), not at its chi peak; the landed Part 3 rows re-read; old and new readers side by side.

THE DERIVATION (Part 1), in the chain's notation (clln_edges/rkm_noneq.py): the hidden half step draws h'_j from the probit at the link argument
a_j = g_h F_j, F_j = (v W + b)_j, and the visible half step v'_i from a_i = g_v (W h' + a)_i; the linearized entropy production per sweep is
sigma_lin = (beta_v^lin - beta_h^lin) Q with beta^lin = (L1 / 2) g and Q = <E>_A - <E>_B the heat the hidden half step delivers (Part S).
(1) The heat is a difference of two field-times-response sums: Q = sum_i <F_i m_i> - sum_j <F_j m_j>, F the field a node sees and m = erf(g F / sqrt 2)
    its mean response (exact: <E>_A = -<v W h'> = -sum_j <F_j h'_j> and h' | v has mean m_j; likewise for the visible step; the bias terms cancel).
(2) Each sum splits into a MEAN part sum <F><m> and a FLUCTUATION part sum cov(F, m). The mean parts are the bilinear energy of the two marginals,
    <v> W <h>, the SAME under pi_A and pi_B (equal marginals): they cancel exactly in Q. With an ordered mode they are the ordered energy
    E_ord = lambda sqrt(N_v N_h) m_v m_h on both layers; the heat is the FLUCTUATION heat alone.
(3) With a Gaussian bulk field (variance V_L of the link argument, mean mu_L eta_j along the mode), Stein's lemma gives the fluctuation part per node
    cov(a, erf(a / sqrt 2)) = V_L sqrt(2 / pi) exp(-mu_L^2 / (2 (1 + V_L))) / sqrt(1 + V_L) and the response m_L = erf(mu_L / sqrt(2 (1 + V_L))), so
    Phi_L = P_L (V_L / V0) sqrt((1 + V0) / (1 + V_L)) exp(-(erfinv m_L)^2), P_L the layer's paramagnetic fluctuation heat (N_L V0 c / g_L; P_v / P_h = sqrt(N_v / N_h)).
    The bulk variance is reduced by the frozen fraction of the layer that SOURCES the field, V_L = V0 (1 - m_O^2) (var(s_i) = 1 - <s_i>^2 per spin),
    and the response slope by the layer's OWN ordering, exp(-(erfinv m_L)^2) = 1 - (pi / 4) m_L^2 + O(m^4).
(4) Q / Q_0 = (r Phi_v - Phi_h) / ((r - 1) P_h), r = sqrt(N_v / N_h). To first order Q / Q_0 = 1 - c_v m_v^2 - c_h m_h^2 with c_v = (beta r - alpha) / (r - 1),
    c_h = (alpha r - beta) / (r - 1), alpha = (2 + V0) / (2 (1 + V0)) (the frozen-source factor through V / sqrt(1 + V)), beta = pi / 4 (the own-saturation factor).
    THE FACTOR 2: each layer's squared magnetization enters the heat twice, once as the frozen source of the other layer's field (alpha) and once as
    the saturated responder (beta); when alpha = beta the two layers' heats are both scaled by (1 - alpha (m_v^2 + m_h^2)) and the difference keeps
    that factor, so Q / Q_0 = 1 - alpha (m_v^2 + m_h^2) = 1 - alpha (m_v / m_h + m_h / m_v) e, e = m_v m_h, which is 1 - 2 alpha e at equal
    magnetizations. The flow's two directions and the hotter layer enter only the normalization (r - 1); the 2 is the two layers.
(5) With the slaving at the onset, m_h / m_v = s = (N_v / N_h)^(1/4) (the fss scout's K_loc), beta drops out exactly and k_e = alpha (s + 1 / s):
    1.89 at layer ratio 2, 1.98 at 4, 2.33 at 16 (V0 = beta_paper pi / 2 = 0.157, alpha 0.932), the same in both directions of the ratio; as both layers
    saturate s tends to 1 and k_e to 2 alpha = 1.86. Where the law bends: the product form (1 - m_O^2) (1 - beta m_L^2) against the linear sum
    (slower fall, + alpha beta m_v^2 m_h^2), the exp term (faster, -(pi^2 / 32) m^4 relative), the drift of s toward 1, the second mode (additive in the frozen
    fraction and in (erfinv m)^2 for orthogonal modes).
(6) Flips: a node whose old state had conditional mean m and whose new state has conditional mean m' flips with probability (1 - m m') / 2 (exact,
    conditional independence given the two fields); in the ordered state <m m'> = m_L^2 (the persistent part) + c_0 (the paramagnetic sweep-to-sweep
    persistence of the fluctuating conditional means, 0.07 to 0.09 of 1 on the landed rows), so flips / flips_0 = 1 - k_f f with f the spin-weighted
    frozen fraction (N_v m_v^2 + N_h m_h^2) / (N_v + N_h) and k_f = 1 / (1 - c_0) if the persistence part is untouched by the ordering (1.07 to 1.10), 1 if
    it falls in proportion.
(7) Per flip: (1 - k_e e) / (1 - k_f f); on the product variable k_pf = k_e - k_f f / e with f / e = (N_v + N_h s^2) / ((N_v + N_h) s) at the onset slaving:
    the fall grows with the layer ratio because f / e falls with it (0.96 at ratio 2, 0.85 at 4, 0.59 at 16) while k_e grows.
Every prediction is declared as a number in declared.json before the check rows (`declare`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from scipy.special import erfinv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clln_edges import rkm_noneq as Q                                      # noqa: E402
from clln_edges.paths import results_dir                                   # noqa: E402

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)

EXP = "e4_rkm_dissip_theory"
ROOT = results_dir(EXP)
DISS_ROOT = results_dir("e4_rkm_dissipation")
COORD = Path("coord/clln_edges_rkm_dissip_theory_agent.json")
BETA = 0.1; SIGMA0 = 1e-3; G_LEAK = 1e-4
V0_BARE = BETA * math.pi / 2                       # the paramagnetic variance of the link argument before the bulk's coherent renormalization
ALPHA = (2 + V0_BARE) / (2 * (1 + V0_BARE))
BETA_SAT = math.pi / 4
L1 = Q.L1_PROBIT
# the landed shapes (N_v, N_h) of the dissipation scout's Part 3 (the diagonal for the flips law only)
SHAPES = [(400, 100), (100, 400), (566, 283), (283, 566), (1600, 100), (100, 1600), (200, 200), (1000, 250), (250, 1000)]
ENUM_SHAPES = [(12, 4), (4, 12), (10, 6), (6, 10), (8, 8)]
STATIC_W = [0.0, 0.8, 0.95, 1.05, 1.15, 1.25, 1.35, 1.5, 1.7, 2.0]       # w_eff along u1 (0.0 = the random init)


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def jdump(obj, p):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=_default)
    os.replace(tmp, p)


def _default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def jload(p):
    with open(p) as f:
        return json.load(f)


def gstats(vals):
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], dtype=float)
    if v.size == 0:
        return None
    return dict(n=int(v.size), mean=float(v.mean()), sd=float(v.std(ddof=1)) if v.size > 1 else 0.0, se=float(v.std(ddof=1) / math.sqrt(v.size)) if v.size > 1 else 0.0,
                min=float(v.min()), max=float(v.max()))


# ---------------------------------------------------------------------------------------------------------------------
# the formula
# ---------------------------------------------------------------------------------------------------------------------
def slaving_s(n_v, n_h):
    """m_h / m_v at the onset: (N_v / N_h)^(1/4) (the fss scout's K_loc on the two-temperature machine)."""
    return (n_v / n_h) ** 0.25


def coefficients(n_v, n_h, V0=V0_BARE):
    """The first-order coefficients of Q / Q_0 = 1 - c_v m_v^2 - c_h m_h^2 and the onset k_e on the product variable."""
    r = math.sqrt(n_v / n_h); alpha = (2 + V0) / (2 * (1 + V0)); beta = BETA_SAT
    c_v = (beta * r - alpha) / (r - 1) if r != 1 else float("nan"); c_h = (alpha * r - beta) / (r - 1) if r != 1 else float("nan")
    s = slaving_s(n_v, n_h)
    k_e = alpha * (s + 1 / s)
    f_over_e = (n_v + n_h * s * s) / ((n_v + n_h) * s)
    return dict(r=r, alpha=alpha, beta=beta, c_v=c_v, c_h=c_h, s=s, k_e_onset=k_e, f_over_e_onset=f_over_e, k_e_saturated=2 * alpha, V0=V0)


def phi_layer(m_own, m_other, V0):
    """Phi_L / P_L: the layer's fluctuation heat over its paramagnetic value, from its own magnetization(s) and the field-sourcing layer's.
    m_own, m_other: arrays (..., K) over K orthogonal modes or scalars. V_L = V0 (1 - sum m_other^2); the slope factor exp(-sum (erfinv m_own)^2)."""
    m_own = np.atleast_1d(np.asarray(m_own, dtype=float)); m_other = np.atleast_1d(np.asarray(m_other, dtype=float))
    fo = np.clip((m_other ** 2).sum(-1), 0.0, 0.999999); VL = V0 * (1 - fo)
    mo = np.clip(np.abs(m_own), 0.0, 0.999999)
    slope = np.exp(-(erfinv(mo) ** 2).sum(-1))
    return (1 - fo) * np.sqrt((1 + V0) / (1 + VL)) * slope


def r_eff(n_v, n_h, V0_v=V0_BARE, V0_h=V0_BARE):
    """P_v / P_h, the ratio of the two layers' paramagnetic fluctuation heats: sqrt(N_v / N_h) when the two bulk variances are equal (the bare picture) and
    sqrt(N_v / N_h) [V0_v / sqrt(1 + V0_v)] / [V0_h / sqrt(1 + V0_h)] with the measured per-layer variances (the bulk's coherent renormalization differs
    per layer: the larger layer's field, sourced by the smaller, is renormalized more)."""
    return math.sqrt(n_v / n_h) * (V0_v / math.sqrt(1 + V0_v)) / (V0_h / math.sqrt(1 + V0_h))


def phi_layer_V(m_own, V, V0):
    """Phi_L / P_L with the bulk variance V given (measured, or V0 (1 - q_O) + the critical term): (V / V0) sqrt((1 + V0) / (1 + V)) exp(-sum (erfinv m_own)^2)."""
    m_own = np.atleast_1d(np.asarray(m_own, dtype=float)); V = np.asarray(V, dtype=float)
    mo = np.clip(np.abs(m_own), 0.0, 0.999999)
    return (V / V0) * np.sqrt((1 + V0) / (1 + V)) * np.exp(-(erfinv(mo) ** 2).sum(-1))


def crit_terms(mv, mh, n_v, n_h, chi_within_v, V0_v, V0_h):
    """The critical enhancement of each layer's bulk variance by the mode's within-well amplitude fluctuation (chi_within_v = var(u . v) within a well,
    the paramagnet 1): the hidden field's excess 2 (1 + V0_h) (erfinv m_h)^2 chi_within_v / (N_v m_v^2) and the visible's through the slaving
    chi_within_h / N_h = (m_h / m_v)^2 chi_within_v / N_v: 2 (1 + V0_v) (erfinv m_v)^2 chi_within_v / (N_v m_v^2). First mode only."""
    mv1 = np.clip(np.abs(np.asarray(mv, dtype=float)[..., 0]), 1e-6, 0.999999); mh1 = np.clip(np.abs(np.asarray(mh, dtype=float)[..., 0]), 1e-6, 0.999999)
    cw = np.maximum(np.asarray(chi_within_v, dtype=float), 0.0)
    ch = 2 * (1 + V0_h) * erfinv(mh1) ** 2 * cw / (n_v * mv1 ** 2)
    cv = 2 * (1 + V0_v) * erfinv(mv1) ** 2 * cw / (n_v * mv1 ** 2)
    # the small-m limit (erfinv m)^2 / m^2 -> pi / 4 keeps the terms finite at the init
    small = mv1 < 0.02
    ch = np.where(small, 2 * (1 + V0_h) * (math.pi / 4) * (mh1 / mv1) ** 2 * cw / n_v, ch); cv = np.where(small, 2 * (1 + V0_v) * (math.pi / 4) * cw / n_v, cv)
    return cv, ch


def heat_formula(mv, mh, n_v, n_h, V0_v=V0_BARE, V0_h=V0_BARE, chi_within_v=None):
    """Q / Q_0 from the magnetizations along the modes (mv, mh arrays (..., K) in spin units): (r Phi_v - Phi_h) / (r - 1) with r = P_v / P_h (r_eff);
    with chi_within_v the critical enhancement of the bulk variances is added."""
    r = r_eff(n_v, n_h, V0_v, V0_h)
    if chi_within_v is None:
        phv = phi_layer(mv, mh, V0_v); phh = phi_layer(mh, mv, V0_h)
    else:
        mv_ = np.atleast_1d(np.asarray(mv, dtype=float)); mh_ = np.atleast_1d(np.asarray(mh, dtype=float))
        cv, ch = crit_terms(mv_, mh_, n_v, n_h, chi_within_v, V0_v, V0_h)
        Vv = V0_v * (1 - np.clip((mh_ ** 2).sum(-1), 0, 0.999999)) * (1 + cv); Vh = V0_h * (1 - np.clip((mv_ ** 2).sum(-1), 0, 0.999999)) * (1 + ch)
        phv = phi_layer_V(mv_, Vv, V0_v); phh = phi_layer_V(mh_, Vh, V0_h)
    if abs(r - 1) < 1e-12:
        return np.full_like(phv, np.nan)
    return (r * phv - phh) / (r - 1)


def heat_linear(mv, mh, n_v, n_h, V0=V0_BARE, V0_v=None, V0_h=None):
    """The first-order form 1 - c_v m_v^2 - c_h m_h^2 with r = P_v / P_h (r_eff when the per-layer V0 are given) and the per-layer alpha."""
    mv = np.atleast_1d(np.asarray(mv, dtype=float)); mh = np.atleast_1d(np.asarray(mh, dtype=float))
    if V0_v is None:
        c = coefficients(n_v, n_h, V0); cv, ch = c["c_v"], c["c_h"]
    else:
        r = r_eff(n_v, n_h, V0_v, V0_h); a_v = (2 + V0_v) / (2 * (1 + V0_v)); a_h = (2 + V0_h) / (2 * (1 + V0_h)); b = BETA_SAT
        cv = (b * r - a_h) / (r - 1); ch = (a_v * r - b) / (r - 1)
    return 1 - cv * (mv ** 2).sum(-1) - ch * (mh ** 2).sum(-1)


def flips_formula(mv, mh, n_v, n_h, k_f=1.0):
    mv = np.atleast_1d(np.asarray(mv, dtype=float)); mh = np.atleast_1d(np.asarray(mh, dtype=float))
    f = (n_v * (mv ** 2).sum(-1) + n_h * (mh ** 2).sum(-1)) / (n_v + n_h)
    return 1 - k_f * f, f


def fit_k(x, y):
    """y = intercept - k x by least squares; returns k, the intercept and the rms residual (the dissipation scout's law fit)."""
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float); ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return dict(k=None, intercept=None, rms=None, n=int(ok.sum()))
    A = np.vstack([x[ok], np.ones(ok.sum())]).T; c, *_ = np.linalg.lstsq(A, y[ok], rcond=None)
    return dict(k=float(-c[0]), intercept=float(c[1]), rms=float(np.sqrt(np.mean((A @ c - y[ok]) ** 2))), n=int(ok.sum()))


# ---------------------------------------------------------------------------------------------------------------------
# declare
# ---------------------------------------------------------------------------------------------------------------------
def cmd_declare(a):
    p = ROOT / "declared.json"
    if p.exists() and not a.force:
        print("exists", p); return
    pred_shapes = {}
    for (nv, nh) in SHAPES:
        if nv == nh:
            continue
        c = coefficients(nv, nh)
        # the per-flip k on the product variable from the leading-order forms (k_f 1.04) and from the full forms fitted over e in [0, 0.3] at the onset slaving
        e = np.linspace(0, 0.3, 61); s = c["s"]; mv = np.sqrt(e / s); mh = s * mv
        full = heat_formula(mv[:, None], mh[:, None], nv, nh) / flips_formula(mv[:, None], mh[:, None], nv, nh, 1.04)[0]
        pred_shapes[f"{nv}_{nh}"] = dict(n_v=nv, n_h=nh, ratio=nh / nv, s=c["s"], c_v=c["c_v"], c_h=c["c_h"], k_e_onset=c["k_e_onset"], f_over_e_onset=c["f_over_e_onset"],
                                        k_pf_leading=c["k_e_onset"] - 1.04 * c["f_over_e_onset"], k_pf_full_fit_e03=fit_k(e, full)["k"],
                                        k_e_full_fit_e03=fit_k(e, heat_formula(mv[:, None], mh[:, None], nv, nh))["k"])
    dec = dict(
        declared_at=now(), task="clln-e4-rkm-dissip-theory", base="main 03340934 plus branch clln-e4-rkm-dissipation (head 4e7d13b6) merged; the dissipation scout's rows, series and readers (results/e4_rkm_dissipation/) as landed; the non-equilibrium scout's estimators",
        question="(1) derive the coefficient 2 of sigma_lin / sigma_lin(0) = 1 - k (m_v m_h) and the frozen-fraction law of the flips; (2) is Baiesi and Rosso's sign (sigma grows through likelihood training) the property of their unconstrained non-reciprocity; (3) the per-feature kink at the rows' full precision with a second-transition window that starts at the first mode's saturation",
        part1=dict(
            derivation="the module docstring of experiments/e4_rkm_dissip_theory.py (points 1 to 7): the heat is the two layers' fluctuation heats' difference (the mean parts, the ordered energy, cancel exactly); each layer's fluctuation heat is reduced by the frozen fraction of the layer sourcing its field (alpha = (2 + V0) / (2 (1 + V0)) = 0.932 at V0 0.157) and by its own saturation (beta = pi / 4 = 0.785); the factor 2 is the two layers' squared magnetizations",
            predictions=dict(
                P1_heat_law="sigma_lin / sigma_lin(0) = Q / Q_0 = (r Phi_v - Phi_h) / (r - 1), r = sqrt(N_v / N_h), Phi_L = (1 - m_O^2) sqrt((1 + V0) / (1 + V0 (1 - m_O^2))) exp(-(erfinv m_L)^2) summed over modes; to first order 1 - c_v m_v^2 - c_h m_h^2",
                P1_k_onset="on the product variable e = m_v m_h at the onset slaving m_h / m_v = (N_v / N_h)^(1/4): k_e = alpha (s + 1/s), independent of beta and of the ratio's direction: 1.89 (ratio 2), 1.98 (ratio 4), 2.33 (ratio 16); 2 alpha = 1.86 when the layers' magnetizations are equal",
                P1_k_tolerance="the landed k_lin (the scout's whole-row fit, 1.80 to 2.21) is reproduced within 0.25 by the FULL form evaluated on each row's own recorded (m_v, m_h) series and fitted the scout's way (the comparison that counts); the onset values lie in 1.75 to 2.45 across the ratios; the ratio-16 rows read under their onset value because the slaving ratio drifts toward 1 over the fit range",
                P1_full_form_residual="the full form reproduces lin(t) / lin(0) within rms 0.03 on every landed off-diagonal row; the first-order form's residual grows past e 0.25 (the law bends: the product form falls slower than the linear sum)",
                P1_flips="flips / flips_0 = 1 - k_f f, f = (N_v m_v^2 + N_h m_h^2) / (N_v + N_h), k_f between 1.00 and 1.10 (1 / (1 - c_0), c_0 = 1 - flips_0 / (N / 2) = 0.07 to 0.09 on the landed rows); the same k_f on the diagonal",
                P1_per_flip="sigma per flip / init = (1 - k_e e) / (1 - k_f f); the landed per-flip k on e (0.84 to 0.87 at ratio 2, 1.25 to 1.32 at ratio 4, 1.70 to 1.72 at ratio 16) within 0.2 of the full form evaluated on each row's series; the leading-order onset values k_e - 1.04 f / e: 0.90, 1.09, 1.72",
                P1_second_order="the law bends upward (a slower fall than linear) once a layer's m exceeds about 0.5: the product (1 - m_O^2)(1 - beta m_L^2) against the sum; the exp term adds a faster fall of relative size (pi^2 / 32) m^4; the slaving ratio drifts toward 1 (k on e falls toward 2 alpha); two modes add in the frozen fractions",
                P1_enum="on the exact alternating chains (N_v + N_h = 16): sigma_lin = (beta_v^lin - beta_h^lin) Q to 1e-10 relative; the flips identity sum_j (1 - <m_j m_j'>) / 2 exact to 1e-10; the mean parts of the two layers' heats equal within the sector-leak (under 5 percent of the ordered energy where the sector mass exceeds 0.9); Q / Q_0 within 0.15 of the full form at e <= 0.3 (finite-size Gaussianity of a 4- to 12-term field)",
                P1_static="on 128-chain records of planted matrices at the landed shapes: the two layers' mean parts equal within 2 percent of E_ord; V_L / V0_L = 1 - m_O^2 within 0.05; Phi_L / P_L within 0.05 of the formula; Q / Q_0 within 0.05 of the full form up to e 0.4; the flips within 0.03 of 1 - k_f f",
                per_shape=pred_shapes),
            check_rows="enum: 5 shapes x about 12 planted amplitudes (exact, seconds); static: 8 shapes x 10 w_eff x 2 seeds, 128 chains x 300 sweeps (burn 75); landed: the 56 Part 3 series of results/e4_rkm_dissipation/series.json (no training anywhere in Part 1)"),
        part2=dict(
            model="Baiesi and Rosso (arXiv:2512.11415): {0,1} units, p(x_i = 1 | z) = sigmoid((w z + a)_i), p(z_al = 1 | x) = sigmoid((wbar x + abar)_al); the approximate likelihood gradient of their eqs. 16a to 16d with the centering trick (eq. 17), persistent chains of T = 40 double steps, RMSprop (lr 1e-3 here, their 0.1 is for D 784), minibatch 10 to 50 linear over 120 epochs of 30 steps (3600 updates); init wbar = 0, abar = 0, w ~ N(0, (2 / sqrt(D + L))^2), a = 0; LITERATURE CONTROL, not a machine of this project",
            arms=dict(free="their model: w and wbar independent", tied="wbar = (g_h / g_v) w^T with g_h / g_v = sqrt(L / D), the two-temperature constraint of this thread's chain at the shape (in the normalized-temperature convention of Part R, beta_v / beta_h = sqrt(N_h / N_v); the same statement), trained by the same gradient through the tie (dL/dw = dL/dw + (g_h / g_v) (dL/dwbar)^T); abar free"),
            data="planted two-mode sets by rkm.PlantedData(n_v = D, c = (0.6, 0.5), noise 0.6, 10000 rows, seed 0), spins mapped to {0,1}",
            shapes=[[32, 8], [8, 32], [16, 16]], seeds=[0, 1, 2],
            observables="per 30 updates: (a) sigma_BR = the Schnakenberg entropy production per double step of the composed chain on the SMALL layer (their eq. 29, M on 2^8 states estimated by 4000 samples of the other layer per state, the stationary p by the direct solve; on (32, 8) and (16, 16)'s hidden chain M = Abar A, on (8, 32) the visible chain K = A Abar); (b) the full alternating chain's entropy production per sweep (rkm_noneq.run_chain on the logistic chain with per-layer gains, 128 persistent chains x 300 sweeps, burn 75, the control-variate form) with its flips per sweep and per flip; (c) the ordered energy e = sum over the two data modes of m_v m_h (|m| per chain along the data's modes and their hidden images), the frozen fraction f; (d) the exact log-likelihood of the data (2^L hidden states on (32, 8) and (16, 16); 2^8 visible states on (8, 32) through the visible chain) as the training monitor",
            predictions=dict(
                tied="the full chain's sigma per sweep falls through training as 1 - k_e e with k_e between 1.8 and 2.6 (the logistic link's alpha and beta differ from the probit's: the saturation factor is 1 - m^2 exactly), the flips as 1 - k_f f with k_f 1.0 to 1.1, the per flip as (1 - k_e e) / (1 - k_f f) (falling where 2 e > f: on (32, 8) and (8, 32); level within 0.1 on (16, 16) where the two-temperature heat flow vanishes and only the logistic has no comparator residual, so sigma stays within 0.1 of zero per spin); sigma_BR falls too (a coarse-graining of the same chain) on the off-diagonal shapes",
                free="their sign: sigma_BR rises from 0 (wbar = 0 at init) through training and ends positive at a seed-dependent level, with the final sigma_BR spread by more than a factor 2 across seeds (their Fig. 2(b)); the full chain's sigma per sweep and per flip rise with it; the decisive reading is the SIGN of d sigma / d t over the second half of training (after the ordered energy has risen), negative on the tied arm and positive on the free arm on 3 of 3 seeds per shape",
                fallback="if the free arm's sigma_BR does not keep rising at this size (saturates or falls after the first 600 updates), the comparison claims only that the tied arm falls by the law and the free arm does not fall by it; the size at which their rise appears is then the stated open point"),
            compute="3 lanes, one row 5 to 20 min; 18 rows"),
        part3=dict(
            reader="the second-feature window starts at the first checkpoint whose first-mode ordered energy e_1 = m_1 m_1h (3-point smoothed) is within 5 percent of its plateau (the maximum of the smoothed e_1 over the row up to the chi_u2 peak), and ends 1.5x its length past the chi_u2 peak (as the first reader's window); the two-segment fit of sigma (and sigma_lin, per flip) against w_eff along u2 in that window; the breakpoint against the chi_u2 peak and against the u2 onset (w2 = 1); the slope after the second break against the first's after-slope (both relative to sigma_init); the law's k through the second window on e = e_1 + e_2 against the first window's k",
            predictions=dict(second_break="a second break of the same sign (the after-slope more negative) on all 8 off-diagonal shapes, on 4 of 5 rows or better, |z| > 3; its breakpoint 0.03 to 0.10 below the chi_u2 peak and 0.02 to 0.12 above w2 = 1 (the first break's offsets 0.05 to 0.07 and 0.04 to 0.11)",
                             misfires="the two misfiring shapes ((1600, 100) and (1000, 250)) read a second break of the right sign with the new window (|z| > 3 on 3 of 5 and 2 of 3 rows)",
                             slopes="the second break's after-slope against w2 is within a factor 2 of the first's against w1 (relative to sigma_init), and the law's k on e through the second window equals the first window's within 20 percent (the scout's amendment 3 reading)",
                             diagonal="no second fall on (200, 200) (a further rise)"),
            rows="the 56 landed series (results/e4_rkm_dissipation/series.json part3; the 35 off-diagonal rows plus the diagonal), no new rows"),
        compute="CPU only, cores 12, 13, 14; nothing on the GPU; registered as clln_edges_rkm_dissip_theory_agent", amendments=[])
    jdump(dec, p); print("declared", p, dec["declared_at"])


def cmd_amend(a):
    p = ROOT / "declared.json"; dec = jload(p)
    dec.setdefault("amendments", []).append(dict(at=now(), note=a.note))
    jdump(dec, p); print("amended", len(dec["amendments"]))


# ---------------------------------------------------------------------------------------------------------------------
# Part 1 a: the exact enumerable instances
# ---------------------------------------------------------------------------------------------------------------------
def exact_tables(chain):
    """The exact conditionals, marginals and phase states of a small chain (the first lines of rkm_noneq.exact_stationary, kept here for the sector
    and flip measures): Sv, Sh, Ph (nv, nh) = P(h | v), Pv (nh, nv) = P(v | h), pi_v, pi_h, piA, piB, the per-node P(+|v) and P(+|h), the responses."""
    Sv = Q.all_states(chain.n_v); Sh = Q.all_states(chain.n_h)
    ah = chain.arg_h(Sv); av = chain.arg_v(Sh)
    lp_plus_h = chain.log_link(torch.ones_like(ah), ah); lp_minus_h = chain.log_link(-torch.ones_like(ah), ah)
    Hb = (Sh > 0).double(); logPh = lp_plus_h @ Hb.T + lp_minus_h @ (1 - Hb).T
    lp_plus_v = chain.log_link(torch.ones_like(av), av); lp_minus_v = chain.log_link(-torch.ones_like(av), av)
    Vb = (Sv > 0).double(); logPv = lp_plus_v @ Vb.T + lp_minus_v @ (1 - Vb).T
    Ph = logPh.exp().numpy(); Pv = logPv.exp().numpy()
    nv, nh = Ph.shape
    if nv <= nh:
        pi_v = Q.stationary_of(Ph @ Pv); pi_h = pi_v @ Ph
    else:
        pi_h = Q.stationary_of(Pv @ Ph); pi_v = pi_h @ Pv
    piA = pi_v[:, None] * Ph; piB = (pi_h[:, None] * Pv).T
    return dict(Sv=Sv.numpy(), Sh=Sh.numpy(), Ph=Ph, Pv=Pv, pi_v=pi_v, pi_h=pi_h, piA=piA, piB=piB, ah=ah.numpy(), av=av.numpy(),
                mh_cond=chain.mean_spin(ah).numpy(), mv_cond=chain.mean_spin(av).numpy(), Tvv=Ph @ Pv)


def enum_point(chain, u, v):
    """Exact measures on one small chain: sigma (Jeffreys), sigma_lin, the heat, the identity sigma_lin = (beta_v - beta_h) Q, the exact flips with the
    posterior-mean identity (exact) and the previous-field form (the mean-field one), the sector-restricted magnetizations and the mean / fluctuation
    split of the two layers' heats."""
    ex = Q.exact_stationary(chain, currents=False, fit=False)
    T = exact_tables(chain)
    Sv, Sh, piA, piB = T["Sv"], T["Sh"], T["piA"], T["piB"]
    W = chain.W.numpy()
    X = (Sv @ W) @ Sh.T                                           # (nv, nh) v W h
    XA = float((piA * X).sum()); XB = float((piB * X).sum())
    bl_h = float(chain.beta_lin_h().mean()); bl_v = float(chain.beta_lin_v().mean())
    out = dict(sigma=ex["sigma"], sigma_lin=ex["sigma_lin"], sigma_nl=ex["sigma_nl"], dE_h=ex["dE_h"], heat_W=XB - XA, beta_lin_h=bl_h, beta_lin_v=bl_v,
               identity_lin=(bl_v - bl_h) * ex["dE_h"], n_spins=ex["n_spins"], gain_cv_h=float(chain.gain_h().std() / chain.gain_h().mean()))
    out["identity_rel_err"] = abs(out["identity_lin"] - ex["sigma_lin"]) / max(abs(ex["sigma_lin"]), 1e-300)
    # exact flips per sweep: hidden node j, old state from piB (v, h), new from P(h'_j | v)
    Hb = (Sh > 0).astype(float); Vb = (Sv > 0).astype(float)
    Pp_h = 0.5 * (1 + T["mh_cond"]); Pp_v = 0.5 * (1 + T["mv_cond"])           # (nv, N_h), (nh, N_v)
    Qh = piB @ Hb                                                             # (nv, N_h): mass of h_j = + at each v (start of the sweep)
    flips_h = float(np.sum(Pp_h * (T["pi_v"][:, None] - Qh) + (1 - Pp_h) * Qh))
    Qv = piA.T @ Vb                                                           # (nh, N_v): mass of v_i = + at each h' (start of the visible step)
    flips_v = float(np.sum(Pp_v * (T["pi_h"][:, None] - Qv) + (1 - Pp_v) * Qv))
    # (i) the exact identity P(flip_j) = sum_v pi_v(v) (1 - mpost_j(v) m'_j(v)) / 2 with mpost the posterior mean of the OLD state given v (h'_j is
    # independent of h_j given v); (ii) the mean-field form with the old state's own conditional mean m_j(v_prev): <m_j(v_prev) m_j(v)> over pi_v T_vv
    with np.errstate(divide="ignore", invalid="ignore"):
        mpost_h = np.where(T["pi_v"][:, None] > 0, (2 * Qh - T["pi_v"][:, None]) / T["pi_v"][:, None], 0.0)
        mpost_v = np.where(T["pi_h"][:, None] > 0, (2 * Qv - T["pi_h"][:, None]) / T["pi_h"][:, None], 0.0)
    mh = T["mh_cond"]; mv = T["mv_cond"]
    ident_post = float(0.5 * np.sum(T["pi_v"][:, None] * (1 - mpost_h * mh)) + 0.5 * np.sum(T["pi_h"][:, None] * (1 - mpost_v * mv)))
    corr_h = np.einsum("vj,v,vw,wj->j", mh, T["pi_v"], T["Tvv"], mh)
    Thh = T["Pv"] @ T["Ph"]
    corr_v = np.einsum("hi,h,hk,ki->i", mv, T["pi_h"], Thh, mv)
    out.update(flips_h=flips_h, flips_v=flips_v, flips=flips_h + flips_v, flips_identity_posterior=ident_post,
               flips_identity_meanfield=float(0.5 * (1 - corr_h).sum() + 0.5 * (1 - corr_v).sum()), corr_h_mean=float(corr_h.mean()), corr_v_mean=float(corr_v.mean()))
    out["flips_identity_rel_err"] = abs(out["flips_identity_posterior"] - out["flips"]) / out["flips"]
    out["flips_meanfield_rel_err"] = abs(out["flips_identity_meanfield"] - out["flips"]) / out["flips"]
    # the sector (u . v > 0) magnetizations and the mean / fluctuation split per layer
    pu = Sv @ u; ph_ = Sh @ v
    secA = pu > 0; wA = piA[secA].sum(); wB = piB[secA].sum()
    mv_A = float((piA[secA].sum(1) * pu[secA]).sum() / wA / math.sqrt(chain.n_v)); mh_A = float((piA[secA].sum(0) @ ph_) / wA / math.sqrt(chain.n_h))
    mv_B = float((piB[secA].sum(1) * pu[secA]).sum() / wB / math.sqrt(chain.n_v)); mh_B = float((piB[secA].sum(0) @ ph_) / wB / math.sqrt(chain.n_h))
    vA = (piA[secA].sum(1) @ Sv[secA]) / wA; hA = (piA[secA].sum(0) @ Sh) / wA
    vB = (piB[secA].sum(1) @ Sv[secA]) / wB; hB = (piB[secA].sum(0) @ Sh) / wB
    meanA = float(vA @ W @ hA); meanB = float(vB @ W @ hB)
    XA_s = float((piA[secA] * X[secA]).sum() / wA); XB_s = float((piB[secA] * X[secA]).sum() / wB)
    # the sector leak: the mass of pi_B(v', h') with u . v' < 0 given u . v > 0 at the start (the probability of crossing in one sweep)
    out.update(sector_mass_A=float(wA), sector_mass_B=float(wB), m_v=0.5 * (mv_A + mv_B), m_h=0.5 * (mh_A + mh_B), m_v_A=mv_A, m_h_A=mh_A, m_v_B=mv_B, m_h_B=mh_B,
               mean_part_A=meanA, mean_part_B=meanB, fluct_A=XA_s - meanA, fluct_B=XB_s - meanB, heat_sector=XB_s - XA_s, E_ord=float(0.5 * (meanA + meanB)),
               cross_prob=float(1 - (T["pi_v"][secA] @ T["Tvv"][secA][:, secA].sum(1)) / T["pi_v"][secA].sum()))
    out["e"] = out["m_v"] * out["m_h"]
    return out


def cmd_enum(a):
    """The exact enumerable check at N_v + N_h = 16 on the matched (uniform-gain) probit chain of the planted matrix (amendment 1: the circuit's conductance
    normalization bounds w_eff at 0.7 for N <= 16 at beta 0.1, so it cannot order there; the matched chain's gains are the circuit's init gains, frozen).
    The planted amplitude spans the paramagnet to deep order; the formula takes the magnetizations as the excess over the paramagnetic sector floor."""
    out_dir = ROOT / "enum"; out_dir.mkdir(parents=True, exist_ok=True)
    for (nv, nh) in ENUM_SHAPES:
        for seed in (0, 1):
            p = out_dir / f"enum_{nv}_{nh}_s{seed}.json"
            if p.exists() and not a.force:
                print("exists", p); continue
            rows = []; t0 = time.time()
            c_on = math.sqrt(math.sqrt(nv * nh) * (1 + V0_BARE) / BETA)          # the planted amplitude of the onset (K_h K_v = 1)
            for cf in [0.0, 0.3, 0.6, 0.8, 0.9, 1.0, 1.1, 1.2, 1.35, 1.5, 1.75, 2.0, 2.5, 3.0]:
                c = cf * c_on
                W, _, _ = Q.planted_W(nv, nh, c, seed, SIGMA0)
                u1, v1 = Q.top_direction(W)
                ch = Q.machine_family(W, nv, nh, SIGMA0, BETA, G_LEAK)["rbm_t"]
                weff = Q.effective_coupling_probit(ch, u1)
                r = enum_point(ch, u1, v1); r.update(c=c, c_over_onset=cf, weff=weff)
                rows.append(r)
            Q0 = rows[0]["dE_h"]; m_v0 = rows[0]["m_v"]; m_h0 = rows[0]["m_h"]
            for r in rows:
                r["Q_over_Q0"] = r["dE_h"] / Q0 if Q0 else None
                mv_x = math.sqrt(max(r["m_v"] ** 2 - m_v0 ** 2, 0.0)); mh_x = math.sqrt(max(r["m_h"] ** 2 - m_h0 ** 2, 0.0))
                r["m_v_excess"] = mv_x; r["m_h_excess"] = mh_x; r["e_excess"] = mv_x * mh_x
                r["formula_full"] = float(heat_formula(np.array([[mv_x]]), np.array([[mh_x]]), nv, nh)[0]) if nv != nh else None
                r["formula_linear"] = float(heat_linear(np.array([[mv_x]]), np.array([[mh_x]]), nv, nh)[0]) if nv != nh else None
                r["formula_full_raw"] = float(heat_formula(np.array([[r["m_v"]]]), np.array([[r["m_h"]]]), nv, nh)[0]) / float(heat_formula(np.array([[m_v0]]), np.array([[m_h0]]), nv, nh)[0]) if nv != nh else None
                r["flips_over_0"] = r["flips"] / rows[0]["flips"]
                r["flips_formula"] = float(flips_formula(np.array([[mv_x]]), np.array([[mh_x]]), nv, nh, 1.0)[0][0])
                r["mean_part_diff_over_Eord"] = (r["mean_part_B"] - r["mean_part_A"]) / r["E_ord"] if abs(r["E_ord"]) > 1e-12 else None
            jdump(dict(n_v=nv, n_h=nh, seed=seed, machine="rbm_t (uniform gains)", c_onset=c_on, rows=rows, seconds=time.time() - t0, written=now()), p)
            print(f"enum ({nv},{nh}) s{seed}: {len(rows)} points {time.time() - t0:.0f}s; identity rel err max {max(r['identity_rel_err'] for r in rows):.1e}, "
                  f"flips posterior identity max {max(r['flips_identity_rel_err'] for r in rows):.1e}, mean-field flips err max {max(r['flips_meanfield_rel_err'] for r in rows):.2f}", flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# Part 1 b: the static planted check rows on chains
# ---------------------------------------------------------------------------------------------------------------------
def run_chain_fields(chain, v0, n_sweeps, gen, burn, u, v):
    """Block-Gibbs sweeps recording, per chain over the sweeps after burn: the time averages of F_j h'_j, F_j, h'_j, a_j, a_j^2 (hidden) and the same on the
    visible layer, the projections on u and v, the entropy production terms (the chain's law: rkm_noneq.run_chain's), the flips; returns the per-layer
    mean and fluctuation parts of the heat, the link-argument variances about the per-chain means and the summary."""
    vv = v0.double(); B = vv.shape[0]
    W = chain.W; gh = chain.gain_h(); gv = chain.gain_v(); bh = chain.b; av_ = chain.a
    h = chain.sample_h(vv, gen)
    acc = {k: torch.zeros(B, n, dtype=torch.float64) for k, n in (("Fh_h", chain.n_h), ("Fh", chain.n_h), ("h", chain.n_h), ("ah", chain.n_h), ("ah2", chain.n_h),
                                                                   ("Fv_v", chain.n_v), ("Fv", chain.n_v), ("v", chain.n_v), ("av", chain.n_v), ("av2", chain.n_v))}
    sig = torch.zeros(B); lin = torch.zeros(B); dEh = torch.zeros(B); dEt = torch.zeros(B); fl_h = torch.zeros(B); fl_v = torch.zeros(B)
    pu = torch.zeros(B); pv = torch.zeros(B); n_acc = 0
    ut = torch.as_tensor(u, dtype=torch.float64); vt = torch.as_tensor(v, dtype=torch.float64)
    for t in range(n_sweeps):
        Fh = vv @ W + bh[None]; ah = Fh * gh[None]
        p, L = chain.p_and_L(ah)
        uu = torch.rand(ah.shape, generator=gen, dtype=torch.float64)
        h_new = torch.where(uu < p, 1.0, -1.0).double(); dh = h_new - h
        s_h = 0.5 * (dh * L).sum(1); l_h = 0.5 * L1 * (dh * ah).sum(1); de_h = -(Fh * dh).sum(1)
        Fv = h_new @ W.T + av_[None]; avv = Fv * gv[None]
        p, L = chain.p_and_L(avv)
        uu = torch.rand(avv.shape, generator=gen, dtype=torch.float64)
        v_new = torch.where(uu < p, 1.0, -1.0).double(); dv = v_new - vv
        s_v = 0.5 * (dv * L).sum(1); l_v = 0.5 * L1 * (dv * avv).sum(1); de_v = -(Fv * dv).sum(1)
        if t >= burn:
            acc["Fh_h"] += Fh * h_new; acc["Fh"] += Fh; acc["h"] += h_new; acc["ah"] += ah; acc["ah2"] += ah ** 2
            acc["Fv_v"] += Fv * v_new; acc["Fv"] += Fv; acc["v"] += v_new; acc["av"] += avv; acc["av2"] += avv ** 2
            sig += s_h + s_v; lin += l_h + l_v; dEh += de_h; dEt += de_h + de_v
            fl_h += (dh != 0).double().mean(1); fl_v += (dv != 0).double().mean(1)
            pu += (v_new @ ut); pv += (h_new @ vt); n_acc += 1
        h, vv = h_new, v_new
    for k in acc:
        acc[k] /= n_acc
    sig /= n_acc; lin /= n_acc; dEh /= n_acc; dEt /= n_acc; fl_h /= n_acc; fl_v /= n_acc; pu /= n_acc; pv /= n_acc
    # per-chain covariance sums (the fluctuation parts) and mean parts, averaged over chains
    fluct_h = (acc["Fh_h"] - acc["Fh"] * acc["h"]).sum(1); mean_h = (acc["Fh"] * acc["h"]).sum(1)
    fluct_v = (acc["Fv_v"] - acc["Fv"] * acc["v"]).sum(1); mean_v = (acc["Fv"] * acc["v"]).sum(1)
    var_ah = (acc["ah2"] - acc["ah"] ** 2).mean(1); var_av = (acc["av2"] - acc["av"] ** 2).mean(1)
    # the control-variate entropy production (the total energy change per sweep has mean zero)
    sig_np = sig.numpy(); dE_np = dEt.numpy(); lin_np = lin.numpy()
    c = float(np.cov(sig_np, dE_np)[0, 1] / max(np.var(dE_np, ddof=1), 1e-300)); c_l = float(np.cov(lin_np, dE_np)[0, 1] / max(np.var(dE_np, ddof=1), 1e-300))
    sig_cv = sig_np - c * dE_np; lin_cv = lin_np - c_l * dE_np
    se = lambda x: float(np.std(x, ddof=1) / math.sqrt(B))
    return dict(sigma=float(sig_cv.mean()), sigma_se=se(sig_cv), sigma_lin=float(lin_cv.mean()), sigma_lin_se=se(lin_cv), heat=float(dEh.mean()), heat_se=se(dEh.numpy()),
                fluct_h=float(fluct_h.mean()), fluct_v=float(fluct_v.mean()), mean_h=float(mean_h.mean()), mean_v=float(mean_v.mean()),
                var_ah=float(var_ah.mean()), var_av=float(var_av.mean()), flips_h=float(fl_h.mean()), flips_v=float(fl_v.mean()),
                m_v=float(pu.abs().mean() / math.sqrt(chain.n_v)), m_h=float(pv.abs().mean() / math.sqrt(chain.n_h)),
                m_v_rms=float(pu.pow(2).mean().sqrt() / math.sqrt(chain.n_v)), m_h_rms=float(pv.pow(2).mean().sqrt() / math.sqrt(chain.n_h)),
                mean_v_per_node_sq=float((acc["v"] ** 2).mean()), mean_h_per_node_sq=float((acc["h"] ** 2).mean()), n_sweeps=n_sweeps, burn=burn, chains=B)


def static_point(n_v, n_h, w_target, seed, chains=128, sweeps=300, burn=75):
    inst = Q.planted_instance(n_v, n_h, None if w_target == 0.0 else w_target, seed, SIGMA0, BETA, G_LEAK)
    ch = inst["family"]["circuit"]
    gen = torch.Generator().manual_seed(1000 + seed)
    v0 = torch.where(torch.rand(chains, n_v, generator=gen) < 0.5, 1.0, -1.0).double()
    rec = run_chain_fields(ch, v0, sweeps, gen, burn, inst["u1"], inst["v1"])
    rec.update(w_target=w_target, weff=inst["weff"]["circuit"], c=inst["c"], n_v=n_v, n_h=n_h, seed=seed, sv=inst["sv"],
               gain_h=float(ch.gain_h().mean()), gain_v=float(ch.gain_v().mean()), beta_lin_h=float(ch.beta_lin_h().mean()), beta_lin_v=float(ch.beta_lin_v().mean()))
    rec["flips"] = rec["flips_h"] * n_h + rec["flips_v"] * n_v
    rec["per_flip"] = rec["sigma"] / rec["flips"]
    rec["e"] = rec["m_v"] * rec["m_h"]; rec["f"] = (n_v * rec["m_v"] ** 2 + n_h * rec["m_h"] ** 2) / (n_v + n_h)
    return rec


def cmd_static(a):
    """One JSON per (shape, seed): the static scan over w_eff. --shapes as 'nv_nh' tokens."""
    shapes = [tuple(int(x) for x in s.split("_")) for s in a.shapes] if a.shapes else SHAPES
    out_dir = ROOT / "static"; out_dir.mkdir(parents=True, exist_ok=True)
    for (nv, nh) in shapes:
        for seed in a.seeds:
            p = out_dir / f"static_{nv}_{nh}_s{seed}.json"
            if p.exists() and not a.force:
                print("exists", p); continue
            t0 = time.time(); rows = []
            for w in STATIC_W:
                r = static_point(nv, nh, w, seed, chains=a.chains, sweeps=a.sweeps, burn=a.burn)
                rows.append(r)
                print(f"({nv},{nh}) s{seed} w {w:.2f} weff {r['weff']:.3f} m_v {r['m_v']:.3f} m_h {r['m_h']:.3f} sigma_lin {r['sigma_lin']:.4g} heat {r['heat']:.4g} "
                      f"fluct_v {r['fluct_v']:.4g} fluct_h {r['fluct_h']:.4g} mean_v {r['mean_v']:.4g} mean_h {r['mean_h']:.4g} flips {r['flips']:.1f} {time.time() - t0:.0f}s", flush=True)
            jdump(dict(n_v=nv, n_h=nh, seed=seed, rows=rows, seconds=time.time() - t0, written=now()), p)


def static_summary():
    """The check of the derivation's pieces on the static rows: the mean parts' equality, V_L / V0 against 1 - m_O^2, Phi_L / P_L against the formula,
    Q / Q_0 against the full and the linear forms, the flips against 1 - k_f f."""
    out = {}
    for p in sorted((ROOT / "static").glob("static_*.json")):
        d = jload(p); rows = d["rows"]; nv, nh = d["n_v"], d["n_h"]
        r0 = rows[0]
        V0h, V0v = r0["var_ah"], r0["var_av"]; Ph0, Pv0 = r0["fluct_h"], r0["fluct_v"]; Q0 = r0["heat"]; F0 = r0["flips"]
        c0 = 1 - F0 / ((nv + nh) / 2)
        recs = []
        for r in rows:
            mv, mh = r["m_v"], r["m_h"]
            rec = dict(w_target=r["w_target"], weff=r["weff"], m_v=mv, m_h=mh, e=r["e"], f=r["f"], mh_over_mv=mh / mv if mv > 0 else None,
                       mean_parts=dict(mean_v=r["mean_v"], mean_h=r["mean_h"], diff_over_Eord=(r["mean_v"] - r["mean_h"]) / r["mean_v"] if abs(r["mean_v"]) > 1e-12 else None),
                       heat=dict(measured=r["heat"], from_fluct=r["fluct_v"] - r["fluct_h"], from_mean_plus_fluct=(r["fluct_v"] + r["mean_v"]) - (r["fluct_h"] + r["mean_h"])),
                       var=dict(Vh_over_V0=r["var_ah"] / V0h, pred_h=1 - mv ** 2, pred_h_q=1 - r["mean_v_per_node_sq"], Vv_over_V0=r["var_av"] / V0v, pred_v=1 - mh ** 2, pred_v_q=1 - r["mean_h_per_node_sq"],
                                q_v=r["mean_v_per_node_sq"], q_h=r["mean_h_per_node_sq"]),
                       phi=dict(h_over_P=r["fluct_h"] / Ph0, pred_h=float(phi_layer(mh, mv, V0h)), pred_h_measuredV=float(phi_layer_V(mh, r["var_ah"], V0h)),
                                v_over_P=r["fluct_v"] / Pv0, pred_v=float(phi_layer(mv, mh, V0v)), pred_v_measuredV=float(phi_layer_V(mv, r["var_av"], V0v))),
                       Q_over_Q0=dict(measured=r["heat"] / Q0 if Q0 else None, full=float(heat_formula(np.array([[mv]]), np.array([[mh]]), nv, nh, V0v, V0h)[0]) if nv != nh else None,
                                      full_bare_r=float((math.sqrt(nv / nh) * phi_layer(mv, mh, V0v) - phi_layer(mh, mv, V0h)) / (math.sqrt(nv / nh) - 1)) if nv != nh else None,
                                      full_measuredV=float((Pv0 * phi_layer_V(mv, r["var_av"], V0v) - Ph0 * phi_layer_V(mh, r["var_ah"], V0h)) / (Pv0 - Ph0)) if nv != nh else None,
                                      linear=float(heat_linear(np.array([[mv]]), np.array([[mh]]), nv, nh, V0_v=V0v, V0_h=V0h)[0]) if nv != nh else None,
                                      sigma_lin_ratio=r["sigma_lin"] / r0["sigma_lin"] if r0["sigma_lin"] else None, heat_identity_abs=(r["fluct_v"] - r["fluct_h"] - r["heat"]) / Q0 if Q0 else None),
                       flips=dict(ratio=r["flips"] / F0, pred_k1=float(flips_formula(mv, mh, nv, nh, 1.0)[0]), pred_kc=float(flips_formula(mv, mh, nv, nh, 1 / (1 - c0))[0])),
                       per_flip=dict(ratio=r["per_flip"] / r0["per_flip"]))
            recs.append(rec)
        out[p.stem] = dict(n_v=nv, n_h=nh, seed=d["seed"], V0_h=V0h, V0_v=V0v, P_h=Ph0, P_v=Pv0, P_v_over_P_h=Pv0 / Ph0 if Ph0 else None, r_bare=math.sqrt(nv / nh), r_eff=r_eff(nv, nh, V0v, V0h), Q0=Q0,
                           flips0_over_halfN=F0 / ((nv + nh) / 2), c0=c0, rows=recs)
        # the per-file errors
        off = [x for x in recs if x["e"] > 0.02]
        out[p.stem]["errors"] = dict(
            mean_part_max_rel=max([abs(x["mean_parts"]["diff_over_Eord"]) for x in off if x["mean_parts"]["diff_over_Eord"] is not None] or [0.0]),
            var_h_max=max(abs(x["var"]["Vh_over_V0"] - x["var"]["pred_h"]) for x in recs), var_v_max=max(abs(x["var"]["Vv_over_V0"] - x["var"]["pred_v"]) for x in recs),
            phi_h_max=max(abs(x["phi"]["h_over_P"] - x["phi"]["pred_h"]) for x in recs), phi_v_max=max(abs(x["phi"]["v_over_P"] - x["phi"]["pred_v"]) for x in recs),
            var_h_q_max=max(abs(x["var"]["Vh_over_V0"] - x["var"]["pred_h_q"]) for x in recs if x["e"] > 0.1) if any(x["e"] > 0.1 for x in recs) else None,
            var_v_q_max=max(abs(x["var"]["Vv_over_V0"] - x["var"]["pred_v_q"]) for x in recs if x["e"] > 0.1) if any(x["e"] > 0.1 for x in recs) else None,
            phi_h_measuredV_max=max(abs(x["phi"]["h_over_P"] - x["phi"]["pred_h_measuredV"]) for x in recs), phi_v_measuredV_max=max(abs(x["phi"]["v_over_P"] - x["phi"]["pred_v_measuredV"]) for x in recs),
            Q_measuredV_max=max([abs(x["Q_over_Q0"]["measured"] - x["Q_over_Q0"]["full_measuredV"]) for x in recs if x["Q_over_Q0"]["full_measuredV"] is not None] or [float("nan")]),
            Q_full_max_e04=max([abs(x["Q_over_Q0"]["measured"] - x["Q_over_Q0"]["full"]) for x in recs if x["Q_over_Q0"]["full"] is not None and x["e"] <= 0.4] or [float("nan")]),
            Q_full_max_ordered=max([abs(x["Q_over_Q0"]["measured"] - x["Q_over_Q0"]["full"]) for x in recs if x["Q_over_Q0"]["full"] is not None and x["e"] > 0.1] or [float("nan")]),
            Q_full_bare_r_max_ordered=max([abs(x["Q_over_Q0"]["measured"] - x["Q_over_Q0"]["full_bare_r"]) for x in recs if x["Q_over_Q0"]["full_bare_r"] is not None and x["e"] > 0.1] or [float("nan")]),
            Q_linear_max_e04=max([abs(x["Q_over_Q0"]["measured"] - x["Q_over_Q0"]["linear"]) for x in recs if x["Q_over_Q0"]["linear"] is not None and x["e"] <= 0.4] or [float("nan")]),
            flips_k1_max=max(abs(x["flips"]["ratio"] - x["flips"]["pred_k1"]) for x in recs), flips_kc_max=max(abs(x["flips"]["ratio"] - x["flips"]["pred_kc"]) for x in recs),
            heat_identity_abs_max=max(abs(x["Q_over_Q0"]["heat_identity_abs"]) for x in recs if x["Q_over_Q0"]["heat_identity_abs"] is not None) if Q0 else None)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Part 1 c: the landed series against the formula
# ---------------------------------------------------------------------------------------------------------------------
def landed_series():
    d = jload(DISS_ROOT / "series.json")["part3"]
    an = jload(DISS_ROOT / "analysis.json")
    rows = {r["id"] + ("_main" if r["root"].endswith("e4_rkm_noneq") else ""): r for r in an["part3"]["rows"]}
    out = {}
    for k, s in d.items():
        nv = int(k.split("planted")[1].split("_")[0]); nh = int(k.split("nh")[1].split("_")[0])
        S = {kk: (np.array(v, dtype=float) if v is not None else None) for kk, v in s.items()}
        out[k] = dict(n_v=nv, n_h=nh, S=S, row=rows.get(k), main=k.endswith("_main"))
    return out


def v0_of_shape(nv, nh):
    """The paramagnetic link-argument variances per layer at the shape, from the static rows' init point (both seeds averaged) or, when no static row
    exists, from a fresh init chain."""
    files = sorted((ROOT / "static").glob(f"static_{nv}_{nh}_s*.json"))
    if files:
        vh = [jload(p)["rows"][0]["var_ah"] for p in files]; vv = [jload(p)["rows"][0]["var_av"] for p in files]
        return float(np.mean(vv)), float(np.mean(vh)), "static"
    r = static_point(nv, nh, 0.0, 0, chains=64, sweeps=150, burn=50)
    return r["var_av"], r["var_ah"], "fresh"


def landed_row(k, rec, V0v, V0h):
    """The formula on one landed series: the predicted lin / lin(0), flips / flips(0), per flip / init from (m1, m1h, m2, m2h); the scout's k fits on the
    predicted and the recorded series over the same points; rms residuals."""
    S = rec["S"]; nv, nh = rec["n_v"], rec["n_h"]
    mv = np.stack([S["m1"], S["m2"]], -1); mh = np.stack([S["m1h"], S["m2h"]], -1)
    e = (mv * mh).sum(-1); f = (nv * (mv ** 2).sum(-1) + nh * (mh ** 2).sum(-1)) / (nv + nh)
    lin = S["lin"] / S["lin"][0]
    out = dict(id=k, n_v=nv, n_h=nh, ratio=nh / nv, main=rec["main"], n=int(e.size), e_max=float(np.nanmax(e)), f_max=float(np.nanmax(f)), V0_v=V0v, V0_h=V0h)
    if nv != nh:
        chi_w = S["chi1"] - nv * S["m1"] ** 2                          # the within-well variance of u1 . v (the full chi minus the two-well part)
        full = heat_formula(mv, mh, nv, nh, V0v, V0h); linf = heat_linear(mv, mh, nv, nh, V0_v=V0v, V0_h=V0h)
        fullc = heat_formula(mv, mh, nv, nh, V0v, V0h, chi_within_v=chi_w)
        out["lin"] = dict(k_recorded=fit_k(e, lin), k_full=fit_k(e, full), k_full_crit=fit_k(e, fullc), k_linear=fit_k(e, linf), rms_full=float(np.sqrt(np.nanmean((full - lin) ** 2))),
                          rms_full_crit=float(np.sqrt(np.nanmean((fullc - lin) ** 2))), rms_linear=float(np.sqrt(np.nanmean((linf - lin) ** 2))), rms_1m2e=float(np.sqrt(np.nanmean((1 - 2 * e - lin) ** 2))),
                          end=dict(recorded=float(lin[-1]), full=float(full[-1]), full_crit=float(fullc[-1]), linear=float(linf[-1]), one_minus_2e=float(1 - 2 * e[-1])),
                          max_abs_dev_full=float(np.nanmax(np.abs(full - lin))), max_abs_dev_full_crit=float(np.nanmax(np.abs(fullc - lin))), chi_within_max=float(np.nanmax(chi_w)), r_eff=r_eff(nv, nh, V0v, V0h))
        # the residual of the linear form as a function of e (where the law bends)
        for e_cut in (0.15, 0.25, 0.35):
            sel = e <= e_cut
            if sel.sum() > 5:
                out["lin"][f"rms_linear_e{e_cut}"] = float(np.sqrt(np.nanmean((linf[sel] - lin[sel]) ** 2))); out["lin"][f"rms_full_e{e_cut}"] = float(np.sqrt(np.nanmean((full[sel] - lin[sel]) ** 2)))
                out["lin"][f"rms_full_crit_e{e_cut}"] = float(np.sqrt(np.nanmean((fullc[sel] - lin[sel]) ** 2)))
    else:
        out["lin"] = dict(k_recorded=fit_k(e, lin))
    if S.get("flips") is not None:
        fl = S["flips"] / S["flips"][0]; c0 = 1 - S["flips"][0] / ((nv + nh) / 2)
        pk1 = flips_formula(mv, mh, nv, nh, 1.0)[0]; pkc = flips_formula(mv, mh, nv, nh, 1 / (1 - c0))[0]
        out["flips"] = dict(c0=float(c0), k_recorded_on_f=fit_k(f, fl), rms_k1=float(np.sqrt(np.nanmean((pk1 - fl) ** 2))), rms_kc=float(np.sqrt(np.nanmean((pkc - fl) ** 2))),
                            end=dict(recorded=float(fl[-1]), k1=float(pk1[-1]), kc=float(pkc[-1])))
        pf = S["per_flip"] / S["per_flip"][0]
        out["per_flip"] = dict(k_recorded_on_e=fit_k(e, pf))
        if nv != nh:
            pred_pf = full / pk1; pred_pf_c = full / pkc
            out["per_flip"].update(k_full_k1=fit_k(e, pred_pf), k_full_kc=fit_k(e, pred_pf_c), rms_full_k1=float(np.sqrt(np.nanmean((pred_pf - pf) ** 2))),
                                   rms_full_kc=float(np.sqrt(np.nanmean((pred_pf_c - pf) ** 2))), end=dict(recorded=float(pf[-1]), full_k1=float(pred_pf[-1]), full_kc=float(pred_pf_c[-1])))
    # the slaving ratio at the first peak and at the end
    row = rec["row"]; pk = (row or {}).get("first", {}).get("chi_peak_step")
    ip = int(np.searchsorted(S["step"], pk)) if pk else None
    out["slaving"] = dict(pred=slaving_s(nv, nh), at_first_peak=float(S["m1h"][ip] / S["m1"][ip]) if ip is not None and S["m1"][ip] > 0 else None, at_end=float(S["m1h"][-1] / S["m1"][-1]))
    out["_pred"] = dict(e=e.tolist(), f=f.tolist(), lin=lin.tolist(), full=(full.tolist() if nv != nh else None), full_crit=(fullc.tolist() if nv != nh else None), linear=(linf.tolist() if nv != nh else None))
    return out


def cmd_landed(a):
    ser = landed_series(); V0 = {}
    rows = []
    for k, rec in ser.items():
        key = (rec["n_v"], rec["n_h"])
        if key not in V0:
            V0[key] = v0_of_shape(*key)
        rows.append(landed_row(k, rec, V0[key][0], V0[key][1]))
    groups = {}
    for r in rows:
        g = groups.setdefault(f"{r['n_v']}_{r['n_h']}_{'main' if r['main'] else 'task'}", dict(n_v=r["n_v"], n_h=r["n_h"], ratio=r["ratio"], ids=[], main=r["main"]))
        g["ids"].append(r["id"])
    for key, g in groups.items():
        rs = [r for r in rows if r["id"] in g["ids"]]
        off = rs[0]["n_v"] != rs[0]["n_h"]
        g["k_lin_recorded"] = gstats([r["lin"]["k_recorded"]["k"] for r in rs])
        if off:
            g["k_lin_full"] = gstats([r["lin"]["k_full"]["k"] for r in rs]); g["k_lin_full_crit"] = gstats([r["lin"]["k_full_crit"]["k"] for r in rs]); g["k_lin_linear"] = gstats([r["lin"]["k_linear"]["k"] for r in rs])
            g["rms_full"] = gstats([r["lin"]["rms_full"] for r in rs]); g["rms_full_crit"] = gstats([r["lin"]["rms_full_crit"] for r in rs]); g["rms_linear"] = gstats([r["lin"]["rms_linear"] for r in rs]); g["rms_1m2e"] = gstats([r["lin"]["rms_1m2e"] for r in rs])
            g["chi_within_max"] = gstats([r["lin"]["chi_within_max"] for r in rs]); g["r_eff"] = rs[0]["lin"]["r_eff"]; g["r_bare"] = math.sqrt(rs[0]["n_v"] / rs[0]["n_h"])
            g["k_onset_pred_reff"] = (lambda r_, a_v, a_h, s_: ((BETA_SAT * r_ - a_h) + (a_v * r_ - BETA_SAT) * s_ ** 2) / ((r_ - 1) * s_))(g["r_eff"], (2 + rs[0]["V0_v"]) / (2 * (1 + rs[0]["V0_v"])), (2 + rs[0]["V0_h"]) / (2 * (1 + rs[0]["V0_h"])), slaving_s(rs[0]["n_v"], rs[0]["n_h"]))
            g["max_abs_dev_full"] = gstats([r["lin"]["max_abs_dev_full"] for r in rs])
            for e_cut in (0.15, 0.25, 0.35):
                g[f"rms_linear_e{e_cut}"] = gstats([r["lin"].get(f"rms_linear_e{e_cut}") for r in rs]); g[f"rms_full_e{e_cut}"] = gstats([r["lin"].get(f"rms_full_e{e_cut}") for r in rs]); g[f"rms_full_crit_e{e_cut}"] = gstats([r["lin"].get(f"rms_full_crit_e{e_cut}") for r in rs])
            g["k_onset_pred"] = coefficients(rs[0]["n_v"], rs[0]["n_h"])["k_e_onset"]
        if all("flips" in r for r in rs):
            g["flips_k_recorded"] = gstats([r["flips"]["k_recorded_on_f"]["k"] for r in rs]); g["flips_c0"] = gstats([r["flips"]["c0"] for r in rs])
            g["flips_rms_k1"] = gstats([r["flips"]["rms_k1"] for r in rs]); g["flips_rms_kc"] = gstats([r["flips"]["rms_kc"] for r in rs])
            g["pf_k_recorded"] = gstats([r["per_flip"]["k_recorded_on_e"]["k"] for r in rs])
            if off:
                g["pf_k_full_k1"] = gstats([r["per_flip"]["k_full_k1"]["k"] for r in rs]); g["pf_k_full_kc"] = gstats([r["per_flip"]["k_full_kc"]["k"] for r in rs])
                g["pf_rms_full_k1"] = gstats([r["per_flip"]["rms_full_k1"] for r in rs]); g["pf_rms_full_kc"] = gstats([r["per_flip"]["rms_full_kc"] for r in rs])
                g["pf_k_leading_pred"] = coefficients(rs[0]["n_v"], rs[0]["n_h"])["k_e_onset"] - 1.04 * coefficients(rs[0]["n_v"], rs[0]["n_h"])["f_over_e_onset"]
        g["slaving_pred"] = rs[0]["slaving"]["pred"]; g["slaving_at_peak"] = gstats([r["slaving"]["at_first_peak"] for r in rs]); g["slaving_at_end"] = gstats([r["slaving"]["at_end"] for r in rs])
        g["e_max"] = gstats([r["e_max"] for r in rs])
    jdump(dict(V0={f"{k[0]}_{k[1]}": dict(V0_v=v[0], V0_h=v[1], source=v[2]) for k, v in V0.items()}, rows=[{k: v for k, v in r.items() if k != "_pred"} for r in rows], groups=groups,
               series={r["id"]: r["_pred"] for r in rows}, written=now()), ROOT / "landed.json")
    for key, g in groups.items():
        kl = g["k_lin_recorded"]; kf = g.get("k_lin_full"); kfc = g.get("k_lin_full_crit"); pf = g.get("pf_k_recorded"); pff = g.get("pf_k_full_k1")
        print(f"{key:22s} k_lin rec {kl['mean']:.2f} full {(kf or {}).get('mean', float('nan')):.2f} crit {(kfc or {}).get('mean', float('nan')):.2f} onset {g.get('k_onset_pred', float('nan')):.2f} reff {g.get('k_onset_pred_reff', float('nan')):.2f} "
              f"rms full {(g.get('rms_full') or {}).get('mean', float('nan')):.3f} crit {(g.get('rms_full_crit') or {}).get('mean', float('nan')):.3f} lin {(g.get('rms_linear') or {}).get('mean', float('nan')):.3f} | pf rec {(pf or {}).get('mean', float('nan')):.2f} full {(pff or {}).get('mean', float('nan')):.2f} | "
              f"slaving {g['slaving_pred']:.3f} peak {(g['slaving_at_peak'] or {}).get('mean', float('nan')):.3f} end {g['slaving_at_end']['mean']:.3f} | r_eff {g.get('r_eff', float('nan')):.2f} chi_w max {(g.get('chi_within_max') or {}).get('mean', float('nan')):.1f}")


# ---------------------------------------------------------------------------------------------------------------------
# coordination and status
# ---------------------------------------------------------------------------------------------------------------------
def cmd_coord(a):
    doc = dict(agent="clln_edges_rkm_dissip_theory_agent", task=f"clln-edges E4 (task clln-e4-rkm-dissip-theory): {a.note}", proc_pattern="e4_rkm_dissip_theory.py",
               updated=now(), using=dict(cpu_cores=int(a.cores), gpu_procs=0, gpu_note="none (CUDA hidden)"), granted_to_peer=dict(cpu_cores=32 - int(a.cores), gpu_procs=8),
               requests_to_peer=[], marginal_utility="low: small-matrix chains on three lanes")
    jdump(doc, COORD); print("coord", COORD, doc["updated"])


def main(argv=None):
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("declare"); s.add_argument("--force", action="store_true"); s.set_defaults(fn=cmd_declare)
    s = sub.add_parser("amend"); s.add_argument("--note", required=True); s.set_defaults(fn=cmd_amend)
    s = sub.add_parser("enum"); s.add_argument("--force", action="store_true"); s.set_defaults(fn=cmd_enum)
    s = sub.add_parser("static"); s.add_argument("--shapes", nargs="*"); s.add_argument("--seeds", nargs="*", type=int, default=[0, 1]); s.add_argument("--chains", type=int, default=128)
    s.add_argument("--sweeps", type=int, default=300); s.add_argument("--burn", type=int, default=75); s.add_argument("--force", action="store_true"); s.set_defaults(fn=cmd_static)
    s = sub.add_parser("landed"); s.set_defaults(fn=cmd_landed)
    s = sub.add_parser("coord"); s.add_argument("--note", default="running"); s.add_argument("--cores", type=int, default=3); s.set_defaults(fn=cmd_coord)
    try:
        from experiments import e4_rkm_dissip_theory_br as BR          # Part 2 (a separate module)
        BR.add_parsers(sub)
    except ImportError:
        pass
    try:
        from experiments import e4_rkm_dissip_theory_reader as RD      # Part 3 and the analysis
        RD.add_parsers(sub)
    except ImportError:
        pass
    a = ap.parse_args(argv); a.fn(a)


if __name__ == "__main__":
    main()
