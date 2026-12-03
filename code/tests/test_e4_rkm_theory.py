"""Task clln-e4-rkm-theory (the two-temperature theory scout, `docs/E4_PHASE.md` Part R), the landing's tests: the per-layer betas of
`clln_edges/rkm.py` (defaults bit for bit, the two-temperature forms), the two-temperature fixed-point solver against its closed forms and the
tracked predictions file, the Kolmogorov cycle affinity on the 3 + 3 enumeration reproducing `derivation_check.json`, and the per-layer
susceptibility formula against the matrix-exact Lyapunov chain and a direct simulation of the linear alternating chain. CPU, seconds."""
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from clln_edges import rkm
from experiments import e4_rkm_theory as T

RES = Path(__file__).resolve().parents[1] / "results" / "e4_rkm_theory"


# ----- the per-layer betas in rkm.py --------------------------------------------------------------------------------------------------------

def test_beta_of_defaults_to_beta_paper_and_reads_the_per_layer_betas():
    cfg = rkm.RKMConfig(n_v=6, n_h=3, form="binarized", sigma0=1e-3, seed=1)
    m = rkm.TwinRKM(cfg, rkm.LinearLaw())
    assert m.beta_of("h") == m.beta_of("v") == m.beta_of(None, 6) == m.beta_of(None, 3) == cfg.beta_paper
    assert m.sigma_t(6, "h") == pytest.approx(0.5 * cfg.v0 / math.sqrt(cfg.beta_paper * 6))      # the paper's eq. 14 / 16, bit for bit
    cfg2 = rkm.RKMConfig(n_v=6, n_h=3, form="binarized", sigma0=1e-3, seed=1, beta_h=0.2, beta_v=0.05)
    m2 = rkm.TwinRKM(cfg2, rkm.LinearLaw())
    assert m2.beta_of("h") == 0.2 and m2.beta_of("v") == 0.05
    assert m2.beta_of(None, 6) == 0.2 and m2.beta_of(None, 3) == 0.05          # inferred from the OTHER layer's size when the sizes differ
    assert m2.sigma_t(6, "h") == pytest.approx(0.5 * cfg.v0 / math.sqrt(0.2 * 6)) and m2.sigma_t(3, "v") == pytest.approx(0.5 * cfg.v0 / math.sqrt(0.05 * 3))
    # the comparator at the default betas is the paper's: the same stream, the same thresholds
    z = torch.randn(4, 3, dtype=torch.float64) * 1e-3
    g1 = torch.Generator().manual_seed(7); g2 = torch.Generator().manual_seed(7)
    sig = 0.5 * cfg.v0 / math.sqrt(cfg.beta_paper * 6)
    t = sig * torch.randn(z.shape, generator=g2, dtype=torch.float64)
    ref = torch.where(z - t >= 0, 0.5 * cfg.v0, -0.5 * cfg.v0) * torch.ones_like(z)
    assert torch.equal(m.binarize(z, 6, g1, None, "h"), ref)


def test_probit_rbm_set_betas_keeps_the_matched_rbm_at_equal_betas_and_scales_the_gains():
    P = rkm.ProbitRBM(6, 3, 1e-3, seed=0, beta=0.1)
    Q = rkm.ProbitRBM(6, 3, 1e-3, seed=0, beta=0.1, beta_h=0.1, beta_v=0.1)
    assert torch.equal(P.W, Q.W) and P.g_h == Q.g_h and P.g_v == Q.g_v and P.sigma_h == Q.sigma_h and P.sigma_v == Q.sigma_v
    x = (torch.rand(5, 6) < 0.5).to(P.W.dtype) * 2 - 1
    fh = P.field_h(x).clone(); fv = P.field_v((torch.rand(5, 3) < 0.5).to(P.W.dtype) * 2 - 1).clone()
    Q.set_betas(0.2, 0.05)
    assert torch.equal(P.W, Q.W)                                                     # the couplings are untouched
    assert Q.g_h == pytest.approx(P.g_h * math.sqrt(2.0)) and Q.g_v == pytest.approx(P.g_v * math.sqrt(0.5))
    assert torch.allclose(Q.field_h(x), fh * math.sqrt(2.0))
    assert Q.sigma_h == pytest.approx(1 / math.sqrt(0.2 * 6)) and Q.sigma_v == pytest.approx(1 / math.sqrt(0.05 * 3))
    assert fv.shape == (5, 6)


# ----- the two-temperature fixed point --------------------------------------------------------------------------------------------------------

def test_fixed_point_solver_against_the_closed_forms_without_the_bulk():
    # rho 1: the two layers order equally and m solves m = erf((sqrt pi / 2) K m)
    L = T.probit_layer(1.3, 0.0)
    mv, mh, g = T.ordered_fixed_point(L, L)
    assert g == pytest.approx(1.69) and mh == pytest.approx(mv, abs=1e-12) and 0 < mv < 1
    assert mv == pytest.approx(math.erf(0.5 * math.sqrt(math.pi) * 1.3 * mv), abs=1e-9)
    # below the onset the paramagnet is the fixed point
    assert T.ordered_fixed_point(T.probit_layer(0.9, 0.0), T.probit_layer(0.9, 0.0))[:2] == (0.0, 0.0)
    # rho 2 just above the onset: m_h / m_v -> K_h = sqrt(g rho) and the amplitude follows the composed cubic map m' = g m - (pi / 12) g (K_h^2 + g^2) m^3
    g0, rho = 1.02, 2.0
    Kh, Kv = math.sqrt(g0 * rho), math.sqrt(g0 / rho)
    mv, mh, g = T.ordered_fixed_point(T.probit_layer(Kh, 0.0), T.probit_layer(Kv, 0.0))
    assert g == pytest.approx(g0)
    assert mh / mv == pytest.approx(Kh, rel=0.02)
    assert mv ** 2 == pytest.approx((g0 - 1) / ((math.pi / 12) * g0 * (Kh * Kh + g0 * g0)), rel=0.05)
    # the ratio is a property of rho and g alone, not of the sizes: the same layers at any (n_v, n_h) give the same fixed point
    assert T.ordered_fixed_point(T.probit_layer(Kh, 0.0), T.probit_layer(Kv, 0.0)) == (mv, mh, g)


def test_predict_row_reproduces_the_tracked_predictions_file():
    P = json.loads((RES / "predictions.json").read_text())
    rows = [r for r in P["rows"] if r["machine"] == "probit" and (r["n_v"], r["n_h"]) == (500, 125) and r["split"] == "s1"]
    assert len(rows) == 6
    for r in rows:
        p = T.predict_row("probit", 500, 125, r["g_target"], beta_h=r["beta_h"], beta_v=r["beta_v"])
        assert p["rho"] == pytest.approx(2.0, abs=1e-9) and p["g"] == pytest.approx(r["g_target"], abs=1e-9)
        for k in ("lam", "K_h", "K_v", "m_v", "m_h", "ratio_m", "para_chi_v", "para_chi_h", "para_ratio", "cascade_g2_threshold", "onset_weff2_bare"):
            a, b = p.get(k, float("nan")), r.get(k, float("nan"))
            if isinstance(b, float) and (math.isnan(b) or math.isinf(b)):
                assert (math.isnan(a) and math.isnan(b)) or a == b
            else:
                assert a == pytest.approx(b, rel=1e-6), k
    ordered = {r["g_target"]: r["ratio_m"] for r in rows if r["g_target"] > 1}
    assert [round(ordered[g], 3) for g in (1.2, 1.5, 2.0)] == [1.370, 1.313, 1.237]                # the report's rank-one prediction at rho 2
    assert P["onset"]["probit_nobulk_s1"]["weff2_bare"] == 1.0 and P["onset"]["probit_s1"]["weff2_bare"] == pytest.approx(1 + math.pi * 0.1 / 2)


def test_layer_susceptibility_ratio_limits():
    # size-driven (rho^2 = N_v / N_h, no bulk): chi_h / chi_v = (1 + g / rho) / (1 + g rho), 1 / rho at the onset
    rho, n_h = 2.0, 50
    n_v = int(rho * rho * n_h)
    for g in (0.3, 0.6, 0.999):
        Lh, Lv = T.probit_layer(math.sqrt(g * rho), 0.0), T.probit_layer(math.sqrt(g / rho), 0.0)
        s = T.para_susceptibilities(Lh, Lv, n_v, n_h)
        assert s["ratio"] == pytest.approx((1 + g / rho) / (1 + g * rho), rel=1e-9)
    assert s["ratio"] == pytest.approx(1 / rho, abs=2e-3)
    # temperature-driven at equal sizes: the ratio is (1 + g rho) / (1 + g / rho), rho at the onset
    for g in (0.3, 0.999):
        Lh, Lv = T.probit_layer(math.sqrt(g * rho), 0.0), T.probit_layer(math.sqrt(g / rho), 0.0)
        s = T.para_susceptibilities(Lh, Lv, 250, 250)
        assert s["ratio"] == pytest.approx((1 + g * rho) / (1 + g / rho), rel=1e-9)
    assert s["ratio"] == pytest.approx(rho, abs=4e-3)
    # the one-temperature form (K_h = K_v, equal sizes) keeps the two layers equal at every g
    for g in (0.3, 0.9):
        L = T.probit_layer(math.sqrt(g), 0.0)
        assert T.para_susceptibilities(L, L, 250, 250)["ratio"] == pytest.approx(1.0)
    assert math.isinf(T.para_susceptibilities(T.probit_layer(1.1, 0.0), T.probit_layer(1.0, 0.0), 10, 10)["chi_v"])


# ----- the exact detailed-balance check on 3 + 3 ----------------------------------------------------------------------------------------------

def test_kolmogorov_affinity_on_the_three_plus_three_enumeration_reproduces_derivation_check(tmp_path, monkeypatch, capsys):
    rec = json.loads((RES / "derivation_check.json").read_text())
    monkeypatch.setattr(T, "ROOT", tmp_path)
    T.cmd_derive(None)
    capsys.readouterr()
    got = json.loads((tmp_path / "derivation_check.json").read_text())
    for name in ("logistic_equal", "logistic_unequal", "probit_equal", "probit_unequal"):
        assert got[name]["beta_h"] == rec[name]["beta_h"] and got[name]["beta_v"] == rec[name]["beta_v"]
        if name == "logistic_equal":
            assert got[name]["max_cycle_affinity"] < 1e-12 and abs(got[name]["entropy_production"]) < 1e-12 and rec[name]["max_cycle_affinity"] < 1e-12
        else:
            assert got[name]["max_cycle_affinity"] == pytest.approx(rec[name]["max_cycle_affinity"], rel=1e-9)
            assert got[name]["entropy_production"] == pytest.approx(rec[name]["entropy_production"], rel=1e-9)
        assert np.allclose(got[name]["pi"], rec[name]["pi"], atol=1e-12)
    assert got["logistic_equal_rbm_marginal_balance"] < 1e-14 and rec["logistic_equal_rbm_marginal_balance"] < 1e-14
    # the recorded values the report quotes: 1.54 and 0.021 at unequal betas, 0.69 and 1e-3 for the probit at equal gains, 2.94 and 0.043 unequal
    assert round(rec["logistic_unequal"]["max_cycle_affinity"], 2) == 1.54 and round(rec["logistic_unequal"]["entropy_production"], 3) == 0.021
    assert round(rec["probit_equal"]["max_cycle_affinity"], 2) == 0.69 and 5e-4 < rec["probit_equal"]["entropy_production"] < 2e-3
    assert round(rec["probit_unequal"]["max_cycle_affinity"], 2) == 2.94 and round(rec["probit_unequal"]["entropy_production"], 3) == 0.043


def test_two_step_kernel_is_stochastic_and_the_affinity_is_zero_for_a_reversible_chain():
    rng = np.random.default_rng(11); W = rng.standard_normal((3, 3)) * 0.8
    Tk, Ph, Pv = T.exact_two_step_kernel(W, 0.6, 0.6, "logistic")
    assert Tk.shape == (8, 8) and np.allclose(Tk.sum(1), 1) and np.allclose(Ph.sum(1), 1) and np.allclose(Pv.sum(1), 1)
    k = T.kolmogorov_affinity(Tk)
    pi = np.array(k["pi"])
    assert np.allclose(pi @ Tk, pi, atol=1e-12) and k["max_cycle_affinity"] < 1e-12          # the RBM's block Gibbs sampler is reversible
    # the same couplings at unequal betas and the probit link at equal gains are not
    assert T.kolmogorov_affinity(T.exact_two_step_kernel(W, 1.0, 0.36, "logistic")[0])["max_cycle_affinity"] > 0.1
    assert T.kolmogorov_affinity(T.exact_two_step_kernel(W, 1.0, 1.0, "probit", 1.0, 1.0)[0])["max_cycle_affinity"] > 0.1
    # a doubly stochastic symmetric kernel is reversible with the uniform stationary law
    D = np.full((4, 4), 0.25)
    assert T.kolmogorov_affinity(D)["max_cycle_affinity"] < 1e-14


# ----- the per-layer susceptibilities against the matrix-exact chain and a direct simulation ----------------------------------------------------

def _rank_one_chain(n_v, n_h, Kh, Kv, seed=0):
    rng = np.random.default_rng(seed)
    xi = rng.choice([-1.0, 1.0], n_v); eta = rng.choice([-1.0, 1.0], n_h)
    J = Kh * np.outer(xi, eta) / n_v           # tau = J^T s + n_h = K_h m_v eta + n_h
    Jp = Kv * np.outer(xi, eta) / n_h          # s' = Jp tau + n_v = K_v m_h xi + n_v
    return xi, eta, J, Jp


def test_linear_chain_lyapunov_solution_equals_the_closed_form_on_a_rank_one_coupling():
    n_v, n_h, Kh, Kv, qh, qv = 40, 10, 1.2, 0.6, 0.1, 0.05
    xi, eta, J, Jp = _rank_one_chain(n_v, n_h, Kh, Kv)
    out = T.linear_chain(J, Jp, qh, qv, xi / math.sqrt(n_v), eta / math.sqrt(n_h))
    ref = T.para_susceptibilities(dict(K=Kh, q=qh), dict(K=Kv, q=qv), n_v, n_h)
    assert out["g_top"] == pytest.approx(Kh * Kv, abs=1e-12) and out["u_top_overlap"] == pytest.approx(1.0, abs=1e-9)
    assert out["chi_v"] == pytest.approx(ref["chi_v"], rel=1e-9) and out["chi_h"] == pytest.approx(ref["chi_h"], rel=1e-9)
    assert out["ratio"] == pytest.approx((1 - qh + Kh * Kh * (1 - qv) * n_h / n_v) / (1 - qv + Kv * Kv * (1 - qh) * n_v / n_h), rel=1e-9)


def test_susceptibility_formula_against_a_direct_simulation_of_the_linear_alternating_chain():
    n_v, n_h, Kh, Kv, qh, qv = 40, 10, 1.2, 0.6, 0.1, 0.05
    xi, eta, J, Jp = _rank_one_chain(n_v, n_h, Kh, Kv)
    ref = T.para_susceptibilities(dict(K=Kh, q=qh), dict(K=Kv, q=qv), n_v, n_h)
    rng = np.random.default_rng(5); B, burn, keep = 4000, 200, 400
    s = rng.standard_normal((B, n_v)); mv, mh = [], []
    for t in range(burn + keep):
        tau = s @ J + math.sqrt(1 - qh) * rng.standard_normal((B, n_h))
        s = tau @ Jp.T + math.sqrt(1 - qv) * rng.standard_normal((B, n_v))
        if t >= burn:
            mh.append(tau @ eta / n_h); mv.append(s @ xi / n_v)
    mv = np.concatenate(mv); mh = np.concatenate(mh)
    chi_v = n_v * mv.var(); chi_h = n_h * mh.var()
    assert chi_v == pytest.approx(ref["chi_v"], rel=0.03) and chi_h == pytest.approx(ref["chi_h"], rel=0.03)
    assert chi_h / chi_v == pytest.approx(ref["ratio"], rel=0.03)
    assert ref["ratio"] < 1                                                      # rho 2, the size-driven case: the colder hidden layer fluctuates less
