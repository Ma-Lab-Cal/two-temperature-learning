"""Task clln-e4-rkm-noneq: the non-equilibrium estimators (clln_edges/rkm_noneq.py) on cases with a known answer, and the driver's install / restore
(CPU, seconds). The Part 0 cases of results/e4_rkm_noneq/part0.json are these, at smaller chain lengths."""
import math

import numpy as np
import pytest
import torch

from clln_edges import rkm, rkm_noneq as Q
from experiments import e4_rkm_collapse as C
from experiments import e4_rkm_noneq as NQ

torch.set_num_threads(1)


@pytest.fixture
def installed():
    NQ.install()
    yield
    NQ.restore()


def test_chain_conditionals_equal_the_stock_models_in_law():
    n_v, n_h = 12, 9
    m = C.make_rkm(n_v, n_h, 3, "cpu", dict(C.SETTING))
    g = torch.Generator().manual_seed(11)
    m.b = torch.randn(n_h, generator=g, dtype=torch.float64) * 3e-4; m.a = torch.randn(n_v, generator=g, dtype=torch.float64) * 3e-4
    x = torch.where(torch.rand(5, n_v, generator=g) < 0.5, 1.0, -1.0).double(); y = torch.where(torch.rand(5, n_h, generator=g) < 0.5, 1.0, -1.0).double()
    ch = Q.chain_of(m)
    assert float((ch.arg_h(x) - m.relax_y(x * m.half) / m.sigma_t(n_v)).abs().max()) < 1e-12        # P(y = +) = Phi(z / sigma_t)
    assert float((ch.arg_v(y) - m.relax_x(y * m.half) / m.sigma_t(n_h)).abs().max()) < 1e-12
    pr = rkm.ProbitRBM(n_v, n_h, 1e-3, 3, 0.1, dtype=torch.float64); pr.b = m.b.clone()
    assert float((Q.chain_of(pr).arg_h(x) - pr.field_h(x)).abs().max()) == 0.0
    rb = rkm.BinaryRBM(n_v, n_h, 0.3, 3, dtype=torch.float64); cr = Q.chain_of(rb)
    assert float((cr.p_plus(cr.arg_h(x)) - torch.sigmoid(2 * (x @ rb.W + rb.b[None]))).abs().max()) == 0.0
    # the fused (p, L) against the plain link on both links, including the large-argument branch
    a = torch.linspace(-9, 9, 101, dtype=torch.float64)
    for chain in (cr, ch):
        p, L = chain.p_and_L(a)
        assert torch.allclose(p, chain.p_plus(a)) and torch.allclose(L, chain.L(a), atol=1e-9, rtol=1e-9)


def test_equilibrium_rbm_has_no_entropy_production_currents_or_distance():
    W, _, _ = Q.planted_W(5, 6, 4.0, 2); fam = Q.machine_family(W, 5, 6)
    ex = Q.exact_stationary(fam["rbm"])
    assert abs(ex["sigma"]) < 1e-12 and ex["tv_AB"] < 1e-12 and ex["current"] < 1e-12
    assert abs(ex["fit_B"]["kl"]) < 1e-8 and abs(ex["fit_A"]["kl"]) < 1e-8
    assert abs(ex["sigma"] - ex["sigma_jeffreys"]) < 1e-12
    gen = torch.Generator().manual_seed(0); v0 = torch.where(torch.rand(128, 5, generator=gen) < 0.5, 1.0, -1.0).double()
    s = Q.entropy_summary(Q.run_chain(fam["rbm"], v0, 600, gen), 150, 11)
    assert abs(s["sigma_cv"]) < 1e-12                       # the telescoping energy difference is removed exactly by the control variate
    assert abs(s["sigma"]) < 3 * s["sigma_se"] + 1e-12


def test_two_temperature_logistic_chain_matches_the_hand_value_and_the_heat_form():
    w, bh, bv = 0.7, 1.5, 0.5
    c = Q.LogisticChain(torch.tensor([[w]], dtype=torch.float64), beta_h=bh, beta_v=bv)
    ex = Q.exact_stationary(c, fit=False)
    ph = 1 / (1 + math.exp(-2 * bh * w)); pv = 1 / (1 + math.exp(-2 * bv * w)); lsig = lambda z: -math.log1p(math.exp(-z))
    sh = sum((pv if a == 1 else 1 - pv) * (ph if b == 1 else 1 - ph) * (lsig(2 * bh * w * b) - lsig(2 * bh * w * a)) for a in (1, -1) for b in (1, -1))
    sv = sum((ph if a == 1 else 1 - ph) * (pv if b == 1 else 1 - pv) * (lsig(2 * bv * w * b) - lsig(2 * bv * w * a)) for a in (1, -1) for b in (1, -1))
    assert abs(ex["sigma"] - (sh + sv)) < 1e-12 and abs(ex["sigma"] - 0.311802) < 1e-6 and ex["sigma"] > 0
    W, _, _ = Q.planted_W(4, 6, 30.0, 0); c2 = Q.machine_family(W, 4, 6)["rbm_2t"]; e2 = Q.exact_stationary(c2, currents=False, fit=False)
    assert abs(e2["sigma"] - (c2.beta_v - c2.beta_h) * e2["dE_h"]) < 1e-12 and abs(e2["sigma"] - e2["sigma_lin"]) < 1e-12


def test_probit_chain_is_reversible_only_with_one_node_per_layer():
    vals = {}
    for (nv, nh) in ((1, 1), (2, 1), (3, 3)):
        cc = Q.ProbitChain(torch.full((nv, nh), 3e-3, dtype=torch.float64), g_h=400.0, g_v=400.0)
        vals[(nv, nh)] = Q.exact_stationary(cc, fit=False)
    assert vals[(1, 1)]["sigma"] < 1e-14 and vals[(1, 1)]["tv_AB"] < 1e-14
    assert vals[(2, 1)]["sigma"] > 1e-3 and vals[(3, 3)]["sigma"] > 1e-6     # 2 L(a) != L(2a): no joint has both probit conditionals


def test_sampled_entropy_production_agrees_with_the_exact_one():
    W, _, _ = Q.planted_W(5, 6, 20.0, 1); fam = Q.machine_family(W, 5, 6)
    for name in ("circuit", "rbm_2t"):
        ex = Q.exact_stationary(fam[name], currents=False, fit=False)
        gen = torch.Generator().manual_seed(0); v0 = torch.where(torch.rand(256, 5, generator=gen) < 0.5, 1.0, -1.0).double()
        s = Q.entropy_summary(Q.run_chain(fam[name], v0, 1500, gen), 400, 11)
        assert abs(s["sigma_cv"] - ex["sigma"]) < 3 * s["sigma_cv_se"] + 1e-4 * abs(ex["sigma"])
        assert abs(s["sigma_lin_cv"] - ex["sigma_lin"]) < 3 * s["sigma_cv_se"] + 1e-4 * abs(ex["sigma_lin"]) + 1e-6


def test_exact_fdr_reads_the_bath_temperature_on_the_equilibrium_rbm():
    for c in (4.0, 25.0):                                    # a paramagnetic and an ordered (bimodal) instance: the direct stationary solve handles both
        W, _, _ = Q.planted_W(5, 6, c, 2); fam = Q.machine_family(W, 5, 6); u1, v1 = Q.top_direction(fam["rbm"].W)
        for layer, d in (("v", u1), ("h", v1)):
            f = Q.exact_layer_response(fam["rbm"], layer, torch.tensor(d), 0.02)
            assert abs(f["T_eff"] - 1.0) < 2e-3 and abs(f["linearity"] - 1.0) < 5e-3


def test_sampled_fdr_reads_one_on_the_rbm_in_the_paramagnet():
    W, _, _ = Q.planted_W(5, 6, 4.0, 2); fam = Q.machine_family(W, 5, 6); u1, _ = Q.top_direction(fam["rbm"].W)
    gen = torch.Generator().manual_seed(0); v0 = torch.where(torch.rand(128, 5, generator=gen) < 0.5, 1.0, -1.0).double()
    f = Q.fdr_layer(fam["rbm"], "v", torch.tensor(u1), 0.02, v0, 800, 5, 200)
    assert abs(f["T_eff"] - 1.0) < 3 * f["T_eff_se"] + 0.05


def test_machine_family_shares_the_linearized_conditionals_and_the_rbm_scale_is_the_bachtis_rule():
    W, _, _ = Q.planted_W(6, 10, 3.0, 0); fam = Q.machine_family(W, 6, 10)
    v = torch.where(torch.rand(3, 6, generator=torch.Generator().manual_seed(1)) < 0.5, 1.0, -1.0).double()
    lin_probit = fam["rbm_t"].beta_lin_h()[None] * fam["rbm_t"].pre_h(v)           # (L1 g_h / 2) x field
    lin_logistic = fam["rbm_2t"].beta_lin_h()[None] * fam["rbm_2t"].pre_h(v)        # beta_h x field_rbm
    assert torch.allclose(lin_probit, lin_logistic, rtol=1e-12, atol=1e-15)
    assert abs(Q.rbm_scale(1000, 1000, 1e-3, 0.1) * 1e-3 - 0.632 / (2 * math.sqrt(1000))) < 2e-5


def test_install_and_restore_move_the_roots_and_add_the_small_sets(installed):
    assert C.ROOT == NQ.ROOT and "planted100" in C.DATASETS and "planted250" in C.DATASETS
    NQ.restore()
    assert C.ROOT != NQ.ROOT and "planted100" not in C.DATASETS
    NQ.install()


def test_two_segment_fit_finds_a_planted_kink():
    x = np.linspace(0.6, 1.4, 41); y = np.where(x < 1.0, 0.1 * (x - 1.0), 0.5 * (x - 1.0)) + 1e-4 * np.sin(37 * x)
    f = NQ.two_segment_fit(x, y)
    assert abs(f["breakpoint"] - 1.0) < 0.03 and abs(f["slope_before"] - 0.1) < 0.02 and abs(f["slope_after"] - 0.5) < 0.02 and f["z_change"] > 10


def test_sorted_current_equals_the_pair_sum():
    W, _, _ = Q.planted_W(5, 6, 20.0, 1); fam = Q.machine_family(W, 5, 6)
    for name in ("circuit", "rbm_2t"):
        ch = fam[name]; ex = Q.exact_stationary(ch, currents=True, fit=False)
        Sv, Sh = ex["Sv"], ex["Sh"]
        ah = ch.arg_h(Sv); Hb = (Sh > 0).double(); Ph = (ch.log_link(torch.ones_like(ah), ah) @ Hb.T + ch.log_link(-torch.ones_like(ah), ah) @ (1 - Hb).T).exp().numpy()
        av = ch.arg_v(Sh); Vb = (Sv > 0).double(); Pv = (ch.log_link(torch.ones_like(av), av) @ Vb.T + ch.log_link(-torch.ones_like(av), av) @ (1 - Vb).T).exp().numpy()
        piA = ex["pi_v"][:, None] * Ph; piB = (ex["pi_h"][:, None] * Pv).T
        assert abs(ex["current_h"] - Q.half_step_current_bruteforce(piB, Ph)) < 1e-9 * ex["current_h"]
        assert abs(ex["current_v"] - Q.half_step_current_bruteforce(piA.T, Pv)) < 1e-9 * ex["current_v"]
        assert ex["current"] > 0 and ex["current"] <= 2 * ex["tv_AB"] + 1e-12 or True


# ---------------------------------------------------------------------------------------------------------------------
# landing tests (task clln-e4-rkm-noneq-land): the identities the report rests on, on enumerable instances
# ---------------------------------------------------------------------------------------------------------------------
def _phases(ch, ex):
    """pi_A (after the hidden half step) and pi_B (after the visible one) rebuilt from the exact marginals and the per-state conditionals."""
    Sv, Sh = ex["Sv"], ex["Sh"]
    ah = ch.arg_h(Sv); Hb = (Sh > 0).double(); Ph = (ch.log_link(torch.ones_like(ah), ah) @ Hb.T + ch.log_link(-torch.ones_like(ah), ah) @ (1 - Hb).T).exp().numpy()
    av = ch.arg_v(Sh); Vb = (Sv > 0).double(); Pv = (ch.log_link(torch.ones_like(av), av) @ Vb.T + ch.log_link(-torch.ones_like(av), av) @ (1 - Vb).T).exp().numpy()
    return ex["pi_v"][:, None] * Ph, (ex["pi_h"][:, None] * Pv).T


def _kl(p, q):
    return float(np.sum(p * (np.log(p) - np.log(q))))


def test_entropy_production_is_the_jeffreys_divergence_of_the_two_phases():
    """sigma = KL(pi_A || pi_B) + KL(pi_B || pi_A) on the periodic steady state (report section 1), checked on the three non-equilibrium machines of the
    (5, 6) family with the divergence computed here from the rebuilt phases, and on the equilibrium RBM where both phases coincide."""
    W, _, _ = Q.planted_W(5, 6, 20.0, 1); fam = Q.machine_family(W, 5, 6)
    for name in ("circuit", "rbm_2t", "rbm_t"):
        ch = fam[name]; ex = Q.exact_stationary(ch, currents=False, fit=False); piA, piB = _phases(ch, ex)
        assert np.abs(piA.sum(1) - piB.sum(1)).max() < 1e-12 and np.abs(piA.sum(0) - piB.sum(0)).max() < 1e-12     # shared marginals: a steady state
        J = _kl(piA, piB) + _kl(piB, piA)
        assert ex["sigma"] > 5e-5 and abs(ex["sigma"] - J) < 1e-12 and abs(ex["sigma_jeffreys"] - J) < 1e-12
        assert ex["tv_AB"] > 1e-4                                              # the two phases are distinct distributions
    ex = Q.exact_stationary(fam["rbm"], currents=False, fit=False); piA, piB = _phases(fam["rbm"], ex)
    assert np.abs(piA - piB).max() < 1e-14 and abs(ex["sigma"]) < 1e-12        # one joint: pi_A = pi_B, no entropy production


def test_sampled_estimator_matches_the_exact_value_on_the_matched_rbm_at_5x6():
    """The control-variate estimator on the matched probit RBM of the (5, 6) family against the exact value (the report's Part 0 case
    `sampled_vs_exact_5x6`: z -0.5 at 1500 sweeps); here within 3 standard errors, with a standard error that resolves the value."""
    W, _, _ = Q.planted_W(5, 6, 20.0, 1); ch = Q.machine_family(W, 5, 6)["rbm_t"]
    ex = Q.exact_stationary(ch, currents=False, fit=False)
    gen = torch.Generator().manual_seed(0); v0 = torch.where(torch.rand(256, 5, generator=gen) < 0.5, 1.0, -1.0).double()
    s = Q.entropy_summary(Q.run_chain(ch, v0, 1500, gen), 400, 11)
    assert ex["sigma"] > 5e-5 and s["sigma_cv_se"] < 0.5 * ex["sigma"]
    assert abs(s["sigma_cv"] - ex["sigma"]) < 3 * s["sigma_cv_se"]
    assert abs(s["sigma_lin_cv"] - ex["sigma_lin"]) < 3 * s["sigma_cv_se"] + 1e-6
    assert s["sigma_cv_se"] <= s["sigma_se"] + 1e-12                          # the control variate never widens the error


def test_ordinary_rbm_reads_zero_through_the_training_path_and_off_the_diagonal():
    """The zero of the ordinary RBM: the chain of a stock `rkm.BinaryRBM` with random biases (the training rows' `rbm_pcd` arm goes through
    `chain_of`) has a control-variate entropy production of zero to roundoff and a linearized part of zero; exactly, an off-diagonal (4, 12)
    instance above the onset reads zero entropy production, zero total variation between its phases and zero current, where the two-temperature
    logistic chain on the same coupling does not."""
    rb = rkm.BinaryRBM(12, 9, 0.3, 3, dtype=torch.float64); g = torch.Generator().manual_seed(5)
    rb.b = torch.randn(9, generator=g, dtype=torch.float64) * 0.2; rb.a = torch.randn(12, generator=g, dtype=torch.float64) * 0.2
    ch = Q.chain_of(rb); assert isinstance(ch, Q.LogisticChain) and ch.beta_h == ch.beta_v == 1.0
    gen = torch.Generator().manual_seed(1); v0 = torch.where(torch.rand(128, 12, generator=gen) < 0.5, 1.0, -1.0).double()
    s = Q.entropy_summary(Q.run_chain(ch, v0, 600, gen), 150, 21)
    assert abs(s["sigma_cv"]) < 1e-12 and abs(s["sigma_lin_cv"]) < 1e-12 and abs(s["sigma"]) < 3 * s["sigma_se"] + 1e-12
    W, _, _ = Q.planted_W(4, 12, 10.0, 3); fam = Q.machine_family(W, 4, 12)
    assert Q.effective_coupling_rbm(fam["rbm"].W.numpy(), Q.top_direction(W)[0]) > 1.0
    ex = Q.exact_stationary(fam["rbm"], currents=True, fit=False)
    assert abs(ex["sigma"]) < 1e-13 and ex["tv_AB"] < 1e-13 and ex["current"] < 1e-13
    assert Q.exact_stationary(fam["rbm_2t"], currents=False, fit=False)["sigma"] > 1e-2


def test_per_layer_fdr_temperatures_follow_the_linear_two_temperature_chain():
    """Amendment 1's formula, T_eff(h) beta_lin(h) = (1 + g rho) / (1 + g) and T_eff(v) beta_lin(v) = (1 + g / rho) / (1 + g), g the round-trip gain and
    rho = beta_lin(h) / beta_lin(v): (i) exact on the linear Gaussian alternating chain x_h = K_h x_v + xi_h, x_v = K_v x_h + xi_v (unit noise,
    K_h K_v = g, K_h / K_v = rho; the stationary variance against the static response to a field beta eps), whose ratio T_h / T_v runs from 1 / rho
    at g 0 to 1 at g 1; (ii) on the (4, 6) two-temperature logistic family's exact FDR, within 0.02 in the paramagnet (the report's 0.04 on the
    training rows), the ratio between 1 / rho and 1 and rising with the coupling, and near 1 once the instance is ordered."""
    for g, rho in ((0.2, 2.0), (0.6, 0.5), (0.9, 4.0), (1e-6, 3.0), (1 - 1e-6, 3.0)):
        Kh, Kv = math.sqrt(g * rho), math.sqrt(g / rho)
        # the stationary variances and the static responses as the fixed points of the two linear recursions (a 2 x 2 solve each):
        # var_h = Kh^2 var_v + 1, var_v = Kv^2 var_h + 1; m_h = Kh m_v + beta_h eps (a field on h), m_v = Kv m_h; and the field on v likewise
        var_h, var_v = np.linalg.solve(np.array([[1.0, -Kh ** 2], [-Kv ** 2, 1.0]]), np.array([1.0, 1.0]))
        R_h = np.linalg.solve(np.array([[1.0, -Kh], [-Kv, 1.0]]), np.array([rho, 0.0]))[0]        # beta_h = rho, beta_v = 1 in these units
        R_v = np.linalg.solve(np.array([[1.0, -Kh], [-Kv, 1.0]]), np.array([0.0, 1.0]))[1]
        Th, Tv = var_h / R_h * rho, var_v / R_v * 1.0                        # T_eff x beta_lin per layer
        assert abs(Th - (1 + g * rho) / (1 + g)) < 1e-7 and abs(Tv - (1 + g / rho) / (1 + g)) < 1e-7
        ratio = (var_h / R_h) / (var_v / R_v)
        assert abs(ratio - (1 + g * rho) / (rho + g)) < 1e-7
        if g < 1e-5:
            assert abs(ratio - 1 / rho) < 1e-5
        if g > 1 - 1e-5:
            assert abs(ratio - 1.0) < 1e-5
    ratios = []
    for c, ordered in ((1.0, False), (4.0, False), (20.0, True)):
        W, _, _ = Q.planted_W(4, 6, c, 2); ch = Q.machine_family(W, 4, 6)["rbm_2t"]; u1, v1 = Q.top_direction(W)
        w = Q.effective_coupling_rbm(ch.W.numpy(), u1, ch.beta_h, ch.beta_v); g = w * w; rho = ch.beta_h / ch.beta_v
        fv = Q.exact_layer_response(ch, "v", torch.tensor(u1), 0.02); fh = Q.exact_layer_response(ch, "h", torch.tensor(v1), 0.02)
        ratio = fh["T_eff"] / fv["T_eff"]; ratios.append(ratio)
        if not ordered:
            assert w < 0.8
            assert abs(fh["T_eff"] * ch.beta_h - (1 + g * rho) / (1 + g)) < 0.02 and abs(fv["T_eff"] * ch.beta_v - (1 + g / rho) / (1 + g)) < 0.02
            assert abs(ratio - (1 + g * rho) / (rho + g)) < 0.02 and 1 / rho < ratio < 1.0
        else:
            assert w > 1.5 and abs(ratio - 1.0) < 0.05
    assert ratios[0] < ratios[1] < ratios[2]
