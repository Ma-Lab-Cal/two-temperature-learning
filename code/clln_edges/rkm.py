"""The Restricted Kirchhoff Machine (task clln-e4-rkm, RESEARCH_PLAN.md effort 4 Q4 / E-F).

The circuit (Guzman, Ciarella and Liu, arXiv 2509.15842, read in full on 2026-10-23): a bipartite twin network of N_v visible
and N_h hidden "spins", every spin encoded by a COMPLEMENTARY node pair (V+, V-) with V- = v0 - V+ (the paper's rails are +1 and
-1; here the levels are 0 and v0 so every node sits inside [0, v0] and a grounded body stays reverse-biased), a coupling (i, j)
realized by two identical conductances: a positive coupling joins (V_i+, h_j+) and (V_i-, h_j-), a negative one (V_i+, h_j-) and
(V_i-, h_j+) (the paper's k+ and k- branches, selected by a comparator on the sign of the gate voltage G_ij; W_ij = 2(k+ - k-)).
With the centered spin voltages x_i = V_i+ - v0/2 and y_j = h_j+ - v0/2 the two twin edges of coupling (i, j) carry OPPOSITE drops
+-d_ij with d_ij = x_i - s_ij y_j (s_ij the sign), so a pair's energy is the SYMMETRIZED co-content of the device,
    E_ij = calF(d_ij; theta_ij) + calF(-d_ij; theta_ij),
which for the linear resistor is |w_ij| (x_i - s_ij y_j)^2 = |w_ij| (x_i^2 + y_j^2) - 2 w_ij x_i y_j: the RBM's bilinear energy
(the paper's P^NC) plus the circuit's convex part |w| (x^2 + y^2) (the paper's P^C). Biases are pairs of edges to the rails
(a rail is a spin fixed at +v0/2) and a leak g_l from every node to ground (even in x after the twin sum).

Two forms of the free phase are built on the same circuit:
  thermal (T, the brief's construction): every free node carries a noise source, the complement ties V- = v0 - V+ are ideal, and
    the node voltages sample p(x, y) = exp(-E / T) / Z, E the co-content of the twin network (the dissipated power is 2 calF for the
    linear edge), T the declared effective temperature in watts. The conditionals factorize over the nodes of one layer (the
    graph is bipartite), so the sampler is block Gibbs with EXACT one-dimensional conditionals on a voltage grid (closed form for
    the linear law); a Langevin chain on the KCL drift (`langevin`) checks that the circuit's own noisy dynamics sample the same law.
  binarized (P, the paper's construction as written): the free layer relaxes deterministically to its KCL solution (the minimum
    of the one-dimensional energies), every node is compared with a Gaussian random threshold t ~ N(0, sigma_t^2),
    sigma_t^2 = (v0/2)^2 / (beta N_layer) (the paper's noise model, eq. 14 and 16), and the pair is re-set to the binary levels.

Rules. The local rule of the brief: every conducting knob moves by the contrast of its own squared drop between the data-clamped
and the free phase, delta w_ij = -gamma s_ij [ <d_ij^2>_data - <d_ij^2>_free ] (the programme's squared-drop rule on the device's
own drop; for the linear law s d^2 = dE/dw exactly, so the rule IS the maximum-likelihood gradient when the free statistics are
exact; on binarized states (x - s y)^2 = v0^2/2 - 2 s x y, so it is the paper's product rule eq. 17 up to the factor 2). The exact
gradient: delta w = -eta [ <dE/dw>_data - <dE/dw>_free ] with dE/dw = s (dcalF/dtheta)(+-d) dtheta/d|w| from the law's table and the
free expectations exact (linear law: the Gaussian's covariance) or from long chains (nonlinear laws). The RBM control
(`BinaryRBM`): +-1 spins, E = -x W y - a x - b y, exact gradient by enumeration of the 2^N_v visible states.

Edge laws (`LinearLaw`, `TableLaw`): drop-only laws I(d; theta) tabulated on a (drop, knob) grid with the co-content and its knob
derivative; the nMOS is the ALD1106 Level-1 channel (clln_edges.cells.mos_lvl1.mos1_channel) with the gate referenced to the
source terminal (gate = source + theta) and the body effect switched off (gamma 0; a body on a network node forward-biases the
parasitic junction in reverse and a grounded body makes the law non-reciprocal, and a Gibbs measure needs a reciprocal network)
plus the card's series resistances; the Schottky chain is the OnSemi 1N5817 card (spice_specs.DIODE_CARDS) in series with that
channel (the programme's cell A family with the gate referenced to b). The coupling coordinate of a nonlinear edge is the device's
triode small-signal conductance w = s beta_lin (theta - vto) in siemens (the paper's ideal transistor k = |G|), so every edge's
coupling matrix W is in siemens and the SVD analysis reads the same quantity on every law.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from clln_edges.cells.diode_nmos import diode_junction
from clln_edges.cells.mos_lvl1 import mos1_channel
from clln_edges.cells.spice_specs import DIODE_CARDS, NMOS_LVL1, VT_27C

Tensor = torch.Tensor
V0 = 1.0                                   # the high rail, V; node levels 0 and v0, spin amplitude v0/2
BETA_LIN = NMOS_LVL1["kp"] * NMOS_LVL1["w"] / NMOS_LVL1["l"]   # S/V, the Level-1 triode conductance per volt of overdrive
VTO = NMOS_LVL1["vto"]


# ---------------------------------------------------------------------------------------------------------------------
# edge laws
# ---------------------------------------------------------------------------------------------------------------------
class LinearLaw:
    """The linear resistor: I = g d, calF = g d^2 / 2, the knob is the conductance itself (theta = |w| in S)."""
    name = "linear"
    tabulated = False

    def theta_of(self, w_abs: Tensor) -> Tensor:
        return w_abs

    def pair_energy(self, d: Tensor, w_abs: Tensor) -> Tensor:
        return w_abs * d * d

    def pair_dE_dw(self, d: Tensor, w_abs: Tensor) -> Tensor:
        return d * d

    def pair_force(self, d: Tensor, w_abs: Tensor) -> Tensor:
        """dE_pair/dd = I(d) - I(-d)."""
        return 2.0 * w_abs * d


class TableLaw:
    """A drop-only device law tabulated on a (drop, knob) grid: I(d, theta), calF(d, theta) = int_0^d I, dcalF/dtheta.
    `kind` "nmos" (the reciprocal Level-1 channel, see the module docstring) or "schottky" (the 1N5817 chain). The knob is the gate
    overdrive in volts: theta = vto + |w| / beta_lin; |w| in S is the coupling coordinate."""
    tabulated = True

    def __init__(self, kind: str, d_max: float = 2.2, d_step: float = 2.5e-3, theta_lo: float = VTO, theta_hi: float = 8.0,
                 theta_step: float = 0.02, diode: str = "1n5817_on", device="cpu", dtype=torch.float64, with_series: bool = True):
        assert kind in ("nmos", "schottky")
        self.kind, self.name = kind, kind
        self.p = dict(NMOS_LVL1); self.p["gamma"] = 0.0      # body effect off (declared): the law is then a function of the drop alone
        self.rd = self.p["rsh"] * self.p["nrd"] if with_series else 0.0
        self.rs = self.p["rsh"] * self.p["nrs"] if with_series else 0.0
        self.diode = diode
        self.dp = dict(DIODE_CARDS[diode][0]) if kind == "schottky" else None
        self.theta_lo, self.theta_hi = float(theta_lo), float(theta_hi)
        n_d = int(round(2 * d_max / d_step)) + 1
        n_t = int(round((theta_hi - theta_lo) / theta_step)) + 1
        d = torch.linspace(-d_max, d_max, n_d, dtype=torch.float64)
        th = torch.linspace(theta_lo, theta_hi, n_t, dtype=torch.float64)
        D, TH = torch.meshgrid(d, th, indexing="ij")
        I, resid = self.solve_current(D.reshape(-1), TH.reshape(-1))
        I = I.view(n_d, n_t); self.max_residual = float(resid.abs().max())
        h = float(d[1] - d[0])
        i0 = int(torch.argmin(d.abs()))
        cum = torch.zeros_like(I)
        cum[1:] = torch.cumsum(0.5 * h * (I[1:] + I[:-1]), 0)
        cum = cum - cum[i0]
        dth = torch.zeros_like(I)                     # dcalF/dtheta by central differences on the knob grid
        ht = float(th[1] - th[0])
        dth[:, 1:-1] = (cum[:, 2:] - cum[:, :-2]) / (2 * ht)
        dth[:, 0] = (cum[:, 1] - cum[:, 0]) / ht; dth[:, -1] = (cum[:, -1] - cum[:, -2]) / ht
        self.d0, self.h_d, self.n_d = float(d[0]), h, n_d
        self.t0, self.h_t, self.n_t = float(th[0]), ht, n_t
        to = dict(device=device, dtype=dtype)
        self.I, self.calF, self.dcalF_dtheta = I.to(**to), cum.to(**to), dth.to(**to)
        self.d_grid, self.th_grid = d, th

    # ----- the device chain -------------------------------------------------------------------------------------------
    def channel(self, vd: Tensor, vs: Tensor, va: Tensor, vb: Tensor, theta: Tensor) -> Tensor:
        """Level-1 channel current drain' -> source' with no body effect; the gate at the terminal MIDPOINT plus theta for the nMOS
        edge (a floating knob source on a divider between the terminals: the law is then odd in the drop and exactly linear,
        I = beta_lin (theta - vto) d, up to the saturation drop 2 (theta - vto); at zero overdrive it still carries beta d^2 / 8)
        and at the SOURCE TERMINAL b plus theta for the Schottky chain (the programme's drop-only cell A wiring)."""
        vg = (0.5 * (va + vb) if self.kind == "nmos" else vb) + theta
        return mos1_channel(vd, vg, vs, torch.zeros_like(vd), self.p)

    def solve_current(self, d: Tensor, theta: Tensor, n_iter: int = 80) -> Tuple[Tensor, Tensor]:
        """Current a -> b through the chain at drop d = va - vb (vb = 0 without loss of generality: the law is drop-only) by
        bisection on the current (nmos: rd, channel, rs in series; schottky: the diode card in series before them). The chain
        drop is monotone increasing in the current, so the bisection converges from the bracket set by the series resistances
        and the device limits."""
        va = d; vb = torch.zeros_like(d)
        g_max = BETA_LIN * (self.theta_hi - VTO + 2.5) + 1.0 / max(self.rd + self.rs, 1e-3)
        lo = -(d.abs() + 1.0) * g_max - 1.0; hi = (d.abs() + 1.0) * g_max + 1.0   # A; generous bracket
        for _ in range(n_iter):
            mid = 0.5 * (lo + hi)
            r = self._chain_residual(mid, va, vb, theta)
            # r > 0: the chain at current mid has more drop available than it uses -> the true current is larger
            lo = torch.where(r > 0, mid, lo); hi = torch.where(r > 0, hi, mid)
        I = 0.5 * (lo + hi)
        return I, self._chain_residual(I, va, vb, theta)

    def _chain_residual(self, I: Tensor, va: Tensor, vb: Tensor, theta: Tensor) -> Tensor:
        """va - vb minus the drop the chain develops at current I (positive when the current must grow)."""
        vs_p = vb + I * self.rs                            # source' node
        vd_p = va - I * self.rd                            # drain' node (nmos) or the node after the diode (schottky)
        if self.kind == "schottky":
            vd_p = vd_p - self._diode_drop(I)
        # the channel at (vd_p, vs_p) must carry I: compare its drop requirement through the channel law itself
        I_ch = self.channel(vd_p, vs_p, va, vb, theta)
        return I_ch - I

    def _diode_drop(self, I: Tensor) -> Tensor:
        """Drop across the diode card at current I (forward: the exact inverse of ngspice's law including RS; reverse:
        the inverse of the law's reverse branch by bisection)."""
        is_, n, rs = self.dp["is_"], self.dp["n"], self.dp["rs"]
        vte = n * VT_27C
        fwd = vte * torch.log1p(torch.clamp(I / is_, min=-1 + 1e-12)) + I * rs
        # reverse branch for I < -3 vte region (I <= -is_ (1 - e^-3)): invert the polynomial branch numerically
        lo = torch.full_like(I, -60.0); hi = torch.full_like(I, 0.0)
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            Imid = diode_junction(mid, is_, n, 0.0) + mid / 1e12
            lo = torch.where(Imid < I, mid, lo); hi = torch.where(Imid < I, hi, mid)
        rev = 0.5 * (lo + hi) + I * rs
        return torch.where(I > -is_ * (1 - math.exp(-3.0)), fwd, rev)

    # ----- lookups ----------------------------------------------------------------------------------------------------
    def theta_of(self, w_abs: Tensor) -> Tensor:
        return (VTO + w_abs / BETA_LIN).clamp(self.theta_lo, self.theta_hi)

    def _interp(self, T: Tensor, d: Tensor, theta: Tensor) -> Tensor:
        x = ((d - self.d0) / self.h_d).clamp(0, self.n_d - 1 - 1e-9)
        y = ((theta - self.t0) / self.h_t).clamp(0, self.n_t - 1 - 1e-9)
        i = x.floor().long(); j = y.floor().long(); fx = x - i; fy = y - j
        i1 = (i + 1).clamp(max=self.n_d - 1); j1 = (j + 1).clamp(max=self.n_t - 1)
        return (1 - fx) * (1 - fy) * T[i, j] + fx * (1 - fy) * T[i1, j] + (1 - fx) * fy * T[i, j1] + fx * fy * T[i1, j1]

    def current(self, d, theta):
        return self._interp(self.I, d, theta)

    def cocontent(self, d, theta):
        return self._interp(self.calF, d, theta)

    def pair_energy(self, d: Tensor, w_abs: Tensor) -> Tensor:
        th = self.theta_of(w_abs)
        return self._interp(self.calF, d, th) + self._interp(self.calF, -d, th)

    def pair_dE_dw(self, d: Tensor, w_abs: Tensor) -> Tensor:
        th = self.theta_of(w_abs)
        return (self._interp(self.dcalF_dtheta, d, th) + self._interp(self.dcalF_dtheta, -d, th)) / BETA_LIN

    def pair_force(self, d: Tensor, w_abs: Tensor) -> Tensor:
        th = self.theta_of(w_abs)
        return self._interp(self.I, d, th) - self._interp(self.I, -d, th)


# ---------------------------------------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class PlantedData:
    """Binary +-1 patterns with a planted mode structure (the Bachtis analysis's setting): x = c_0 xi_0 + sum_a c_a z_a xi_a + sigma eps,
    the xi orthogonal +-1 patterns (rows of a sign-randomized Hadamard-like basis), xi_0 a fixed-sign center-of-mass mode, z_a random
    signs (2^K cluster centers), eps Gaussian; the sample is sign(x). The amplitudes c set the singular-value gaps."""
    n_v: int = 20
    c: Tuple[float, ...] = (0.6, 0.5, 0.35, 0.25)
    noise: float = 0.6
    n_samples: int = 10000
    seed: int = 0

    def generate(self) -> Dict[str, np.ndarray]:
        rng = np.random.default_rng(self.seed)
        K = len(self.c)
        # orthogonal +-1-like patterns: a random orthogonal basis signed... exact +-1 orthogonal patterns need a Hadamard order;
        # take the first K columns of a random orthogonal matrix, scaled to unit rms, and sign them (then orthogonality is approximate):
        # declare the patterns as the exact (continuous) orthonormal directions used in the generator.
        Q, _ = np.linalg.qr(rng.standard_normal((self.n_v, self.n_v)))
        xi = Q[:, :K].T * math.sqrt(self.n_v)                       # (K, n_v), unit rms entries
        z = rng.choice([-1.0, 1.0], size=(self.n_samples, K)); z[:, 0] = 1.0
        x = (z * np.asarray(self.c)) @ xi + self.noise * rng.standard_normal((self.n_samples, self.n_v))
        s = np.where(x >= 0, 1.0, -1.0)
        return dict(spins=s, xi=xi, z=z, c=np.asarray(self.c))


def data_modes(spins: np.ndarray) -> Dict[str, np.ndarray]:
    """Eigen-decomposition of the data's second-moment matrix S = <s s^T> (uncentered: the mean enters as a mode) and of the
    covariance, descending."""
    S = spins.T @ spins / spins.shape[0]
    lam, E = np.linalg.eigh(S); order = np.argsort(lam)[::-1]
    C = np.cov(spins.T)
    lc, Ec = np.linalg.eigh(C); oc = np.argsort(lc)[::-1]
    return dict(second_moment=S, eig=lam[order], modes=E[:, order], cov_eig=lc[oc], cov_modes=Ec[:, oc], mean=spins.mean(0))


# ---------------------------------------------------------------------------------------------------------------------
# the twin RKM
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class RKMConfig:
    n_v: int
    n_h: int
    law: str = "linear"              # linear | nmos | schottky
    form: str = "thermal"            # thermal (T) | binarized (P, the paper's)
    v0: float = V0
    temperature: float = 1e-4        # W (thermal form)
    beta_paper: float = 0.1          # the paper's inverse temperature (binarized form): sigma_t^2 = (v0/2)^2 / (beta N_layer)
    beta_h: Optional[float] = None   # task clln-e4-rkm-theory: the HIDDEN comparators' beta (None = beta_paper); sigma_t,h = (v0/2) / sqrt(beta_h N_v)
    beta_v: Optional[float] = None   # the VISIBLE comparators' beta (None = beta_paper); sigma_t,v = (v0/2) / sqrt(beta_v N_h)
    g_leak: float = 1e-5             # S, every node to ground (twin-summed: g_l x^2)
    sigma0: float = 1e-4             # S, init W ~ N(0, sigma0^2)
    grid: int = 401                  # points of the one-dimensional conditional grid
    y_margin: float = 0.5            # the grid spans [-v0/2 - m v0, v0/2 + m v0]
    seed: int = 0


class TwinRKM:
    """The circuit of the module docstring with a signed coupling matrix W (N_v, N_h) in siemens, visible biases a (N_v) and
    hidden biases b (N_h) (pairs of edges to the rails), one law for every edge. Tensors: x (B, N_v), y (B, N_h) centered
    spin voltages in volts."""

    def __init__(self, cfg: RKMConfig, law, device="cpu", dtype=torch.float64):
        self.cfg, self.law, self.device, self.dtype = cfg, law, device, dtype
        g = torch.Generator().manual_seed(cfg.seed)
        self.W = (torch.randn(cfg.n_v, cfg.n_h, generator=g, dtype=torch.float64) * cfg.sigma0).to(device=device, dtype=dtype)
        self.a = torch.zeros(cfg.n_v, device=device, dtype=dtype)
        self.b = torch.zeros(cfg.n_h, device=device, dtype=dtype)
        half = 0.5 * cfg.v0; m = cfg.y_margin * cfg.v0
        self.grid = torch.linspace(-half - m, half + m, cfg.grid, device=device, dtype=dtype)
        self.h_grid = float(self.grid[1] - self.grid[0])
        self.half = half
        self.chunk_rows = 8                      # rows of the batch per conditional-energy chunk (the (b, M, N, G) temporaries)

    # ----- parameters -------------------------------------------------------------------------------------------------
    @staticmethod
    def sgn(w: Tensor) -> Tensor:
        s = torch.sign(w); return torch.where(s == 0, torch.ones_like(s), s)     # sign(0) := +1 (declared convention)

    # ----- energies ---------------------------------------------------------------------------------------------------
    def energy(self, x: Tensor, y: Tensor) -> Tensor:
        """E(x, y), (B,), the twin network's co-content."""
        s = self.sgn(self.W); wa = self.W.abs()
        d = x[:, :, None] - s[None] * y[:, None, :]                 # (B, N_v, N_h)
        E = self.law.pair_energy(d, wa[None]).sum((1, 2))
        E = E + self._bias_energy(x, self.a) + self._bias_energy(y, self.b)
        E = E + self.cfg.g_leak * ((x * x).sum(1) + (y * y).sum(1))
        return E

    def _bias_energy(self, z: Tensor, bias: Tensor) -> Tensor:
        s = self.sgn(bias); d = z - s[None] * self.half
        return self.law.pair_energy(d, bias.abs()[None]).sum(1)

    def _cond_energy(self, z_other: Tensor, W: Tensor, bias: Tensor) -> Tensor:
        """One-dimensional energies of the nodes of one layer on the grid given the other layer: (B, N, G).
        W oriented (N_other, N): the node n of this layer sees d = z_other_m - s_mn z_n for every m... for the hidden layer that is
        d_ij = x_i - s_ij y_j with W as stored; for the visible layer d_ij = x_i - s_ij y_j = -(s_ij) (y_j - s_ij x_i), and the pair
        energy is even in d, so the visible node i sees d'_ji = y_j - s_ij x_i with the same |w|: pass W.T."""
        s = self.sgn(W); wa = W.abs()
        g = self.grid
        out = []
        for z in z_other.split(self.chunk_rows, 0):
            d = z[:, :, None, None] - s[None, :, :, None] * g[None, None, None, :]           # (b, M, N, G)
            out.append(self.law.pair_energy(d, wa[None, :, :, None]).sum(1))                   # (b, N, G)
        E = torch.cat(out, 0)
        sb = self.sgn(bias); db = g[None, None, :] - (sb * self.half)[None, :, None]
        E = E + self.law.pair_energy(db, bias.abs()[None, :, None])
        E = E + self.cfg.g_leak * (g * g)[None, None, :]
        return E

    def cond_energy_y(self, x: Tensor) -> Tensor:
        return self._cond_energy(x, self.W, self.b)

    def cond_energy_x(self, y: Tensor) -> Tensor:
        return self._cond_energy(y, self.W.T, self.a)

    # ----- thermal conditionals on the grid -----------------------------------------------------------------------------
    def grid_weights(self, E: Tensor) -> Tensor:
        lw = -(E - E.min(-1, keepdim=True).values) / self.cfg.temperature
        p = torch.softmax(lw, -1)
        return p

    def grid_moments(self, E: Tensor) -> Tuple[Tensor, Tensor]:
        p = self.grid_weights(E)
        m1 = (p * self.grid).sum(-1); m2 = (p * self.grid * self.grid).sum(-1)
        return m1, m2

    def grid_sample(self, E: Tensor, gen: torch.Generator) -> Tensor:
        """One sample per node from the grid conditional (inverse CDF with a uniform jitter inside the grid cell)."""
        p = self.grid_weights(E)
        B, N, G = p.shape
        idx = torch.multinomial(p.reshape(B * N, G), 1, generator=gen).view(B, N)
        jit = (torch.rand(B, N, device=p.device, dtype=p.dtype, generator=gen) - 0.5) * self.h_grid
        return self.grid[idx] + jit

    # closed forms for the linear law (used when law is LinearLaw; the grid path must agree, the construction check)
    def _linear_cond(self, z_other: Tensor, W: Tensor, bias: Tensor) -> Tuple[Tensor, Tensor]:
        """Mean and variance of the Gaussian conditional of this layer's nodes: E_n(z) = M_n z^2 - 2 c_n z + const with
        M_n = sum_m |w_mn| + |bias_n| + g_l, c_n = sum_m w_mn z_m + bias_n v0/2."""
        M = W.abs().sum(0) + bias.abs() + self.cfg.g_leak
        c = z_other @ W + (bias * self.half)[None]
        mean = c / M[None]; var = self.cfg.temperature / (2.0 * M)
        return mean, var.expand_as(mean)

    def cond_y(self, x: Tensor, exact_linear: bool = True) -> Tuple[Tensor, Tensor]:
        """(mean, second moment) of y given x under the thermal law."""
        if not self.law.tabulated and exact_linear:
            m, v = self._linear_cond(x, self.W, self.b); return m, v + m * m
        return self.grid_moments(self.cond_energy_y(x))

    def cond_x(self, y: Tensor, exact_linear: bool = True) -> Tuple[Tensor, Tensor]:
        if not self.law.tabulated and exact_linear:
            m, v = self._linear_cond(y, self.W.T, self.a); return m, v + m * m
        return self.grid_moments(self.cond_energy_x(y))

    def sample_y(self, x: Tensor, gen: torch.Generator, exact_linear: bool = True) -> Tensor:
        if not self.law.tabulated and exact_linear:
            m, v = self._linear_cond(x, self.W, self.b)
            return m + v.sqrt() * torch.randn(m.shape, generator=gen, device=m.device, dtype=m.dtype)
        return self.grid_sample(self.cond_energy_y(x), gen)

    def sample_x(self, y: Tensor, gen: torch.Generator, exact_linear: bool = True) -> Tensor:
        if not self.law.tabulated and exact_linear:
            m, v = self._linear_cond(y, self.W.T, self.a)
            return m + v.sqrt() * torch.randn(m.shape, generator=gen, device=m.device, dtype=m.dtype)
        return self.grid_sample(self.cond_energy_x(y), gen)

    # ----- the paper's binarized half steps -------------------------------------------------------------------------------
    def relax_y(self, x: Tensor) -> Tensor:
        """The deterministic KCL solution of the hidden layer given x (the minimum of the one-dimensional energies)."""
        if not self.law.tabulated:
            return self._linear_cond(x, self.W, self.b)[0]
        E = self.cond_energy_y(x); return self.grid[E.argmin(-1)]

    def relax_x(self, y: Tensor) -> Tensor:
        if not self.law.tabulated:
            return self._linear_cond(y, self.W.T, self.a)[0]
        E = self.cond_energy_x(y); return self.grid[E.argmin(-1)]

    def beta_of(self, layer: Optional[str], n_layer_other: Optional[int] = None) -> float:
        """The beta of a layer's comparators: cfg.beta_h / cfg.beta_v when set (task clln-e4-rkm-theory, the two-temperature chain), else
        beta_paper. layer "h" (hidden comparators, the other layer being the visible one) or "v"; None infers the layer from n_layer_other
        when the two sizes differ and falls back to beta_paper otherwise."""
        cfg = self.cfg
        if layer is None and (cfg.beta_h is not None or cfg.beta_v is not None) and cfg.n_v != cfg.n_h and n_layer_other is not None:
            layer = "h" if n_layer_other == cfg.n_v else "v"
        if layer == "h" and cfg.beta_h is not None:
            return float(cfg.beta_h)
        if layer == "v" and cfg.beta_v is not None:
            return float(cfg.beta_v)
        return float(cfg.beta_paper)

    def sigma_t(self, n_layer_other: int, layer: Optional[str] = None) -> float:
        """The comparator's threshold noise, volts: sigma_t = (v0/2) / sqrt(beta N_other) (the paper's eq. 14 / 16; the OTHER layer's size;
        beta that layer's, `beta_of`)."""
        return self.half / math.sqrt(self.beta_of(layer, n_layer_other) * n_layer_other)

    def binarize(self, z: Tensor, n_layer_other: int, gen: torch.Generator, offset: Optional[Tensor] = None, layer: Optional[str] = None) -> Tensor:
        """The comparator with a Gaussian threshold: +-v0/2 by the sign of z - t - t_q, t ~ N(0, (v0/2)^2 / (beta N_other))
        (the paper's eq. 14 / 16 with the threshold variance set by the OTHER layer's size) and t_q an optional FIXED per-comparator
        offset (task clln-e4-rkm-disorder: quenched threshold mismatch, drawn once per realization and held; None or zeros = the
        paper's comparator, the same random stream)."""
        sig = self.sigma_t(n_layer_other, layer)
        t = sig * torch.randn(z.shape, generator=gen, device=z.device, dtype=z.dtype)
        if offset is not None:
            t = t + offset[None] if offset.dim() == 1 else t + offset
        return torch.where(z - t >= 0, self.half, -self.half) * torch.ones_like(z)

    # the quenched comparator offsets (volts), None by default: t_q_h (N_h,) on the hidden comparators, t_q_v (N_v,) on the visible ones
    t_q_h: Optional[Tensor] = None
    t_q_v: Optional[Tensor] = None

    def set_quenched_offsets(self, sigma_q_rel: float, gen: torch.Generator) -> Dict[str, Tensor]:
        """Draw the fixed offsets once: t_q ~ N(0, (sigma_q_rel sigma_t)^2) per comparator, sigma_t that layer's own threshold noise
        (hidden: sigma_t(N_v); visible: sigma_t(N_h)); sigma_q_rel 0 sets both to zeros (bit-identical to the paper's comparator)."""
        sh = sigma_q_rel * self.sigma_t(self.cfg.n_v); sv = sigma_q_rel * self.sigma_t(self.cfg.n_h)
        th = sh * torch.randn(self.cfg.n_h, generator=gen, dtype=torch.float64); tv = sv * torch.randn(self.cfg.n_v, generator=gen, dtype=torch.float64)
        self.t_q_h = th.to(device=self.device, dtype=self.dtype); self.t_q_v = tv.to(device=self.device, dtype=self.dtype)
        return dict(t_q_h=self.t_q_h, t_q_v=self.t_q_v, sigma_q_h_V=sh, sigma_q_v_V=sv)

    # ----- chains -----------------------------------------------------------------------------------------------------
    def gibbs(self, x: Tensor, k: int, gen: torch.Generator) -> Tuple[Tensor, Tensor]:
        """k block-Gibbs sweeps from the visible state x; returns (x, y) with y the last hidden sample."""
        y = None
        for _ in range(k):
            if self.cfg.form == "thermal":
                y = self.sample_y(x, gen); x = self.sample_x(y, gen)
            else:
                y = self.binarize(self.relax_y(x), self.cfg.n_v, gen, self.t_q_h, "h"); x = self.binarize(self.relax_x(y), self.cfg.n_h, gen, self.t_q_v, "v")
        return x, y

    def data_hidden(self, x: Tensor, gen: Optional[torch.Generator] = None) -> Tensor:
        """The data-clamped hidden state: a thermal sample (gen given) or the binarized relaxation (paper form)."""
        if self.cfg.form == "thermal":
            return self.sample_y(x, gen)
        return self.binarize(self.relax_y(x), self.cfg.n_v, gen, self.t_q_h, "h")

    # ----- Langevin check (the circuit's own noisy dynamics) ---------------------------------------------------------------
    def forces(self, x: Tensor, y: Tensor) -> Tuple[Tensor, Tensor]:
        """(dE/dx, dE/dy): the KCL currents that drive the free nodes (the gradient of the twin network's co-content)."""
        s = self.sgn(self.W); wa = self.W.abs()
        d = x[:, :, None] - s[None] * y[:, None, :]
        f = self.law.pair_force(d, wa[None])                         # (B, N_v, N_h) = dE_pair / dd
        fx = f.sum(2); fy = -(s[None] * f).sum(1)
        sa = self.sgn(self.a); fx = fx + self.law.pair_force(x - (sa * self.half)[None], self.a.abs()[None])
        sb = self.sgn(self.b); fy = fy + self.law.pair_force(y - (sb * self.half)[None], self.b.abs()[None])
        fx = fx + 2 * self.cfg.g_leak * x; fy = fy + 2 * self.cfg.g_leak * y
        return fx, fy

    def langevin(self, x: Tensor, y: Tensor, n_steps: int, dt: float, gen: torch.Generator, thin: int = 1):
        """Euler-Maruyama on C dz/dt = -dE/dz + sqrt(2 C T) xi with unit node capacitance (dt in C-seconds); returns the
        thinned trajectory (n_steps // thin, B, N_v + N_h)."""
        T = self.cfg.temperature; out = []
        for t in range(n_steps):
            fx, fy = self.forces(x, y)
            x = x - dt * fx + math.sqrt(2 * T * dt) * torch.randn(x.shape, generator=gen, device=x.device, dtype=x.dtype)
            y = y - dt * fy + math.sqrt(2 * T * dt) * torch.randn(y.shape, generator=gen, device=y.device, dtype=y.dtype)
            if (t + 1) % thin == 0:
                out.append(torch.cat([x, y], 1))
        return torch.stack(out), x, y

    # ----- exact Gaussian statistics (linear law, thermal form) -------------------------------------------------------------
    def gaussian(self) -> Dict[str, Tensor]:
        """The joint Gaussian of (x, y): E = z^T A z - 2 c^T z + const, p = N(mu = A^-1 c, Sigma = (T/2) A^-1)."""
        assert not self.law.tabulated
        W = self.W; n_v, n_h = W.shape
        Dx = W.abs().sum(1) + self.a.abs() + self.cfg.g_leak
        Dy = W.abs().sum(0) + self.b.abs() + self.cfg.g_leak
        A = torch.zeros(n_v + n_h, n_v + n_h, device=W.device, dtype=W.dtype)
        A[:n_v, :n_v] = torch.diag(Dx); A[n_v:, n_v:] = torch.diag(Dy)
        A[:n_v, n_v:] = -W; A[n_v:, :n_v] = -W.T
        c = torch.cat([self.a, self.b]) * self.half
        Ainv = torch.linalg.inv(A)
        mu = Ainv @ c; Sigma = 0.5 * self.cfg.temperature * Ainv
        return dict(A=A, mu=mu, Sigma=Sigma, n_v=n_v)

    def gaussian_loglik(self, x: Tensor, G: Optional[Dict] = None) -> Tensor:
        """Mean log-density of the visible rows x under the model's visible marginal (linear law)."""
        G = G or self.gaussian(); n_v = G["n_v"]
        mu = G["mu"][:n_v]; S = G["Sigma"][:n_v, :n_v]
        L = torch.linalg.cholesky(S)
        r = torch.linalg.solve_triangular(L, (x - mu[None]).T, upper=False)
        quad = (r * r).sum(0)
        logdet = 2 * torch.log(torch.diagonal(L)).sum()
        return (-0.5 * quad - 0.5 * logdet - 0.5 * n_v * math.log(2 * math.pi)).mean()

    def exact_model_moments(self, G: Optional[Dict] = None) -> Dict[str, Tensor]:
        """<x_i^2>, <y_j^2>, <x_i y_j>, <x_i>, <y_j> under the joint Gaussian."""
        G = G or self.gaussian(); n_v = G["n_v"]; mu, S = G["mu"], G["Sigma"]
        M2 = S + mu[:, None] * mu[None, :]
        return dict(xx=torch.diagonal(M2)[:n_v], yy=torch.diagonal(M2)[n_v:], xy=M2[:n_v, n_v:], x=mu[:n_v], y=mu[n_v:])

    # ----- statistics for the rules -------------------------------------------------------------------------------------------
    def pair_stats_from_moments(self, xx, yy, xy, x1, y1) -> Dict[str, Tensor]:
        """<d_ij^2> for every coupling and <d_i^2>, <d_j^2> for the biases from first and second moments (linear law exact;
        for a table law these are the squared-drop rule's inputs). Shapes: xx (B, N_v) or (N_v,) ..."""
        s = self.sgn(self.W)
        d2 = xx[..., :, None] - 2 * s * xy + yy[..., None, :]
        sa, sb = self.sgn(self.a), self.sgn(self.b)
        da2 = xx - 2 * sa * self.half * x1 + self.half ** 2
        db2 = yy - 2 * sb * self.half * y1 + self.half ** 2
        return dict(d2=d2, da2=da2, db2=db2)

    def pair_stats_from_samples(self, x: Tensor, y: Tensor) -> Dict[str, Tensor]:
        xx = (x * x).mean(0); yy = (y * y).mean(0); xy = x.T @ y / x.shape[0]
        return self.pair_stats_from_moments(xx, yy, xy, x.mean(0), y.mean(0))

    def dE_dw_from_samples(self, x: Tensor, y: Tensor) -> Dict[str, Tensor]:
        """<dE/dw_ij>, <dE/da_i>, <dE/db_j> over the rows (the exact-gradient weight, from the law's knob derivative)."""
        s = self.sgn(self.W); wa = self.W.abs()
        d = x[:, :, None] - s[None] * y[:, None, :]
        g = (s[None] * self.law.pair_dE_dw(d, wa[None])).mean(0)
        sa, sb = self.sgn(self.a), self.sgn(self.b)
        ga = (sa[None] * self.law.pair_dE_dw(x - (sa * self.half)[None], self.a.abs()[None])).mean(0)
        gb = (sb[None] * self.law.pair_dE_dw(y - (sb * self.half)[None], self.b.abs()[None])).mean(0)
        return dict(w=g, a=ga, b=gb)

    def dE_dw_data_grid(self, x: Tensor) -> Dict[str, Tensor]:
        """Data-phase <dE/dw> with the hidden layer integrated EXACTLY over its grid conditional (thermal form, table law)."""
        E = self.cond_energy_y(x); p = self.grid_weights(E)                       # (B, N_h, G)
        s = self.sgn(self.W); wa = self.W.abs(); g = self.grid
        acc = torch.zeros_like(self.W)
        for xb, pb in zip(x.split(self.chunk_rows, 0), p.split(self.chunk_rows, 0)):
            d = xb[:, :, None, None] - s[None, :, :, None] * g[None, None, None, :]     # (b, N_v, N_h, G)
            gw = self.law.pair_dE_dw(d, wa[None, :, :, None])
            acc = acc + (gw * pb[:, None, :, :]).sum(-1).sum(0)
        gradw = s * acc / x.shape[0]
        sb = self.sgn(self.b); db = g[None, None, :] - (sb * self.half)[None, :, None]
        gb = (sb[None] * (self.law.pair_dE_dw(db, self.b.abs()[None, :, None]) * p).sum(-1)).mean(0)
        sa = self.sgn(self.a)
        ga = (sa[None] * self.law.pair_dE_dw(x - (sa * self.half)[None], self.a.abs()[None])).mean(0)
        return dict(w=gradw, a=ga, b=gb)

    # ----- updates --------------------------------------------------------------------------------------------------------
    def apply(self, dW: Tensor, da: Tensor, db: Tensor, w_max: float = 8e-3 * 1.0, b_max: Optional[float] = None):
        """The paper's clipped update; `b_max` (task clln-e4-rkm-mismatch2) clips the two bias vectors separately from W (None = w_max,
        the paper's single clip, bit for bit)."""
        b_max = w_max if b_max is None else b_max
        self.W = (self.W + dW).clamp(-w_max, w_max)
        self.a = (self.a + da).clamp(-b_max, b_max); self.b = (self.b + db).clamp(-b_max, b_max)


# ---------------------------------------------------------------------------------------------------------------------
# the RBM control
# ---------------------------------------------------------------------------------------------------------------------
class BinaryRBM:
    """+-1 spins, E(x, y) = -x^T W y - a x - b y, p = exp(-E)/Z; exact likelihood and gradient by enumeration of the 2^N_v
    visible states (N_v <= 22), PCD-k sampling for the contrastive arm."""

    def __init__(self, n_v: int, n_h: int, sigma0: float, seed: int, device="cpu", dtype=torch.float32):
        g = torch.Generator().manual_seed(seed)
        self.W = (torch.randn(n_v, n_h, generator=g, dtype=torch.float64) * sigma0).to(device=device, dtype=dtype)
        self.a = torch.zeros(n_v, device=device, dtype=dtype); self.b = torch.zeros(n_h, device=device, dtype=dtype)
        self.n_v, self.n_h, self.device, self.dtype = n_v, n_h, device, dtype
        self._states = None

    def states(self) -> Tensor:
        if self._states is None:
            idx = torch.arange(2 ** self.n_v, device=self.device)
            bits = ((idx[:, None] >> torch.arange(self.n_v, device=self.device)[None]) & 1).to(self.dtype)
            self._states = 2 * bits - 1
        return self._states

    def free_energy(self, x: Tensor) -> Tensor:
        h = x @ self.W + self.b[None]
        return -(x @ self.a) - torch.logaddexp(h, -h).sum(1)            # -a x - sum_j log 2 cosh(h_j)

    def exact(self) -> Dict[str, Tensor]:
        """log Z and the exact model moments <x>, <y>, <x y^T> by enumeration."""
        X = self.states(); H = X @ self.W + self.b[None]
        F = -(X @ self.a) - torch.logaddexp(H, -H).sum(1)
        logZ = torch.logsumexp(F.double().neg(), 0)
        p = torch.exp(-F.double() - logZ).to(self.dtype)
        th = torch.tanh(H)
        return dict(logZ=logZ, x=p @ X, y=p @ th, xy=X.T @ (p[:, None] * th))

    def loglik(self, x: Tensor, ex: Optional[Dict] = None) -> Tensor:
        ex = ex or self.exact()
        return (-self.free_energy(x.to(self.dtype)).double() - ex["logZ"]).mean()

    def data_moments(self, x: Tensor) -> Dict[str, Tensor]:
        x = x.to(self.dtype)
        th = torch.tanh(x @ self.W + self.b[None])
        return dict(x=x.mean(0), y=th.mean(0), xy=x.T @ th / x.shape[0])

    def gibbs(self, x: Tensor, k: int, gen: torch.Generator) -> Tuple[Tensor, Tensor]:
        y = None; x = x.to(self.dtype)
        for _ in range(k):
            ph = torch.sigmoid(2 * (x @ self.W + self.b[None]))
            y = 2 * (torch.rand(ph.shape, generator=gen, device=ph.device, dtype=ph.dtype) < ph).to(x.dtype) - 1
            pv = torch.sigmoid(2 * (y @ self.W.T + self.a[None]))
            x = 2 * (torch.rand(pv.shape, generator=gen, device=pv.device, dtype=pv.dtype) < pv).to(x.dtype) - 1
        return x, y

    def apply(self, dW, da, db, w_max: float = 10.0):
        self.W = (self.W + dW).clamp(-w_max, w_max); self.a = (self.a + da).clamp(-w_max, w_max); self.b = (self.b + db).clamp(-w_max, w_max)


class ProbitRBM:
    """The temperature-matched RBM (task clln-e4-rkm-disorder, Part A): +-1 spins whose conditionals are the binarized circuit's
    comparators with the conductance normalization FROZEN at its random-init mean per layer and no leak,
        P(h_j = +1 | v) = Phi( sqrt(beta N_v) (v W + b)_j / c_h ),   c_h = N_v sigma0 sqrt(2/pi)   (the init mean of M_j = sum_i |w_ij|),
        P(v_i = +1 | h) = Phi( sqrt(beta N_h) (W h + a)_i / c_v ),   c_v = N_h sigma0 sqrt(2/pi),
    so the per-layer threshold noise sigma_t = (v0/2) / sqrt(beta N_other) of the circuit (rkm.TwinRKM.sigma_t) is kept and the field is the
    RBM's LINEAR field (W in the circuit's units: init N(0, sigma0^2), the circuit's sigma0, the circuit's rate and product rule on
    binarized states). Its init bulk w_eff equals the circuit's, sqrt(beta) (sqrt(N_v) + sqrt(N_h)) / (N_v N_h)^(1/4), by construction
    (the linearized gains J = sqrt(2 beta N_v / pi) W / c_h, J' = sqrt(2 beta N_h / pi) W / c_v; `effective_coupling` in the drivers)."""

    def __init__(self, n_v: int, n_h: int, sigma0: float, seed: int, beta: float, device="cpu", dtype=torch.float32,
                 beta_h: Optional[float] = None, beta_v: Optional[float] = None):
        g = torch.Generator().manual_seed(seed)
        self.W = (torch.randn(n_v, n_h, generator=g, dtype=torch.float64) * sigma0).to(device=device, dtype=dtype)
        self.a = torch.zeros(n_v, device=device, dtype=dtype); self.b = torch.zeros(n_h, device=device, dtype=dtype)
        self.n_v, self.n_h, self.device, self.dtype, self.beta, self.sigma0 = n_v, n_h, device, dtype, float(beta), float(sigma0)
        self.set_betas(beta if beta_h is None else beta_h, beta if beta_v is None else beta_v)

    def set_betas(self, beta_h: float, beta_v: float):
        """The two-temperature form (task clln-e4-rkm-theory): the hidden comparators at beta_h (P(h = +1 | v) = Phi(sqrt(beta_h N_v) (v W + b) / c_h)),
        the visible ones at beta_v; beta_h = beta_v = beta is the matched RBM of the disorder scout, bit for bit."""
        n_v, n_h, sigma0 = self.n_v, self.n_h, self.sigma0
        self.beta_h, self.beta_v = float(beta_h), float(beta_v)
        self.c_h = n_v * sigma0 * math.sqrt(2 / math.pi); self.c_v = n_h * sigma0 * math.sqrt(2 / math.pi)
        self.g_h = math.sqrt(self.beta_h * n_v) / self.c_h          # the hidden gain on the linear field (per unit field, spin units)
        self.g_v = math.sqrt(self.beta_v * n_h) / self.c_v
        self.sigma_h = 1.0 / math.sqrt(self.beta_h * n_v)           # the threshold noise in units of the spin amplitude (hidden layer)
        self.sigma_v = 1.0 / math.sqrt(self.beta_v * n_h)

    def field_h(self, x: Tensor) -> Tensor:
        return (x @ self.W + self.b[None]) * self.g_h          # the normalized hidden field over its threshold noise

    def field_v(self, y: Tensor) -> Tensor:
        return (y @ self.W.T + self.a[None]) * self.g_v

    @staticmethod
    def phi(u: Tensor) -> Tensor:
        return 0.5 * (1.0 + torch.erf(u / math.sqrt(2.0)))

    def mean_h(self, x: Tensor) -> Tensor:
        """<h_j | v> = 2 Phi(u) - 1 = erf(u / sqrt 2), u the normalized field (the probit's conditional mean)."""
        return torch.erf(self.field_h(x) / math.sqrt(2.0))

    def mean_v(self, y: Tensor) -> Tensor:
        return torch.erf(self.field_v(y) / math.sqrt(2.0))

    def sample_h(self, x: Tensor, gen: torch.Generator) -> Tensor:
        p = self.phi(self.field_h(x))
        return 2 * (torch.rand(p.shape, generator=gen, device=p.device, dtype=p.dtype) < p).to(x.dtype) - 1

    def sample_v(self, y: Tensor, gen: torch.Generator, field_v: Optional[Tensor] = None) -> Tensor:
        """field_v (task clln-e4-rkm-dressed-5): an optional (B, N_v) offset added to the normalized visible argument (units of the visible
        comparators' threshold noise), the symmetric nudge of the two-sided rule; None = the probit conditional bit for bit."""
        u = self.field_v(y)
        if field_v is not None:
            u = u + field_v
        p = self.phi(u)
        return 2 * (torch.rand(p.shape, generator=gen, device=p.device, dtype=p.dtype) < p).to(y.dtype) - 1

    def gibbs(self, x: Tensor, k: int, gen: torch.Generator, field_v: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        y = None; x = x.to(self.dtype)
        for _ in range(k):
            y = self.sample_h(x, gen); x = self.sample_v(y, gen, field_v)
        return x, y

    def apply(self, dW, da, db, w_max: float = 8e-3):
        """The circuit's clip (w_max 8e-3 in the circuit's units: W is in the same units as the circuit's)."""
        self.W = (self.W + dW).clamp(-w_max, w_max); self.a = (self.a + da).clamp(-w_max, w_max); self.b = (self.b + db).clamp(-w_max, w_max)


# ---------------------------------------------------------------------------------------------------------------------
# observables
# ---------------------------------------------------------------------------------------------------------------------
def mp_edge(sigma: float, n_v: int, n_h: int) -> float:
    """The largest singular value of an n_v x n_h matrix of i.i.d. N(0, sigma^2) entries in the large-size limit
    (Marchenko-Pastur / Bai-Yin): sigma (sqrt(n_v) + sqrt(n_h))."""
    return sigma * (math.sqrt(n_v) + math.sqrt(n_h))


def bulk_edge_mc(sigma: float, n_v: int, n_h: int, n_draws: int = 200, seed: int = 0) -> Dict[str, float]:
    """The finite-size top singular value of the random init: mean, 99th percentile and the MP limit."""
    rng = np.random.default_rng(seed)
    svs = [np.linalg.svd(rng.standard_normal((n_v, n_h)) * sigma, compute_uv=False) for _ in range(n_draws)]
    tops = [sv[0] for sv in svs]; meds = [np.median(sv) for sv in svs]
    return dict(mean=float(np.mean(tops)), q99=float(np.quantile(tops, 0.99)), mp=mp_edge(sigma, n_v, n_h), max=float(np.max(tops)),
                median=float(np.mean(meds)), top_over_median=float(np.mean(tops) / np.mean(meds)))


def svd_np(W: np.ndarray):
    U, S, Vt = np.linalg.svd(W, full_matrices=False)
    return U, S, Vt


def alignment(U: np.ndarray, modes: np.ndarray, k: int) -> np.ndarray:
    """|u_alpha . e_beta| for the first k left singular vectors against the data modes (n_v, n_modes)."""
    return np.abs(U[:, :k].T @ modes)


def magnetizations(x: np.ndarray, U: np.ndarray, k: int, half: float) -> np.ndarray:
    """m_alpha = (1/N_v) sum_i u_alpha,i x_i / half over the rows x (B, N_v): the visible magnetization along the first k left
    singular vectors in spin units (x = +-half on a binary state). Returns (B, k)."""
    return (x / half) @ U[:, :k] / x.shape[1]


def chi_m(x: np.ndarray, U: np.ndarray, k: int, half: float) -> np.ndarray:
    """chi_alpha = N_v var(m_alpha) over the rows (the Bachtis susceptibility)."""
    m = magnetizations(x, U, k, half)
    return x.shape[1] * m.var(0)


def integrated_autocorr(series: np.ndarray, c: float = 5.0, max_lag: Optional[int] = None) -> float:
    """Integrated autocorrelation time of a series (T,) with Sokal's automatic window (tau = 1 + 2 sum_{t<=M} rho_t with the
    smallest M >= c tau); 1.0 for white noise; the series may be (T, B) with B independent chains averaged."""
    s = np.asarray(series, dtype=float)
    if s.ndim == 1:
        s = s[:, None]
    T = s.shape[0]
    s = s - s.mean(0, keepdims=True)
    var = (s * s).mean()
    if var <= 0:
        return 1.0
    max_lag = max_lag or T // 2
    rho = np.ones(max_lag)
    for t in range(1, max_lag):
        rho[t] = (s[:-t] * s[t:]).mean() / var
    tau = 1.0
    for M in range(1, max_lag):
        tau = 1.0 + 2.0 * rho[1:M + 1].sum()
        if M >= c * tau:
            break
    return float(max(tau, 1.0))
