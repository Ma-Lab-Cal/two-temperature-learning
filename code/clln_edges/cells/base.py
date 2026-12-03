"""Cell interface (torch).

A cell is one edge type: two network terminals a and b, one trainable knob theta per edge,
optionally internal nodes. `terminal_currents(va, vb, theta)` returns (I_a, I_b): the current
leaving terminal a and the current entering terminal b (they differ only by simulator
shunts at internal nodes). Everything is elementwise over a leading batch of edges, so
autograd on `I.sum()` gives per-edge derivatives.

Two base classes:
- `Cell`: explicit law I = f(va - vb; theta) (reciprocal, has a co-content).
- `ImplicitCell`: the cell has m internal unknowns u solved per edge by a damped Newton on
  the internal KCL residual; the one-step implicit-function-theorem correction makes the
  terminal currents differentiable in (va, vb, theta). This is the hook for subcircuit cells
  (series resistances, diode plus nMOS, later BJT or OTA cells) and mirrors the `solve_layer`
  trick from crossbar_spicefree/gpu_solver.py (read-only reference).
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch

from clln_edges.cells.spice_specs import SpiceCellSpec

Tensor = torch.Tensor


class Cell:
    name: str = "cell"
    reciprocal: bool = True
    n_internal: int = 0
    rule: str = "exact"                # default local rule for this cell type
    theta_lo: float = 0.0
    theta_hi: float = 1.0
    # voltage box used by the parity tests and the surface tabulation
    operating_range: Dict[str, Tuple[float, float]] = {"va": (0.0, 1.0), "vb": (0.0, 1.0), "theta": (0.0, 1.0)}
    params: Dict[str, float] = {}
    # Knob coordinate of the local rule: "theta" (local_update returns delta theta, clipped to [theta_lo,
    # theta_hi]) or "w" (cell E: local_update returns delta w for w = theta_to_w(theta), clipped to [w_lo, w_hi]
    # and mapped back by w_to_theta; rules.apply_updates and spice_specs.apply_update_np are the twins).
    knob_coordinate: str = "theta"
    w_lo: float = 0.0
    w_hi: float = 0.0

    def theta_to_w(self, theta: Tensor) -> Tensor:
        return theta

    def w_to_theta(self, w: Tensor) -> Tensor:
        return w

    def dw_dtheta(self, theta: Tensor) -> Tensor:
        return torch.ones_like(theta)

    # ----- law ------------------------------------------------------------------------
    def current(self, va: Tensor, vb: Tensor, theta: Tensor) -> Tensor:
        raise NotImplementedError

    def terminal_currents(self, va: Tensor, vb: Tensor, theta: Tensor, state=None, g_shunt: float = 0.0):
        I = self.current(va, vb, theta)
        return I, I, None

    def didv(self, va: Tensor, vb: Tensor, theta: Tensor, state=None, g_shunt: float = 0.0):
        """Returns (Ia, Ib, dIa/dva, dIa/dvb, dIb/dva, dIb/dvb, state). Default: autograd."""
        va = va.detach().requires_grad_(True)
        vb = vb.detach().requires_grad_(True)
        th = theta.detach()
        with torch.enable_grad():
            Ia, Ib, state = self.terminal_currents(va, vb, th, state, g_shunt)
            if Ia is Ib:
                ga, gb = torch.autograd.grad(Ia.sum(), (va, vb), allow_unused=True)
                ga = torch.zeros_like(Ia) if ga is None else ga
                gb = torch.zeros_like(Ia) if gb is None else gb
                return Ia.detach(), Ia.detach(), ga, gb, ga, gb, state
            gaa, gab = torch.autograd.grad(Ia.sum(), (va, vb), retain_graph=True, allow_unused=True)
            gba, gbb = torch.autograd.grad(Ib.sum(), (va, vb), allow_unused=True)
            z = torch.zeros_like(Ia)
            return (Ia.detach(), Ib.detach(),
                    z if gaa is None else gaa, z if gab is None else gab,
                    z if gba is None else gba, z if gbb is None else gbb, state)

    # ----- co-content (reciprocal cells) ----------------------------------------------
    def cocontent(self, dv: Tensor, theta: Tensor) -> Tensor:
        raise NotImplementedError(f"{self.name} has no co-content")

    def dcocontent_dtheta(self, dv: Tensor, theta: Tensor) -> Tensor:
        raise NotImplementedError(f"{self.name} has no co-content")

    # ----- local rule ------------------------------------------------------------------
    def local_update(self, dv_free: Tensor, dv_clamped: Tensor, theta: Tensor, gamma: float,
                     rule: Optional[str] = None, dI_dtheta: Optional[Tensor] = None) -> Tensor:
        """delta theta for one edge from its own drops (dv = V_a - V_b) in the two phases; rule "dith" (E2b) also takes the
        edge's free-phase knob sensitivity dI_dtheta (from `dI_dtheta` below)."""
        from clln_edges.rules import dith_update, exact_cocontent_update, dv2_proxy_update
        r = rule or self.rule
        if r == "exact":
            return exact_cocontent_update(self, dv_free, dv_clamped, theta, gamma)
        if r == "dv2":
            return dv2_proxy_update(dv_free, dv_clamped, gamma)
        if r == "dith":
            if dI_dtheta is None:
                raise ValueError("rule 'dith' needs the free-phase dI/dtheta of every edge")
            return dith_update(dI_dtheta, dv_free, dv_clamped, gamma)
        raise ValueError(r)

    def dI_dtheta(self, va: Tensor, vb: Tensor, theta: Tensor, state=None, g_shunt: float = 0.0):
        """dI/dtheta of the cell current (mean of the two terminal sensitivities) at (va, vb, theta), elementwise, by autograd
        through the differentiable `terminal_currents` path (for an ImplicitCell the one-step IFT correction, so this is the
        implicit-function-theorem sensitivity); cells with an analytic chain override it. Returns (dI/dtheta, state)."""
        shape = torch.broadcast_shapes(va.shape, vb.shape, theta.shape)
        th = theta.detach().expand(shape).clone().requires_grad_(True)
        with torch.enable_grad():
            Ia, Ib, st = self.terminal_currents(va.detach().expand(shape), vb.detach().expand(shape), th, state, g_shunt)
            (g,) = torch.autograd.grad(0.5 * (Ia + Ib).sum(), th)
        return g.detach(), st

    def clip_theta(self, theta: Tensor) -> Tensor:
        return theta.clamp(self.theta_lo, self.theta_hi)

    def init_theta(self, n: int, rng: np.random.Generator, lo=None, hi=None) -> np.ndarray:
        lo = self.theta_lo if lo is None else lo
        hi = self.theta_hi if hi is None else hi
        return rng.uniform(lo, hi, n)

    # ----- spice --------------------------------------------------------------------------
    def spice_spec(self) -> SpiceCellSpec:
        raise NotImplementedError

    def to_params(self) -> Dict[str, float]:
        return dict(self.params)


class ImplicitCell(Cell):
    """Cell with m internal unknowns per edge (internal node voltages)."""
    reciprocal = False
    n_internal: int = 1
    newton_max_iter: int = 60
    newton_tol: float = 1e-15          # A, on every internal KCL residual (float64)
    newton_tol32: float = 1e-7         # A, the same test when the cell is evaluated in float32 (runbatch's mixed-precision law option: the
                                       # float32 phase only has to land inside the float64 polish's basin; 1e-7 A is 1e-4 of a 1 mA current, above
                                       # the single-precision roundoff of the series-resistance terms, below which the Newton runs to its limit)
    max_backtrack: int = 10

    def newton_tol_for(self, dtype) -> float:
        return self.newton_tol if dtype == torch.float64 else self.newton_tol32

    def residual(self, u: Tensor, va: Tensor, vb: Tensor, theta: Tensor, g_shunt: float) -> Tensor:
        """Internal KCL residuals (..., m); currents in A. Must work for u of shape (m,) too."""
        raise NotImplementedError

    def terminals(self, u: Tensor, va: Tensor, vb: Tensor, theta: Tensor) -> Tuple[Tensor, Tensor]:
        raise NotImplementedError

    def initial_u(self, va: Tensor, vb: Tensor, theta: Tensor) -> Tensor:
        raise NotImplementedError

    def limit_step(self, u: Tensor, du: Tensor) -> Tensor:
        return du

    # ---- machinery -----------------------------------------------------------------------
    def _jac_u(self, u, va, vb, theta, g_shunt):
        """(N, m, m) Jacobian d r_i / d u_j of the elementwise residual: one batched backward pass
        over the m residual components (is_grads_batched; the same numbers as m separate passes,
        about 2x faster on CPU for the diode plus nMOS cell)."""
        with torch.enable_grad():
            u = u.detach().requires_grad_(True)
            r = self.residual(u, va.detach(), vb.detach(), theta.detach(), g_shunt)
            m = r.shape[-1]
            eye = torch.eye(m, dtype=r.dtype, device=r.device)
            seeds = eye.view(m, *([1] * (r.dim() - 1)), m).expand(m, *r.shape)
            rows = torch.autograd.grad(r, u, grad_outputs=seeds, is_grads_batched=True)[0]   # (m, N, m): d r_i / d u
        return rows.movedim(0, -2)

    def solve_internal(self, va, vb, theta, u0=None, g_shunt: float = 0.0):
        """No-grad damped Newton per edge. Returns (u_star, converged mask)."""
        with torch.no_grad():
            va = va.detach(); vb = vb.detach(); theta = theta.detach()
            u = self.initial_u(va, vb, theta) if u0 is None else u0.clone()
            tol2 = self.newton_tol_for(u.dtype) ** 2
            conv = torch.zeros(u.shape[:-1], dtype=torch.bool, device=u.device)
            for it in range(self.newton_max_iter):
                r = self.residual(u, va, vb, theta, g_shunt)
                nr = (r * r).sum(-1)
                conv = nr < tol2
                if bool(conv.all()):
                    break
                J = self._jac_u(u, va, vb, theta, g_shunt)
                du = torch.linalg.solve(J, -r.unsqueeze(-1)).squeeze(-1)
                du = torch.where(torch.isfinite(du), du, torch.zeros_like(du))
                du = self.limit_step(u, du)
                alpha = torch.ones_like(nr)
                accepted = conv.clone()
                u_new = u.clone()
                for _ in range(self.max_backtrack):
                    u_try = u + alpha.unsqueeze(-1) * du
                    r_try = self.residual(u_try, va, vb, theta, g_shunt)
                    nr_try = (r_try * r_try).sum(-1)
                    ok = (nr_try <= nr * (1.0 - 1e-4 * alpha)) & torch.isfinite(nr_try)
                    take = ok & ~accepted
                    u_new = torch.where(take.unsqueeze(-1), u_try, u_new)
                    accepted = accepted | ok
                    if bool(accepted.all()):
                        break
                    alpha = torch.where(accepted, alpha, alpha * 0.5)
                # elements that never improved: take the smallest step anyway
                u_new = torch.where(accepted.unsqueeze(-1), u_new, u + alpha.unsqueeze(-1) * du)
                u = u_new
            r = self.residual(u, va, vb, theta, g_shunt)
            conv = (r * r).sum(-1) < tol2 * 1e4     # accept within 100x tol at the end
            return u, conv

    def terminal_currents(self, va, vb, theta, state=None, g_shunt: float = 0.0):
        # flatten every leading dim: the internal Newton is vmapped over single edges
        shape = torch.broadcast_shapes(va.shape, vb.shape, theta.shape)
        va = va.expand(shape).reshape(-1); vb = vb.expand(shape).reshape(-1); theta = theta.expand(shape).reshape(-1)
        if state is not None:
            state = state.reshape(-1, self.n_internal)
        u_star, conv = self.solve_internal(va, vb, theta, state, g_shunt)
        # one-step IFT correction: u = u* - J^-1 r(u*; va, vb, theta), J detached
        r = self.residual(u_star, va, vb, theta, g_shunt)
        with torch.no_grad():
            J = self._jac_u(u_star, va.detach(), vb.detach(), theta.detach(), g_shunt)
        u = u_star - torch.linalg.solve(J, r.unsqueeze(-1)).squeeze(-1)
        Ia, Ib = self.terminals(u, va, vb, theta)
        self.last_converged = conv.reshape(shape)
        return Ia.reshape(shape), Ib.reshape(shape), u_star.detach().reshape(*shape, self.n_internal)

    def current(self, va, vb, theta):
        Ia, Ib, _ = self.terminal_currents(va, vb, theta)
        return 0.5 * (Ia + Ib)
