"""Tabulated I(V_a, V_b; theta) surfaces for cells without an analytic law (cell C, BSIM4).

Generalizes `TorchIVSurface` from crossbar_spicefree/gpu_solver.py (read-only reference):
trilinear grid_sample on a uniform (va, vb, theta) grid, with derivative volumes computed
by np.gradient at load time. Two current volumes are stored (I_a leaving a, I_b entering b);
they differ by junction leakage only. Surfaces are produced by
clln_edges/spice/tabulate_cell.py; regenerate large ones into <results>/surfaces, commit
only small_*.npz files inside the package.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


_CACHE = {}


def load_surface(npz_path, device="cpu", dtype=torch.float64, transform="linear"):
    """Process-level cache: a dense surface is hundreds of MB and is shared by every cell instance."""
    key = (str(npz_path), str(device), str(dtype), transform)
    if key not in _CACHE:
        _CACHE[key] = TorchIVSurface(npz_path, device, dtype, transform)
    return _CACHE[key]


class TorchIVSurface:
    """transform="asinh" interpolates A = asinh(I / i0) instead of I (docs/SOLVER_AUDIT.md 3.2
    suggested it for diode knees). Measured on the BSIM4 cell (results/m0_parity/log.txt, probe
    of 2026-09-20): it is WORSE than linear (4 percent at 1 uA versus 0.3 percent) because the
    ohmic region is linear in I and the transform ruins the drain-source zero crossing; the
    default is therefore "linear" and the option is kept for cells whose law is exponential
    over the whole box. Currents are recovered as I = i0 sinh(A), derivatives as
    dI/dV = i0 cosh(A) dA/dV."""

    def __init__(self, npz_path, device="cpu", dtype=torch.float64, transform="linear", i0=1e-9):
        d = np.load(npz_path)
        self.va_axis, self.vb_axis, self.th_axis = d["va"], d["vb"], d["theta"]
        for ax in (self.va_axis, self.vb_axis, self.th_axis):
            steps = np.diff(ax)
            assert np.allclose(steps, steps[0], rtol=1e-6), "surface axes must be uniform"
        Ia = np.nan_to_num(d["Ia"], nan=0.0)
        Ib = np.nan_to_num(d["Ib"], nan=0.0)
        self.transform, self.i0 = transform, float(i0)
        if transform == "asinh":
            Ia, Ib = np.arcsinh(Ia / i0), np.arcsinh(Ib / i0)
        self.path = str(npz_path)
        self.meta = {k: (d[k].item() if d[k].shape == () else None) for k in d.files if k not in ("va", "vb", "theta", "Ia", "Ib")}
        self.device, self.dtype = device, dtype

        def vol(x):
            return torch.tensor(x[None, None], dtype=dtype, device=device)  # (1,1,D=va,H=vb,W=theta)
        self.Ia = vol(Ia); self.Ib = vol(Ib)
        self.dIa_dva = vol(np.gradient(Ia, self.va_axis, axis=0)); self.dIa_dvb = vol(np.gradient(Ia, self.vb_axis, axis=1))
        self.dIb_dva = vol(np.gradient(Ib, self.va_axis, axis=0)); self.dIb_dvb = vol(np.gradient(Ib, self.vb_axis, axis=1))
        # the knob sensitivity dI/dtheta (central differences along the theta axis), the ingredient of the cell-specific rule
        # (rules.dith_update; edge screen 1, candidate C4)
        self.dIa_dth = vol(np.gradient(Ia, self.th_axis, axis=2)); self.dIb_dth = vol(np.gradient(Ib, self.th_axis, axis=2))
        self.lo = (float(self.va_axis[0]), float(self.vb_axis[0]), float(self.th_axis[0]))
        self.hi = (float(self.va_axis[-1]), float(self.vb_axis[-1]), float(self.th_axis[-1]))

    def _grid(self, va, vb, th):
        x = 2.0 * (th - self.lo[2]) / (self.hi[2] - self.lo[2]) - 1.0   # W axis
        y = 2.0 * (vb - self.lo[1]) / (self.hi[1] - self.lo[1]) - 1.0   # H axis
        z = 2.0 * (va - self.lo[0]) / (self.hi[0] - self.lo[0]) - 1.0   # D axis
        return torch.stack([x, y, z], dim=-1)

    def sample(self, vol, va, vb, th):
        shape = torch.broadcast_shapes(va.shape, vb.shape, th.shape)
        va = va.expand(shape); vb = vb.expand(shape); th = th.expand(shape)
        g = self._grid(va, vb, th).reshape(1, -1, 1, 1, 3)
        out = F.grid_sample(vol, g, mode="bilinear", padding_mode="border", align_corners=True)
        return out.reshape(shape)

    def _inside(self, va, vb, th):
        """The coordinates clamped to the tabulated box and a flag telling whether any lies outside it."""
        vac = va.clamp(self.lo[0], self.hi[0]); vbc = vb.clamp(self.lo[1], self.hi[1]); thc = th.clamp(self.lo[2], self.hi[2])
        return vac, vbc, thc

    def currents(self, va, vb, th):
        """Inside the box: the trilinear interpolant. Outside it (a Newton iterate that left the tabulated range; the equilibrium of a
        network of these cells with inputs inside the box lies inside it): the first-order extrapolation from the nearest border point
        with the border's tabulated derivatives, so that the law and its Jacobian stay consistent and the iteration can return (edge
        screen 1, candidate C4: with the hidden nodes at 10 to 90 mV the iterates cross V = 0, where border padding alone left the
        current flat and the Newton stalled; results/edge_screen_1/gate/log_mos_bsim4.txt). Inside the box nothing changes."""
        vac, vbc, thc = self._inside(va, vb, th)
        A, B = self.sample(self.Ia, vac, vbc, thc), self.sample(self.Ib, vac, vbc, thc)
        if self.transform == "asinh":
            A, B = self.i0 * torch.sinh(A), self.i0 * torch.sinh(B)
        dva, dvb, dth = va - vac, vb - vbc, th - thc
        if bool((dva != 0).any()) or bool((dvb != 0).any()) or bool((dth != 0).any()):
            daa, dab, dba, dbb = self.derivs(vac, vbc, thc)
            dat, dbt = self.dI_dtheta(vac, vbc, thc)
            A = A + daa * dva + dab * dvb + dat * dth
            B = B + dba * dva + dbb * dvb + dbt * dth
        return A, B

    def dI_dtheta(self, va, vb, th):
        """(dIa/dtheta, dIb/dtheta) from the tabulated central differences along the theta axis (border values outside the box)."""
        va, vb, th = self._inside(va, vb, th)
        da, db = self.sample(self.dIa_dth, va, vb, th), self.sample(self.dIb_dth, va, vb, th)
        if self.transform == "asinh":
            ca = self.i0 * torch.cosh(self.sample(self.Ia, va, vb, th))
            cb = self.i0 * torch.cosh(self.sample(self.Ib, va, vb, th))
            return ca * da, cb * db
        return da, db

    def derivs(self, va, vb, th):
        va, vb, th = self._inside(va, vb, th)
        daa, dab = self.sample(self.dIa_dva, va, vb, th), self.sample(self.dIa_dvb, va, vb, th)
        dba, dbb = self.sample(self.dIb_dva, va, vb, th), self.sample(self.dIb_dvb, va, vb, th)
        if self.transform == "asinh":
            ca = self.i0 * torch.cosh(self.sample(self.Ia, va, vb, th))
            cb = self.i0 * torch.cosh(self.sample(self.Ib, va, vb, th))
            return ca * daa, ca * dab, cb * dba, cb * dbb
        return daa, dab, dba, dbb
