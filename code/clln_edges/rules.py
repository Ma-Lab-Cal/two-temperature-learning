"""Local learning rules (torch). See RESEARCH_PLAN.md section 4.1 and the paper Methods.

exact co-content rule (Stern et al. 2021, coupled learning):
    delta theta_e = -gamma [ dPhi_e/dtheta |_clamped - dPhi_e/dtheta |_free ]
dV^2 proxy (paper Methods, eq. methods-local-update, the PNAS resistor rule):
    delta theta_e = -gamma [ (dv_e^C)^2 - (dv_e^F)^2 ]
Both use only the edge's own drop dv = V_a - V_b in the two phases. Per-cell-type gamma and
clipping to each cell's validated knob range are applied by `apply_updates`.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Union

import torch

Tensor = torch.Tensor


def exact_cocontent_update(cell, dv_free: Tensor, dv_clamped: Tensor, theta: Tensor, gamma: float) -> Tensor:
    return -gamma * (cell.dcocontent_dtheta(dv_clamped, theta) - cell.dcocontent_dtheta(dv_free, theta))


def dv2_proxy_update(dv_free: Tensor, dv_clamped: Tensor, gamma: float) -> Tensor:
    return -gamma * (dv_clamped ** 2 - dv_free ** 2)


def dith_update(dI_dtheta_free: Tensor, dv_free: Tensor, dv_clamped: Tensor, gamma: float) -> Tensor:
    """Cell-specific rule (E2b idea 1): delta theta = -gamma dI/dtheta|_free (dv_C - dv_F), the first-order form of
    the exact co-content rule with the cell's own knob sensitivity in place of the resistor's dI/dg = dv (for a
    reciprocal law the two agree to first order in the nudge; with the two-sided nudge the symmetric contrast
    (d_+ - d_-)/2 = -gamma dI/dtheta (dv_+ - dv_-)/2 matches the exact rule to third order). Local: dI/dtheta is a
    function of the edge's own free terminal voltages and its own law."""
    return -gamma * dI_dtheta_free * (dv_clamped - dv_free)


def edge_updates(cells: Sequence, dv_free: Sequence[Tensor], dv_clamped: Sequence[Tensor], thetas: Sequence[Tensor],
                 gamma: Union[Dict[str, float], Sequence[float], float], rule=None, dI_dtheta=None) -> List[Tensor]:
    """Per-group delta theta (B, E): sample-wise updates, not yet summed over the batch.
    gamma (and rule): one value for every group, a dict keyed by cell name, or a list with one
    entry per edge group (per-layer learning rates, author decision 2026-09-21). dI_dtheta: per-group free-phase
    knob sensitivities (B, E) for the groups under rule "dith" (None elsewhere)."""
    out = []
    for k, (cell, dvf, dvc, th) in enumerate(zip(cells, dv_free, dv_clamped, thetas)):
        g = per_group(gamma, k, cell.name)
        r = per_group(rule, k, cell.name) if rule is not None else None
        d = None if dI_dtheta is None else dI_dtheta[k]
        out.append(cell.local_update(dvf, dvc, th.unsqueeze(0), g, r) if d is None else cell.local_update(dvf, dvc, th.unsqueeze(0), g, r, d))
    return out


def per_group(value, k: int, cell_name: str):
    """Resolve a per-group setting: list/tuple -> entry k, dict -> by cell name, else the value."""
    if isinstance(value, (list, tuple)):
        return value[k]
    if isinstance(value, dict):
        return value[cell_name]
    return value


def apply_updates(cells: Sequence, thetas: Sequence[Tensor], deltas: Sequence[Tensor], active=None) -> List[Tensor]:
    """theta <- clip(theta + sum over the batch of delta), per cell range, in the cell's knob coordinate
    (spice_specs.apply_update_np is the numpy twin). `active` (B,) masks samples whose clamp was skipped
    (hinge margin satisfied): they contribute no update."""
    new = []
    for cell, th, d in zip(cells, thetas, deltas):
        if active is not None:
            d = d * active.to(d.dtype).unsqueeze(1)
        if getattr(cell, "knob_coordinate", "theta") == "w":        # cell E: the update lives in w = I_tail(theta)
            w = (cell.theta_to_w(th) + d.sum(0)).clamp(cell.w_lo, cell.w_hi)
            new.append(cell.w_to_theta(w))
        else:
            new.append(cell.clip_theta(th + d.sum(0)))
    return new
