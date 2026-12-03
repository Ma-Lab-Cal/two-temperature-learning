"""Torch-free SPICE descriptions of every shipped cell, plus the numpy rule helpers.

The ngspice side (netlist emitter, worker, trainer) imports only this module and
`clln_edges.graph`, never torch. Each torch cell in this package builds its spec from here so
both sides share one source of truth for model cards and subcircuit wiring.

Cell subcircuit pin order is always `a b k`: the two network terminals and the knob node.
The knob node is driven by a top-level voltage source `VK<e>` (one per edge) so the trainer
can `alter VK<e> dc = <theta>`; for the synthetic family the "voltage" on k is the
conductance scale w (in siemens) read by the behavioral source.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np

from clln_edges.paths import BSIM4_PTM65_LIB

# Thermal voltage at 27 C as ngspice computes it (CONSTKoverQ * (27 + 273.15)).
K_OVER_Q = 8.617333262e-5   # CODATA 2018 k/q, which ngspice 41 uses (verified by cell parity)
T_NOM_K = 300.15
VT_27C = K_OVER_Q * T_NOM_K

# ---------------------------------------------------------------------------------------
# Model cards
# ---------------------------------------------------------------------------------------
# Copied from pyCLLN release: paper_release/common/noise_model.py
# (NMOSWRAP_PARAM; the templated wrapper the released paper trainers instantiate). The
# nominal values reproduce device_model/nmos_lvl1_ald1106.lib; `theta` in that .lib is a
# Level-3 parameter that ngspice ignores for level=1 and is therefore omitted here.
VTO_NOM = 0.75
KP_NOM = 6.249608378152027e-05
NMOS_LVL1 = dict(vto=VTO_NOM, gamma=1.09, phi=0.9499477708465783, kp=KP_NOM,
                 lambda_=0.19998491299329302, rsh=73.21306042358299,
                 l=7.8e-6, w=0.138e-3, nrd=0.3, nrs=1.0, is_=1e-14)
NMOSWRAP_CARD = (
    ".subckt NMOSWRAP D G S B vth=0.75 kpval=6.249608378152027e-05\n"
    ".model m_loc nmos(level=1 vto={vth} gamma=1.09 phi=0.9499477708465783 tpg=1 "
    "kp={kpval} lambda=0.19998491299329302 rsh=73.21306042358299)\n"
    "M0 D G S B m_loc l=7.8e-6 w=0.138e-3 as=0.603e-8 ps=0.478e-3 ad=0.161e-8 nrd=.3 nrs=1\n"
    ".ends NMOSWRAP"
)

# Stock 1N4148-class diode card (docs/INFRA_MAP.md). DC-relevant parameters: IS, N, RS.
DIODE_1N4148 = dict(is_=2.52e-9, n=1.752, rs=0.568)
DIODE_CARD = ".model d1n4148 D(IS=2.52e-9 N=1.752 RS=0.568 CJO=4e-12 M=0.4 TT=2e-8 BV=100 IBV=1e-7)"

# Edge screen 2 (task clln-edge-screen-2, 2026-09-24): stock diode cards that move cell A's exponential element along the turn-on
# and slope axes (results/edge_screen_2/summary.md). Every card is a manufacturer's or a vendor library's DC card copied verbatim in
# its DC-relevant parameters (IS, N, RS, and BV / IBV where the manufacturer's card states them; the capacitance and transit-time
# parameters are dropped). The torch law (cells/diode_nmos.py diode_junction) is IS, N, RS and gmin only, ngspice's dioload.c DC law
# without breakdown, so a card's breakdown must lie outside the screened box (the Diodes Inc. card's 20 V against a 4.5 V box); the
# library cards' Vpk fields are peak-voltage ratings, not breakdown parameters, and are not carried (an earlier draft wrote them as BV,
# which put ngspice's diode into breakdown on reverse-biased LED edges at 5.5 V inputs and failed the op-point gate by 0.26 V).
#   1n5817_di   Diodes Incorporated, the 1N5817 SPICE model file (https://www.diodes.com/spice/download/270/1N5817.spice.txt, fetched
#               2026-09-24): .MODEL DI_1N5817 D (IS=870u RS=81.3m BV=20.0 IBV=1.00m CJO=203p M=0.333 N=1.81 TT=4.32u). Slope 1 / (N V_T)
#               21.4 per volt (the 1N4148's 22.1), junction drop 7 mV at 1 mA: the turn-on axis alone.
#   1n5817_on   the LTspice standard component library (lib/cmp/standard.dio, entry 1N5817, mfg=OnSemi type=Schottky; copy at
#               https://github.com/evenator/LTSpice-Libraries/blob/master/cmp/standard.dio, fetched 2026-09-24): .model 1N5817
#               D(Is=31.7u Rs=.051 N=1.373 Cjo=190p M=.3 Eg=.69 Xti=2 Iave=1 Vpk=20). Slope 28.2 per volt, junction drop 0.12 V at 1 mA.
#   qtlp690c    the same library, entry QTLP690C (a Fairchild 5 mm red LED, mfg=Fairchild type=LED): .model QTLP690C D(Is=1e-22 Rs=6
#               N=1.5 Cjo=50p Iave=160m Vpk=5). Slope 25.8 per volt, junction drop 1.70 V at 1 mA (a red-LED forward voltage).
#   lxhl_bw02   the same library, entry LXHL-BW02 (a Lumileds Luxeon white InGaN emitter, mfg=Lumileds type=LED): .model LXHL-BW02
#               D(Is=4.5e-20 Rs=.85 N=2.6 Cjo=1.18n Iave=400mA Vpk=5). Slope 14.9 per volt (the softest exponential of the set),
#               junction drop 2.53 V at 1 mA.
# No stock 1N5817 card has the ideality factor near 1.0 the round's brief quoted; the two 1N5817 cards above bracket what vendors ship.
DIODE_CARDS = {
    "1n4148": (DIODE_1N4148, "d1n4148", DIODE_CARD),
    "1n5817_di": (dict(is_=870e-6, n=1.81, rs=81.3e-3), "d1n5817di", ".model d1n5817di D(IS=870e-6 N=1.81 RS=81.3e-3 BV=20 IBV=1e-3)"),
    "1n5817_on": (dict(is_=31.7e-6, n=1.373, rs=0.051), "d1n5817on", ".model d1n5817on D(IS=31.7e-6 N=1.373 RS=0.051)"),
    # Task clln-temperature (2026-10-11): the OnSemi 1N5817 card WITH its temperature parameters, Eg=.69 Xti=2 from the same LTspice
    # standard.dio entry (`.model 1N5817 D(Is=31.7u Rs=.051 N=1.373 Cjo=190p M=.3 Eg=.69 Xti=2 Iave=1 Vpk=20)`, mfg=OnSemi type=Schottky;
    # copy at https://github.com/evenator/LTSpice-Libraries/blob/master/cmp/standard.dio, fetched 2026-09-24). The DC-only card above
    # omits them, so ngspice applies its silicon defaults (EG 1.11 eV, XTI 3) in diotemp.c: identical at TNOM, 230x against 30x in IS at
    # 85 C (results/robustness/tempcheck.json). Every temperature claim uses this card; the torch law carries eg and xti through
    # `clln_edges/cells/thermal.py`. At 27 C the two cards are the same device (same IS, N, RS) and the two subcircuit names differ.
    "1n5817_on_t": (dict(is_=31.7e-6, n=1.373, rs=0.051, eg=0.69, xti=2.0), "d1n5817ont", ".model d1n5817ont D(IS=31.7e-6 N=1.373 RS=0.051 EG=0.69 XTI=2)"),
    "qtlp690c": (dict(is_=1e-22, n=1.5, rs=6.0), "dqtlp690c", ".model dqtlp690c D(IS=1e-22 N=1.5 RS=6)"),
    "lxhl_bw02": (dict(is_=4.5e-20, n=2.6, rs=0.85), "dlxhlbw02", ".model dlxhlbw02 D(IS=4.5e-20 N=2.6 RS=0.85)"),
    # sbd65 (task clln-pixel-1b-design2, 2026-10-11): a DECLARED Schottky contact consistent with a 65 nm bulk process, not a vendor card: a
    # few square microns of Schottky barrier on an n-well (IS 1e-11 A, N 1.1, RS 200 ohm: the order of the CMOS Schottky barrier diodes
    # reported for 90 to 130 nm processes, e.g. Sankaran and O, IEEE EDL 26 (2005) 492, where a 0.5 um2 device reads IS of a few 1e-13 A
    # and n 1.1 with RS of a few hundred ohm; scaled to a few um2). Turn-on 0.37 V at 10 uA. A modelling assumption, stated in every row.
    "sbd65": (dict(is_=1e-11, n=1.1, rs=200.0), "dsbd65", ".model dsbd65 D(IS=1e-11 N=1.1 RS=200)"),
}


def diode_card(diode: str = "1n4148") -> tuple:
    """(DC parameters dict, ngspice model name, card text) of a stock diode card by key (DIODE_CARDS)."""
    if diode not in DIODE_CARDS:
        raise KeyError(f"unknown diode card {diode!r}; choose from {sorted(DIODE_CARDS)}")
    return DIODE_CARDS[diode]


def diode_turn_on(diode_params: dict, i_ref: float = 1e-3, vt: float = VT_27C) -> float:
    """The junction drop of a card at the reference current (n V_T ln(1 + I / IS)), the turn-on the composed cell must pay
    (`vt`: the thermal voltage, the 27 C one by default; a cell at another temperature passes its own, task clln-temperature)."""
    return float(diode_params["n"] * vt * np.log1p(i_ref / diode_params["is_"]))

BSIM4_W = 1.0e-6
BSIM4_L = 65e-9

# ---------------------------------------------------------------------------------------
# Cell E (OTA, clln_edges/cells/ota_pmos.py): the Level-1 ALD1107 pMOS card of
# pyCLLN release: device_model/pmos_lvl1_ald1107_matched.lib (read-only reference;
# .model verbatim, the wrapper's drive-matched sizing W/L = 110.6/10 so that kp W/L equals the ALD1106
# nMOS beta) and the ALD1106 nMOS card without its series resistance (rsh and nrd/nrs dropped: no
# internal drain'/source' nodes; docs/NGSPICE_COST.md 3.3 and the module docstring give the reason).
# The torch law uses |vto| (the pMOS law is the nMOS law on negated voltages, mos1load.c).
# ---------------------------------------------------------------------------------------
OTA_VDD = 5.0
PMOS_LVL1_OTA = dict(vto=0.6, gamma=0.45, phi=0.8, kp=100e-6, lambda_=0.03, l=10e-6, w=110.6e-6, is_=1e-14)
NMOS_LVL1_OTA = dict(vto=VTO_NOM, gamma=1.09, phi=0.9499477708465783, kp=KP_NOM, lambda_=0.19998491299329302,
                     l=7.8e-6, w=0.138e-3, is_=1e-14)
OTA_BETA_P = PMOS_LVL1_OTA["kp"] * PMOS_LVL1_OTA["w"] / PMOS_LVL1_OTA["l"]      # 1.106e-3 A/V^2, the input pair
OTA_BETA_T = OTA_BETA_P                                                         # the tail pMOS has the same size
PMOS_OTA_CARD = (".model pcg_ota pmos(level=1 vto=-0.6 gamma=0.45 phi=0.8 kp=100e-6 lambda=0.03 tox=0.9e-9 "
                 "cbd=0.01p cbs=0.01p cgdo=0.01p cgso=0.01p)")
NMOS_OTA_CARD = (".model ncg_ota nmos(level=1 vto=0.75 gamma=1.09 phi=0.9499477708465783 tpg=1 "
                 "kp=6.249608378152027e-05 lambda=0.19998491299329302)")
OTA_RAIL_NODE = "vdd_e"
OTA_VCASC = 2.3                 # cascode bias of the copy mirrors (V), a fixed bias source in the cell
OTA_CASC_NODE = "vcasc_e"


def bsim4_card() -> str:
    """The PTM 65 nm BSIM4 card, inlined verbatim from the package copy of the .lib."""
    return BSIM4_PTM65_LIB.read_text().rstrip("\n")


PMOS65_W = 2.0e-6          # the pMOS instance width of the tabulated PMOS_65 (gate_search.PTM_W_P; clln_edges/ptm65_law.py)


def pmos65_card() -> str:
    """The PTM 65 nm BSIM4 pMOS card (the PySpice library's copy under tools/effort3_gates_check, model name PMOS_65; the `int` parameter is
    `wint` as ngspice reads it), the card the pMOS table of clln_edges/ptm65_law.py was built from (effort 3 later check)."""
    import re
    from pathlib import Path
    p = Path(__file__).resolve().parents[2] / "tools" / "effort3_gates_check" / "ptm_65nm_pmos_bulk.mod"
    lines = [ln for ln in p.read_text().splitlines() if ln.strip() and not ln.lstrip().startswith("*")]
    card = re.sub(r"(?<![a-z])int\s*=", "wint =", "\n".join(lines))
    return card.replace("ptm65nm_pmos", "PMOS_65")


PMOS_RAIL_NODE = "vddp"     # the global node every PTM pMOS body (and knob reference) hangs on: `.global vddp` and VDDP in the extra lines


def pmos_rail_lines(vdd: float) -> list:
    return [f".global {PMOS_RAIL_NODE}", f"VDDP {PMOS_RAIL_NODE} 0 {vdd:.12g}"]


# ---------------------------------------------------------------------------------------
# Spec
# ---------------------------------------------------------------------------------------
@dataclass
class SpiceCellSpec:
    subckt_name: str
    subckt: str                       # .subckt ... .ends text (pins a b k)
    models: Dict[str, str]            # card name -> card text, emitted once per netlist
    n_internal: int                   # internal nodes inside the subckt (rshunt attaches there)
    theta_lo: float
    theta_hi: float
    rule: str                         # "exact" (co-content, needs calF), "dv2", or "dith" (cell-specific, needs dI_dtheta)
    calF: Optional[Callable[..., np.ndarray]] = None   # dPhi/dtheta(dv) for "exact" (calF(dv, w) when knob_coordinate == "w")
    # Torch-free knob sensitivity dI/dtheta(va, vb, theta, gmin, g_shunt) -> (dI/dtheta, converged) at the edge's own free-phase
    # terminal voltages, the local ingredient of the cell-specific rule "dith" (E2b, rules.dith_update); cell A only so far
    # (cells/cell_a_np.py). None: the cell has no torch-free chain and the ngspice trainers refuse rule "dith" on it.
    dI_dtheta: Optional[Callable[..., tuple]] = None
    knob_format: str = "{:.12g}"
    notes: Dict[str, object] = field(default_factory=dict)
    # Knob coordinate (cell E): the rule updates w = theta_to_w(theta), clipped to [w_lo, w_hi], mapped back by
    # w_to_theta; "theta" means the knob itself is updated and clipped to [theta_lo, theta_hi].
    knob_coordinate: str = "theta"
    theta_to_w: Optional[Callable[[np.ndarray], np.ndarray]] = None
    w_to_theta: Optional[Callable[[np.ndarray], np.ndarray]] = None
    w_lo: float = 0.0
    w_hi: float = 0.0
    # Netlist lines emitted once per netlist besides the models (cell E: the global rail and its source).
    extra_lines: List[str] = field(default_factory=list)
    # Subcircuit pin order (thrust B, clln_edges/cells/gate_nmos.py): "a b k" (two terminals and the knob node), "a b g" (a gate node,
    # no knob: the bare gate-driven nMOS) or "a b g k" (a gate node and the knob node: cell G). The gate-graph emitter
    # (clln_edges/spice/gatenet_netlist.py) reads it; the two-terminal emitter (netlist.py) only ever sees "a b k".
    pins: str = "a b k"
    # Task clln-e6-headline-compliant (2026-09-30): the internal node of the knob transistor's drain side ("m" for the cell A family), the node the
    # ngspice trainers read in every `.op` for the squared-drop rule on the transistor's OWN drop (rule "dvt2", the numpy twin of
    # runbatch.VarCellLaw.transistor_drop: dv_t = V(x<e>.<vm_node>) - V_b); None means the cell has no such node and dv_t is the whole cell drop
    # (the bare nMOS edge). `rule_sign` is +1 for an nMOS knob (the paper's sign) and -1 for a pMOS knob (the "gamma or -gamma").
    vm_node: Optional[str] = None
    rule_sign: float = 1.0
    # Task clln-pixel-1-benchmark (2026-10-10): a knob that is a SUBCIRCUIT PARAMETER instead of a source (the width coordinate of the PTM
    # cells: the knob device's width w = theta um): the gate-graph emitter writes `X<e> <pins> <subckt> <knob_param>=<knob_param_fmt(theta)>`
    # and no VK source; the pins string then carries no k.
    knob_param: Optional[str] = None
    knob_param_fmt: Optional[Callable[[float], str]] = None
    # Task clln-pixel-2-widths (2026-10-11): per-edge subcircuit parameters beside the knob: `shift_params` names the threshold-offset
    # parameters (delvto of each device, volts) the emitter writes from the group's `vth_shift` (E, n_dev); `knob_both` marks the hybrid
    # cell whose theta is (E, 2) = [width um, knob gate V]: the width as the subckt parameter AND a VK source on pin k.
    shift_params: tuple = ()
    knob_both: bool = False


# ---------------------------------------------------------------------------------------
# Numpy co-content helpers for the synthetic family (dPhi/dw = calF(dv), Phi = w calF)
# ---------------------------------------------------------------------------------------
def _logcosh(x: np.ndarray) -> np.ndarray:
    ax = np.abs(x)
    return ax + np.log1p(np.exp(-2.0 * ax)) - np.log(2.0)


def synthetic_F_np(family: str, beta: float) -> Callable[[np.ndarray], np.ndarray]:
    if family == "resistor":
        return lambda dv: dv
    if family == "tanh":
        return lambda dv: np.tanh(beta * dv) / beta
    if family == "exp":
        return lambda dv: np.expm1(beta * dv) / beta
    if family == "sinh":
        return lambda dv: np.sinh(beta * dv) / beta
    if family == "cubic":
        return lambda dv: dv + beta * dv ** 3
    raise ValueError(family)


def synthetic_calF_np(family: str, beta: float) -> Callable[[np.ndarray], np.ndarray]:
    """calF(dv) = integral_0^dv F, so that Phi(dv; w) = w calF(dv) and dPhi/dw = calF."""
    if family == "resistor":
        return lambda dv: 0.5 * dv ** 2
    if family == "tanh":
        return lambda dv: _logcosh(beta * dv) / beta ** 2
    if family == "exp":
        return lambda dv: (np.expm1(beta * dv) - beta * dv) / beta ** 2
    if family == "sinh":
        return lambda dv: (np.cosh(beta * dv) - 1.0) / beta ** 2
    if family == "cubic":
        return lambda dv: 0.5 * dv ** 2 + 0.25 * beta * dv ** 4
    raise ValueError(family)


def _beta_tag(beta: float) -> str:
    return f"{beta:g}".replace(".", "p").replace("-", "m").replace("+", "")


def synthetic_spec(family: str, beta: float, w_lo: float, w_hi: float) -> SpiceCellSpec:
    """Behavioral current source cell: I(a->b) = v(k) * F_beta(v(a) - v(b))."""
    if family == "resistor":
        expr = "v(a,b)"
        name = "cell_resistor"
    else:
        b = f"{beta:.12g}"
        expr = {
            "tanh": f"tanh({b}*v(a,b))/{b}",
            "exp": f"(exp({b}*v(a,b))-1)/{b}",
            "sinh": f"sinh({b}*v(a,b))/{b}",
            "cubic": f"(v(a,b)+{b}*v(a,b)*v(a,b)*v(a,b))",
        }[family]
        name = f"cell_syn_{family}_{_beta_tag(beta)}"
    sub = f".subckt {name} a b k\nB1 a b I = v(k)*{expr}\n.ends {name}"
    return SpiceCellSpec(name, sub, {}, 0, w_lo, w_hi, "exact", synthetic_calF_np(family, beta),
                         notes=dict(family=family, beta=beta))


def mos_lvl1_spec(body: str = "ground", theta_lo: float = 0.4, theta_hi: float = 8.0) -> SpiceCellSpec:
    """The paper's nMOS edge: a = drain, b = source, gate = knob (ground-referenced)."""
    bnode = {"ground": "0", "source": "b"}[body]
    name = f"cell_mos_lvl1_b{body[0]}"
    sub = f".subckt {name} a b k\nXM a k b {bnode} NMOSWRAP\n.ends {name}"
    # NMOSWRAP has two internal nodes (drain' and source' from rsh*nrd, rsh*nrs).
    return SpiceCellSpec(name, sub, {"NMOSWRAP": NMOSWRAP_CARD}, 2, theta_lo, theta_hi, "dv2",
                         notes=dict(body=body, card="NMOSWRAP nominal (noise_model.NMOSWRAP_PARAM)"))


def diode_nmos_spec(body: str = "ground", theta_lo: float = 0.4, theta_hi: float = 8.0) -> SpiceCellSpec:
    """Cell A: diode from a to internal node m, nMOS drain m to source b, gate = knob."""
    bnode = {"ground": "0", "source": "b"}[body]
    name = f"cell_diode_nmos_b{body[0]}"
    sub = f".subckt {name} a b k\nD1 a m d1n4148\nXM m k b {bnode} NMOSWRAP\n.ends {name}"
    # internal nodes: diode anode' (RS), m, and the NMOSWRAP drain'/source' nodes
    dith = None
    if body == "ground":              # the torch-free chain of the headline cell (gate and body at ground)
        from clln_edges.cells.cell_a_np import dI_dtheta as dith
    return SpiceCellSpec(name, sub, {"NMOSWRAP": NMOSWRAP_CARD, "d1n4148": DIODE_CARD}, 4, theta_lo, theta_hi, "dv2",
                         notes=dict(body=body, diode=DIODE_CARD, nmos="NMOSWRAP nominal"), dI_dtheta=dith, vm_node="m")


def diode_nmos_var_spec(gate_ref: str = "ground", body: str = "ground", theta_lo: float = 0.4, theta_hi: float = 8.0,
                        diode: str = "1n4148") -> SpiceCellSpec:
    """Cell A with a selectable gate reference (E2b, clln_edges/cells/diode_nmos_var.py): gate_ref "ground" is
    cell A itself (the parent's subcircuit, name included); "b" or "m" insert a behavioral voltage source
    `BG g <ref> V = v(k)` so the gate sits at V_ref + theta (the knob source VK<e> still drives node k against ground, so
    the trainer's `alter VK<e>` is unchanged). Body to ground or to terminal b. The B source is used because a VCVS
    (`EG g ref k 0 1`) and a knob source wired between the gate and the reference node (`VK k b`, the ionosphere trainer's
    form) both make ngspice's strict-tolerance DC Newton fail on 6 of 152 conducting points of the I-V box (gmin stepping,
    then a transient op 2 to 7 percent off) in the alter sequence, while the B source converges everywhere at 2.7e-6
    (results/e2b_physics/gate/log.txt, E2b).
    `diode` (edge screen 2) selects the diode card (DIODE_CARDS): any card other than the 1N4148 gives the plain wiring its own
    subcircuit name and model card, the torch-free dI/dtheta chain with that card's parameters (rule "dith" stays available)."""
    assert gate_ref in ("ground", "b", "m") and body in ("ground", "source")
    if gate_ref == "ground" and diode == "1n4148":
        s = diode_nmos_spec(body, theta_lo, theta_hi)
        s.notes["gate_ref"] = "ground"
        return s
    if gate_ref == "ground":
        assert body == "ground", "the diode-card variants of cell A are gated with the body at ground (the tier's wiring)"
        dpar, dname, dcard = diode_card(diode)
        from functools import partial
        from clln_edges.cells.cell_a_np import dI_dtheta as dith
        name = f"cell_diode_nmos_bg_{diode}"
        sub = f".subckt {name} a b k\nD1 a m {dname}\nXM m k b 0 NMOSWRAP\n.ends {name}"
        return SpiceCellSpec(name, sub, {"NMOSWRAP": NMOSWRAP_CARD, dname: dcard}, 4, theta_lo, theta_hi, "dv2",
                             notes=dict(gate_ref="ground", body=body, diode=dcard, diode_key=diode, nmos="NMOSWRAP nominal"),
                             dI_dtheta=partial(dith, diode_params=dpar), vm_node="m")
    assert diode == "1n4148", "referenced-gate wirings carry the 1N4148 card only"
    bnode = {"ground": "0", "source": "b"}[body]
    name = f"cell_diode_nmos_g{gate_ref}_b{body[0]}"
    sub = f".subckt {name} a b k\nD1 a m d1n4148\nBG g {gate_ref} V = v(k)\nXM m g b {bnode} NMOSWRAP\n.ends {name}"
    return SpiceCellSpec(name, sub, {"NMOSWRAP": NMOSWRAP_CARD, "d1n4148": DIODE_CARD}, 5, theta_lo, theta_hi, "dv2",
                         notes=dict(gate_ref=gate_ref, body=body, diode=DIODE_CARD, nmos="NMOSWRAP nominal",
                                    gate="behavioral voltage source from the reference node: V(g) = V(ref) + V(k)"), vm_node="m")


def diode2_nmos_spec(body: str = "ground", theta_lo: float = 0.4, theta_hi: float = 8.0) -> SpiceCellSpec:
    """Candidate C2 (edge screen 1, clln_edges/cells/diode2_nmos.py): two 1N4148 diodes in series from a to the internal node m,
    nMOS drain m to source b, gate = knob, body to ground. Internal nodes: D1 anode' (RS), m1, D2 anode' (RS), m, and the
    NMOSWRAP drain'/source' nodes (6)."""
    assert body == "ground"
    name = "cell_diode2_nmos_bg"
    sub = f".subckt {name} a b k\nD1 a m1 d1n4148\nD2 m1 m d1n4148\nXM m k b 0 NMOSWRAP\n.ends {name}"
    return SpiceCellSpec(name, sub, {"NMOSWRAP": NMOSWRAP_CARD, "d1n4148": DIODE_CARD}, 6, theta_lo, theta_hi, "dv2",
                         notes=dict(body=body, diode=DIODE_CARD, nmos="NMOSWRAP nominal", diodes=2), vm_node="m")


def mosdiode_nmos_spec(body: str = "ground", theta_lo: float = 0.4, theta_hi: float = 8.0) -> SpiceCellSpec:
    """Candidate C5 (edge screen 1, clln_edges/cells/mosdiode_nmos.py): a Level-1 MOS diode (NMOSWRAP with its gate tied to its
    drain terminal a) from a to the internal node m, the knob nMOS from m to b, bodies to ground. Internal nodes: the diode's
    drain'/source', m, the knob device's drain'/source' (5)."""
    assert body == "ground"
    name = "cell_mosdiode_nmos_bg"
    sub = f".subckt {name} a b k\nXM1 a a m 0 NMOSWRAP\nXM2 m k b 0 NMOSWRAP\n.ends {name}"
    return SpiceCellSpec(name, sub, {"NMOSWRAP": NMOSWRAP_CARD}, 5, theta_lo, theta_hi, "dv2",
                         notes=dict(body=body, nmos="NMOSWRAP nominal", rectifier="Level-1 MOS diode, gate tied to drain"), vm_node="m")


def diode_r_nmos_spec(r_series: float = 100.0, body: str = "ground", theta_lo: float = 0.4, theta_hi: float = 8.0) -> SpiceCellSpec:
    """Candidate D3 (edge screen 2, clln_edges/cells/diode_r_nmos.py): cell A with a series resistor R1 between the diode's cathode and
    the knob nMOS's drain terminal (a --D1-- m --R1-- mm --NMOSWRAP-- b), gate and body at ground. Internal nodes: D1 anode' (RS), m,
    mm, and the NMOSWRAP drain'/source' nodes (5). The resistor linearizes the composed law above the current where I R equals n V_T."""
    assert body == "ground"
    tag = f"{r_series:g}".replace(".", "p")
    name = f"cell_diode_r_nmos_bg_r{tag}"
    sub = f".subckt {name} a b k\nD1 a m d1n4148\nR1 m mm {r_series:.12g}\nXM mm k b 0 NMOSWRAP\n.ends {name}"
    return SpiceCellSpec(name, sub, {"NMOSWRAP": NMOSWRAP_CARD, "d1n4148": DIODE_CARD}, 5, theta_lo, theta_hi, "dv2",
                         notes=dict(body=body, diode=DIODE_CARD, nmos="NMOSWRAP nominal", r_series=float(r_series)), vm_node="mm")


PMOS_MATCHED_CARD = PMOS_OTA_CARD            # cell E's ALD1107 Level-1 card (vto -0.6, kp 100e-6, gamma 0.45, phi 0.8, lambda 0.03), no series resistance
PMOS_MATCHED_SIZE = "l=10e-6 w=110.6e-6"     # the lab's drive-matched sizing: kp W/L = 1.106e-3 A/V^2, the ALD1106 nMOS beta


def diode_pmos_spec(theta_lo: float = 0.4, theta_hi: float = 8.0) -> SpiceCellSpec:
    """Candidate D5 (edge screen 2, clln_edges/cells/diode_pmos.py): cell A with the ALD1107 pMOS (cell E's card, drive-matched sizing)
    as the knob channel. The 1N4148 conducts from a into the internal node m; the pMOS has its source at m and its drain at b (holes
    flow m -> b, the diode conducts into the channel as in cell A), its body tied to its source (an n-well at the source potential:
    no body effect, the bulk-source junction at zero bias) and its gate held theta below its source by a behavioral source
    `BG g m V = -v(k)` (E2b's referenced-gate realization; the knob source VK<e> drives node k against ground as for every cell, so
    `alter VK<e>` is unchanged). The cell is then a two-terminal element in the drop V_a - V_b and theta up to the simulator shunts
    at the internal nodes a', m and g (3 internal nodes: the shunt at g draws V(g) / rshunt from m through the B source, carried by
    the torch law)."""
    name = "cell_diode_pmos_gm_bm"
    sub = (f".subckt {name} a b k\nD1 a m d1n4148\nBG g m V = -v(k)\nMP b g m m pcg_ota {PMOS_MATCHED_SIZE}\n.ends {name}")
    return SpiceCellSpec(name, sub, {"d1n4148": DIODE_CARD, "pcg_ota": PMOS_MATCHED_CARD}, 3, theta_lo, theta_hi, "dv2",
                         notes=dict(diode=DIODE_CARD, pmos="ALD1107 Level-1 (cell E's card), matched sizing 110.6/10, body to source",
                                    gate="behavioral voltage source: V(g) = V(m) - V(k), the gate theta below the source"), vm_node="m", rule_sign=-1.0)


def diode_pair_nmos_spec(body: str = "ground", theta_lo: float = 0.4, theta_hi: float = 8.0) -> SpiceCellSpec:
    """Cell B: anti-parallel diode pair between a and internal node m, nMOS drain m to source b, gate = knob,
    body to ground (the bidirectional version of cell A)."""
    assert body == "ground"
    name = "cell_diode_pair_nmos_bg"
    sub = f".subckt {name} a b k\nD1 a m d1n4148\nD2 m a d1n4148\nXM m k b 0 NMOSWRAP\n.ends {name}"
    # internal nodes: D1 anode' (RS), m, D2 anode' (RS), and the NMOSWRAP drain'/source' nodes
    return SpiceCellSpec(name, sub, {"NMOSWRAP": NMOSWRAP_CARD, "d1n4148": DIODE_CARD}, 5, theta_lo, theta_hi, "dv2",
                         notes=dict(body=body, diode=DIODE_CARD, nmos="NMOSWRAP nominal", pair="anti-parallel"), vm_node="m")


def bsim4_spec(body: str = "ground", theta_lo: float = 0.0, theta_hi: float = 1.0,
               w: float = BSIM4_W, l: float = BSIM4_L) -> SpiceCellSpec:
    """Cell C: PTM 65 nm BSIM4 nMOS, a = drain, b = source, gate = knob, 0 to 1 V."""
    bnode = {"ground": "0", "source": "b"}[body]
    name = f"cell_bsim4_b{body[0]}"
    sub = f".subckt {name} a b k\nM1 a k b {bnode} NMOS_65 l={l:.4g} w={w:.4g}\n.ends {name}"
    # rgatemod=1 and rbodymod=1 add internal gate/body nodes; they are not on the a-b path.
    return SpiceCellSpec(name, sub, {"NMOS_65": bsim4_card()}, 6, theta_lo, theta_hi, "dv2",
                         notes=dict(body=body, w=w, l=l, card="PTM 65nm BSIM4 level 54"))


# ---------------------------------------------------------------------------------------
# Cell E numpy twins: ideal square-law pair, its co-content derivative, the knob map
# ---------------------------------------------------------------------------------------
_SQRT2 = float(np.sqrt(2.0))


def ota_theta_to_w_np(theta, vdd=OTA_VDD, vto=PMOS_LVL1_OTA["vto"], beta_t=OTA_BETA_T):
    """Nominal tail current of the tail pMOS in saturation (lambda ignored), the knob's own coordinate."""
    return 0.5 * beta_t * np.maximum(vdd - vto - np.asarray(theta, dtype=np.float64), 0.0) ** 2


def ota_w_to_theta_np(w, vdd=OTA_VDD, vto=PMOS_LVL1_OTA["vto"], beta_t=OTA_BETA_T):
    return vdd - vto - np.sqrt(2.0 * np.maximum(np.asarray(w, dtype=np.float64), 0.0) / beta_t)


def ota_ideal_current_np(dv, w, beta=OTA_BETA_P):
    dv = np.asarray(dv, dtype=np.float64); w = np.asarray(w, dtype=np.float64)
    c = 4.0 * w / beta
    lin = 0.5 * beta * dv * np.sqrt(np.maximum(c - dv * dv, 0.0))
    return np.where(dv * dv <= 0.5 * c, lin, w * np.sign(dv))


def ota_calF_np(dv, w, beta=OTA_BETA_P):
    """dPhi/dw of the ideal law: 2 sqrt(w/beta) - sqrt(4w/beta - dv^2) inside the linear range
    |dv| <= sqrt(2w/beta), |dv| - (2 sqrt2 - 2) sqrt(w/beta) beyond it (continuous at the boundary)."""
    dv = np.asarray(dv, dtype=np.float64); w = np.asarray(w, dtype=np.float64)
    c = 4.0 * w / beta
    lin = np.sqrt(c) - np.sqrt(np.maximum(c - dv * dv, 0.0))
    sat = np.abs(dv) - (2.0 * _SQRT2 - 2.0) * np.sqrt(w / beta)
    return np.where(dv * dv <= 0.5 * c, lin, sat)


def ota_pmos_spec(w_lo: float = 1e-6, w_hi: float = 1.5e-4, vdd: float = OTA_VDD, vcasc: float = OTA_VCASC) -> SpiceCellSpec:
    """Cell E: pMOS input pair, pMOS tail (gate = knob), nMOS diodes, cascoded copies into pMOS diodes whose
    outputs source I1 into a and I2 into b, nMOS sinks of I1 from b and I2 from a; bodies to the rails; one
    global 5 V rail source and one global cascode bias source per netlist."""
    name = "cell_ota_pmos"
    r, c = OTA_RAIL_NODE, OTA_CASC_NODE
    P = "pcg_ota l=10e-6 w=110.6e-6"
    N = "ncg_ota l=7.8e-6 w=0.138e-3"
    sub = "\n".join([
        f".subckt {name} a b k",
        f"MT t k {r} {r} {P}",            # tail pMOS, gate = knob
        f"MP1 n1 a t {r} {P}",            # input pair
        f"MP2 n2 b t {r} {P}",
        f"MN1 n1 n1 0 0 {N}",             # nMOS diodes sensing I1, I2
        f"MN3 n2 n2 0 0 {N}",
        f"MN2 b n1 0 0 {N}",              # sink copy of I1 from b
        f"MN4 a n2 0 0 {N}",              # sink copy of I2 from a
        f"MN1C x1 n1 0 0 {N}",            # copies of I1, I2 through the cascodes into the pMOS diodes
        f"MN3C x2 n2 0 0 {N}",
        f"MC1 p1 {c} x1 0 {N}",
        f"MC3 p2 {c} x2 0 {N}",
        f"MP1D p1 p1 {r} {r} {P}",
        f"MP3D p2 p2 {r} {r} {P}",
        f"MP2O a p1 {r} {r} {P}",         # source copy of I1 into a
        f"MP4O b p2 {r} {r} {P}",         # source copy of I2 into b
        f".ends {name}"])
    vto = PMOS_LVL1_OTA["vto"]
    theta_lo = float(ota_w_to_theta_np(w_hi, vdd, vto)); theta_hi = float(ota_w_to_theta_np(w_lo, vdd, vto))
    return SpiceCellSpec(name, sub, {"pcg_ota": PMOS_OTA_CARD, "ncg_ota": NMOS_OTA_CARD}, 7, theta_lo, theta_hi, "exact",
                         calF=lambda dv, w: ota_calF_np(dv, w),
                         notes=dict(vdd=vdd, vcasc=vcasc, w_lo=w_lo, w_hi=w_hi, pmos="ALD1107 Level-1, matched sizing 110.6/10",
                                    nmos="ALD1106 Level-1 without rsh", transistors=15, internal_nodes=7),
                         knob_coordinate="w", theta_to_w=lambda th: ota_theta_to_w_np(th, vdd, vto),
                         w_to_theta=lambda w: ota_w_to_theta_np(w, vdd, vto), w_lo=float(w_lo), w_hi=float(w_hi),
                         extra_lines=[f".global {r} {c}", f"VDDE {r} 0 {vdd:.16g}", f"VCE {c} 0 {vcasc:.16g}"])


def gate_nmos_spec() -> SpiceCellSpec:
    """Thrust B (clln_edges/cells/gate_nmos.py): the bare gate-driven nMOS, pins a (drain) b (source) g (gate node), the paper's
    NMOSWRAP card, body to ground, no knob. Internal nodes: the wrapper's drain' and source' (2)."""
    name = "cell_gate_nmos_bg"
    sub = f".subckt {name} a b g\nXM a g b 0 NMOSWRAP\n.ends {name}"
    return SpiceCellSpec(name, sub, {"NMOSWRAP": NMOSWRAP_CARD}, 2, 0.0, 0.0, "none",
                         notes=dict(body="ground", card="NMOSWRAP nominal", gate="network node g"), pins="a b g")


def cell_g_spec(theta_lo: float = 0.4, theta_hi: float = 8.0) -> SpiceCellSpec:
    """Thrust B: cell G, the gate-driven nMOS (drain a, gate node g, source at the internal node m) in series with the knob nMOS
    (drain m, gate = knob k, source b), bodies to ground, pins a b g k. Internal nodes: two wrappers' drain'/source' plus m (5)."""
    name = "cell_g_bg"
    sub = f".subckt {name} a b g k\nXM1 a g m 0 NMOSWRAP\nXM2 m k b 0 NMOSWRAP\n.ends {name}"
    return SpiceCellSpec(name, sub, {"NMOSWRAP": NMOSWRAP_CARD}, 5, theta_lo, theta_hi, "none",
                         notes=dict(body="ground", card="NMOSWRAP nominal", gate="network node g", knob="gate of the series nMOS"), pins="a b g k", vm_node="m")


def cell_gs_spec(theta_lo: float = 0.4, theta_hi: float = 8.0, diode: str = "1n5817_on") -> SpiceCellSpec:
    """Thrust B later check (clln_edges/cells/gate_nmos.py CellGSCell): cell GS, the Schottky composition of cell G. The stock diode card `diode`
    (DIODE_CARDS; default the OnSemi 1N5817 of the edge thrust's Schottky cell) from terminal a to the internal node m1, the gate-driven nMOS
    (drain m1, gate node g, source at the internal node m) and the knob nMOS (drain m, gate = knob k, source b), bodies to ground, pins a b g k:
    cell A's composition (a diode feeding the knob channel) with the gate-driven device inserted at the diode's cathode. Internal nodes: the
    diode's anode' (RS), m1, two wrappers' drain'/source' and m (7)."""
    dpar, dname, dcard = diode_card(diode)
    name = f"cell_gs_bg_{diode}"
    sub = f".subckt {name} a b g k\nD1 a m1 {dname}\nXM1 m1 g m 0 NMOSWRAP\nXM2 m k b 0 NMOSWRAP\n.ends {name}"
    return SpiceCellSpec(name, sub, {"NMOSWRAP": NMOSWRAP_CARD, dname: dcard}, 7, theta_lo, theta_hi, "none",
                         notes=dict(body="ground", card="NMOSWRAP nominal", diode=dcard, diode_key=diode, gate="network node g",
                                    knob="gate of the series nMOS", composition="diode at a, gate-driven nMOS, knob nMOS"), pins="a b g k", vm_node="m")


def ptm_nmos_line(name: str, d: str, g: str, s: str, w: str = f"{BSIM4_W:.4g}") -> str:
    """One PTM 65 nm nMOS (the project's NMOS_65 BSIM4 card) with its body at ground, L 65 nm."""
    return f"{name} {d} {g} {s} 0 NMOS_65 l={BSIM4_L:.4g} w={w}"


def ptm_pmos_line(name: str, d: str, g: str, s: str, w: str = f"{PMOS65_W:.4g}") -> str:
    """One PTM 65 nm pMOS (PMOS_65) with its body on the global pMOS rail node, L 65 nm."""
    return f"{name} {d} {g} {s} {PMOS_RAIL_NODE} PMOS_65 l={BSIM4_L:.4g} w={w}"


def _ptm_knob(knob: str, v_gate_fixed: float, w0: float = BSIM4_W, w_mult: float = 1.0, pmos: bool = False, vdd: float = 1.0):
    """(the knob device's gate node, the extra subcircuit lines, the subckt parameter string, the spec's knob_param fields). For a pMOS
    knob the fixed gate sits v_gate_fixed below the rail."""
    if knob == "gate":
        return "k", [], "", {}
    fmt = lambda th: f"{th * w0 * w_mult:.12g}"
    vg = (vdd - v_gate_fixed) if pmos else v_gate_fixed
    return "vgf", [f"VGF vgf 0 {vg:.12g}"], f" wk={w0 * w_mult:.4g}", dict(knob_param="wk", knob_param_fmt=fmt)


def _wtag(w_mult: float) -> str:
    return "" if w_mult == 1.0 else f"_wm{w_mult:g}".replace(".", "p").replace("-", "m")


def cell_g_ptm_spec(theta_lo: float = 0.0, theta_hi: float = 1.2, knob: str = "gate", v_gate_fixed: float = 1.0, w_mult: float = 1.0) -> SpiceCellSpec:
    """Task clln-pixel-1-benchmark (clln_edges/cells/gate_nmos.py CellGPtmCell): cell G on the PTM 65 nm card, the gate-driven NMOS_65
    (drain a, gate node g, source at the internal node m) in series with the knob NMOS_65 (drain m, source b), bodies at ground, W 1 um
    (times w_mult, the uniform width scaling of task clln-pixel-1b-design2), L 65 nm. Knob "gate": pins a b g k, the knob source on the
    second device's gate. Knob "width": pins a b g, the second device's gate at v_gate_fixed inside the subcircuit and its width the subckt
    parameter wk = theta um (`knob_param`)."""
    gnode, extra, par, kp = _ptm_knob(knob, v_gate_fixed, BSIM4_W, w_mult)
    name = "cell_g_ptm" + ("" if knob == "gate" else "_w") + _wtag(w_mult)
    pins = "a b g k" if knob == "gate" else "a b g"
    w = f"{BSIM4_W * w_mult:.4g}"
    body = [f".subckt {name} {pins}{par}"] + extra + [ptm_nmos_line("M1", "a", "g", "m", w), ptm_nmos_line("M2", "m", gnode, "b", "{wk}" if knob == "width" else w),
                                                  f".ends {name}"]
    return SpiceCellSpec(name, "\n".join(body), {"NMOS_65": bsim4_card()}, 1 if knob == "gate" else 2, theta_lo, theta_hi, "none",
                         notes=dict(body="ground", card="PTM 65 nm BSIM4 NMOS_65, W 1 um, L 65 nm", gate="network node g", knob=knob,
                                    v_gate_fixed=v_gate_fixed, w_mult=w_mult), pins=pins, vm_node="m", **kp)


def diode_ptm_nmos_spec(theta_lo: float = 0.0, theta_hi: float = 1.2, diode: str = "1n5817_on", knob: str = "gate", v_gate_fixed: float = 1.0,
                        w_mult: float = 1.0) -> SpiceCellSpec:
    """Task clln-pixel-1-benchmark (DiodePtmNmosCell): the Schottky composition on the PTM card, the stock diode card from a to the internal
    node m and the knob NMOS_65 from m to b (gate = knob k, or the width coordinate as for cell_g_ptm_spec). Internal nodes: the diode's
    anode' (RS) and m."""
    dpar, dname, dcard = diode_card(diode)
    gnode, extra, par, kp = _ptm_knob(knob, v_gate_fixed, BSIM4_W, w_mult)
    name = f"cell_diode_ptm_{diode}" + ("" if knob == "gate" else "_w") + _wtag(w_mult)
    pins = "a b k" if knob == "gate" else "a b"
    w = f"{BSIM4_W * w_mult:.4g}"
    body = [f".subckt {name} {pins}{par}"] + extra + [f"D1 a m {dname}", ptm_nmos_line("M1", "m", gnode, "b", "{wk}" if knob == "width" else w), f".ends {name}"]
    return SpiceCellSpec(name, "\n".join(body), {"NMOS_65": bsim4_card(), dname: dcard}, 2 if knob == "gate" else 3, theta_lo, theta_hi, "none",
                         notes=dict(body="ground", card="PTM 65 nm BSIM4 NMOS_65, W 1 um, L 65 nm", diode=dcard, diode_key=diode, knob=knob,
                                    v_gate_fixed=v_gate_fixed, composition="diode at a, knob nMOS to b", w_mult=w_mult), pins=pins, vm_node="m", **kp)


def cell_p_ptm_spec(theta_lo: float = 0.0, theta_hi: float = 1.2, knob: str = "gate", v_gate_fixed: float = 1.0, w_mult: float = 1.0, vdd: float = 1.0) -> SpiceCellSpec:
    """Task clln-pixel-1b-design2 (clln_edges/cells/gate_nmos.py CellPPtmCell): cell P, the pMOS twin of cell G on the PTM 65 nm cards: the
    gate-driven PMOS_65 (source a, gate node g, drain at the internal node m) in series with the knob PMOS_65 (source m, drain b), bodies on the
    global pMOS rail node (`.global vddp`, VDDP at the design's Vdd, emitted once per netlist). Knob "gate": the knob device's gate sits theta
    BELOW the rail through a behavioral source (BGK gk 0 V = vdd - v(k), E2b's referenced-gate realization), so the knob source VK<e> is
    altered as for every cell; knob "width": its gate v_gate_fixed below the rail and its width the subckt parameter wk. W 2 um x w_mult."""
    gnode, extra, par, kp = _ptm_knob(knob, v_gate_fixed, PMOS65_W, w_mult, pmos=True, vdd=vdd)
    name = "cell_p_ptm" + ("" if knob == "gate" else "_w") + _wtag(w_mult) + ("" if vdd == 1.0 else f"_v{vdd:g}".replace(".", "p"))
    pins = "a b g k" if knob == "gate" else "a b g"
    w = f"{PMOS65_W * w_mult:.4g}"
    if knob == "gate":
        extra = [f"BGK gk 0 V = {vdd:.12g} - v(k)"]; gnode = "gk"
    body = [f".subckt {name} {pins}{par}"] + extra + [ptm_pmos_line("M1", "m", "g", "a", w), ptm_pmos_line("M2", "b", gnode, "m", "{wk}" if knob == "width" else w),
                                                  f".ends {name}"]
    return SpiceCellSpec(name, "\n".join(body), {"NMOS_65": bsim4_card(), "PMOS_65": pmos65_card()}, 2 if knob == "gate" else 2, theta_lo, theta_hi, "none",
                         notes=dict(body="the global pMOS rail node vddp at Vdd", card="PTM 65 nm BSIM4 PMOS_65, W 2 um, L 65 nm", gate="network node g",
                                    knob=knob, knob_sense="the gate drive below the rail", v_gate_fixed=v_gate_fixed, w_mult=w_mult, vdd=vdd),
                         pins=pins, vm_node="m", rule_sign=-1.0, extra_lines=pmos_rail_lines(vdd), **kp)


def gate_w_ptm_spec(theta_lo: float = 0.05, theta_hi: float = 20.0, kind: str = "nmos", w_mult: float = 1.0, vdd: float = 1.0) -> SpiceCellSpec:
    """Task clln-pixel-1b-design2 (GateWPtmCell, GateWpPtmCell): one gate-driven device whose width is the knob (the subckt parameter wk =
    theta x W0 x w_mult): the nMOS with drain a, source b, gate g and its body at ground; the pMOS with source a, drain b, gate g and its body
    on the global pMOS rail node. No knob source, no internal node."""
    w0 = BSIM4_W if kind == "nmos" else PMOS65_W
    fmt = lambda th: f"{th * w0 * w_mult:.12g}"
    name = ("gate_w_ptm" if kind == "nmos" else "gate_wp_ptm") + _wtag(w_mult)
    line = ptm_nmos_line("M1", "a", "g", "b", "{wk}") if kind == "nmos" else ptm_pmos_line("M1", "b", "g", "a", "{wk}")
    body = [f".subckt {name} a b g wk={w0 * w_mult:.4g}", line, f".ends {name}"]
    models = {"NMOS_65": bsim4_card()} if kind == "nmos" else {"NMOS_65": bsim4_card(), "PMOS_65": pmos65_card()}
    return SpiceCellSpec(name, "\n".join(body), models, 0, theta_lo, theta_hi, "none",
                         notes=dict(body="ground" if kind == "nmos" else "the global pMOS rail node vddp at Vdd", card=f"PTM 65 nm BSIM4 {'NMOS' if kind == 'nmos' else 'PMOS'}_65, L 65 nm",
                                    gate="network node g", knob="width", w_mult=w_mult, vdd=vdd), pins="a b g",
                         extra_lines=[] if kind == "nmos" else pmos_rail_lines(vdd), knob_param="wk", knob_param_fmt=fmt)


def mosdiode_ptm_spec(theta_lo: float = 0.0, theta_hi: float = 1.2, knob: str = "gate", v_gate_fixed: float = 1.0, w_mult: float = 1.0) -> SpiceCellSpec:
    """Task clln-pixel-1b-design2 (MosDiodePtmCell): the diode-connected NMOS_65 (gate tied to its drain a, source at the internal node m)
    feeding the knob NMOS_65 (m to b): a two-terminal rectifying element consistent with the 65 nm process, the control against the
    discrete Schottky card. Pins a b k (gate coordinate) or a b (width)."""
    gnode, extra, par, kp = _ptm_knob(knob, v_gate_fixed, BSIM4_W, w_mult)
    name = "mosdiode_ptm" + ("" if knob == "gate" else "_w") + _wtag(w_mult)
    pins = "a b k" if knob == "gate" else "a b"
    w = f"{BSIM4_W * w_mult:.4g}"
    body = [f".subckt {name} {pins}{par}"] + extra + [ptm_nmos_line("M1", "a", "a", "m", w), ptm_nmos_line("M2", "m", gnode, "b", "{wk}" if knob == "width" else w), f".ends {name}"]
    return SpiceCellSpec(name, "\n".join(body), {"NMOS_65": bsim4_card()}, 1 if knob == "gate" else 2, theta_lo, theta_hi, "none",
                         notes=dict(body="ground", card="PTM 65 nm BSIM4 NMOS_65, W 1 um, L 65 nm", composition="diode-connected nMOS at a, knob nMOS to b",
                                    knob=knob, v_gate_fixed=v_gate_fixed, w_mult=w_mult), pins=pins, vm_node="m", **kp)
# ---------------------------------------------------------------------------------------
# Task clln-robustness (2026-10-09): the per-edge device form of the cell A family. Every instance carries its own diode card (IS, N, RS) and
# its own nMOS threshold and transconductance (the paper's NMOSWRAP_PARAM wrapper, noise_model.py, already templates vth and kpval per
# instance); ngspice expands a `.model` inside a parametrised subcircuit once per instance, so each edge is a genuinely different device.
# With the nominal values on every edge the circuit is the headline's (same models, wiring and option set); `card_extra` appends
# parameters to the diode card (the manufacturer's EG and XTI for the temperature axis, which the shipped card omits).
# ---------------------------------------------------------------------------------------
MC_PARAM_NAMES = ("isv", "nv", "rsv", "vth", "kpval")      # instance parameter order: diode IS, N, RS; nMOS VTO, KP


def mc_nominal(diode: str = "1n5817_on") -> Dict[str, float]:
    """The nominal per-edge device values of the cell A family with the card `diode` (the headline's edge: the OnSemi 1N5817 and the ALD1106)."""
    dpar = diode_card(diode)[0]
    return dict(isv=float(dpar["is_"]), nv=float(dpar["n"]), rsv=float(dpar["rs"]), vth=float(VTO_NOM), kpval=float(KP_NOM))


def diode_nmos_mc_spec(diode: str = "1n5817_on", theta_lo: float = 0.4, theta_hi: float = 8.0, card_extra: str = "") -> SpiceCellSpec:
    """Cell A with the card `diode`, gate and body at ground, every device parameter an instance parameter (`MC_PARAM_NAMES`, defaults nominal).
    The instance line is `X<e> a b k <name> isv=.. nv=.. rsv=.. vth=.. kpval=..` (`mc_instance_line`)."""
    nom = mc_nominal(diode)
    tag = "".join(ch for ch in card_extra.lower() if ch.isalnum())
    name = f"cell_mc_{diode}" + (f"_{tag}" if tag else "")
    extra = (" " + card_extra.strip()) if card_extra.strip() else ""
    sub = (f".subckt {name} a b k isv={nom['isv']:.17g} nv={nom['nv']:.17g} rsv={nom['rsv']:.17g} vth={nom['vth']:.17g} kpval={nom['kpval']:.17g}\n"
           f".model d_loc D(IS={{isv}} N={{nv}} RS={{rsv}}{extra})\n"
           f"D1 a m d_loc\n"
           f"XM m k b 0 NMOSWRAP vth={{vth}} kpval={{kpval}}\n"
           f".ends {name}")
    return SpiceCellSpec(name, sub, {"NMOSWRAP": NMOSWRAP_CARD}, 4, theta_lo, theta_hi, "dv2",
                         notes=dict(gate_ref="ground", body="ground", diode_key=diode, card_extra=card_extra, nominal=nom, per_edge=list(MC_PARAM_NAMES)),
                         vm_node="m")


# The FLAT per-edge form (task clln-robustness): the same two devices written at the top level with one model card each, no subcircuit and no
# parameter expression. ngspice's subcircuit expansion with per-instance parameters (numparam) costs 6 s per 1000 instances on an idle
# machine and 20 s per 1000 under memory-bandwidth load (results/robustness/summary.md), the flat form 0.9 s; the node voltages of the two
# forms agree to 1e-8 mV on the 13312-edge graph (the KLU ordering differs, nothing else). The nMOS line repeats NMOSWRAP_CARD's model and
# geometry literally (keep them in step).
NMOS_FLAT_MODEL = ".model {name} nmos(level=1 vto={vto:.17g} gamma=1.09 phi=0.9499477708465783 tpg=1 kp={kp:.17g} lambda=0.19998491299329302 rsh=73.21306042358299)"
NMOS_FLAT_INSTANCE = "M{e} {d} {g} {s} {b} {name} l=7.8e-6 w=0.138e-3 as=0.603e-8 ps=0.478e-3 ad=0.161e-8 nrd=.3 nrs=1"
DIODE_FLAT_MODEL = ".model {name} D(IS={isv:.17g} N={nv:.17g} RS={rsv:.17g}{extra})"


def mc_flat_lines(e: int, a: str, b: str, k: str, values: Dict[str, float], card_extra: str = "") -> List[str]:
    """The four netlist lines of edge e in the flat per-edge form: a --D<e>-- m<e> --M<e> (gate k, body 0)-- b, with its own diode card
    `dm<e>` and nMOS card `nm<e>` (values: the keys of MC_PARAM_NAMES)."""
    extra = (" " + card_extra.strip()) if card_extra.strip() else ""
    return [DIODE_FLAT_MODEL.format(name=f"dm{e}", isv=float(values["isv"]), nv=float(values["nv"]), rsv=float(values["rsv"]), extra=extra),
            f"D{e} {a} m{e} dm{e}",
            NMOS_FLAT_MODEL.format(name=f"nm{e}", vto=float(values["vth"]), kp=float(values["kpval"])),
            NMOS_FLAT_INSTANCE.format(e=e, d=f"m{e}", g=k, s=b, b="0", name=f"nm{e}")]


def mc_flat_shared_model_lines(tag: str, values: Dict[str, float], card_extra: str = "") -> List[str]:
    """The two model lines of the flat SHARED form (task clln-28x28-robustness): one diode card `dms<tag>` and one nMOS card `nms<tag>` that every
    edge of a group references (the same devices as `mc_flat_lines` when the group's values are uniform). ngspice's load time grows as the square
    of the model count (results/robustness_28x28/loadtest.json: 13 s at 20000 per-edge cards against 0.3 s with two shared cards), so a network
    whose devices are all nominal (a temperature, scale or gate item, the baseline) is emitted with shared cards and loads in seconds."""
    extra = (" " + card_extra.strip()) if card_extra.strip() else ""
    return [DIODE_FLAT_MODEL.format(name=f"dms{tag}", isv=float(values["isv"]), nv=float(values["nv"]), rsv=float(values["rsv"]), extra=extra),
            NMOS_FLAT_MODEL.format(name=f"nms{tag}", vto=float(values["vth"]), kp=float(values["kpval"]))]


def mc_flat_shared_lines(e: int, a: str, b: str, k: str, tag: str) -> List[str]:
    """The two device lines of edge e in the flat shared form: a --D<e>-- m<e> --M<e> (gate k, body 0)-- b on the group's shared cards."""
    return [f"D{e} {a} m{e} dms{tag}", NMOS_FLAT_INSTANCE.format(e=e, d=f"m{e}", g=k, s=b, b="0", name=f"nms{tag}")]


def mc_instance_params(values: Dict[str, float]) -> str:
    """The instance-parameter tail of one edge's X line from its device values (keys of MC_PARAM_NAMES; missing keys keep the subcircuit default)."""
    return " ".join(f"{k}={float(values[k]):.17g}" for k in MC_PARAM_NAMES if k in values)


def _ptm_nmos_shift_line(name: str, d: str, g: str, s: str, w: str, dvt: str) -> str:
    """One NMOS_65 with its width and threshold offset as subcircuit parameters."""
    return f"{name} {d} {g} {s} 0 NMOS_65 l={BSIM4_L:.4g} w={{{w}}} delvto={{{dvt}}}"


def cell_gw_ptm_spec(theta_lo=0.1, theta_hi=3.2, knob: str = "width", v_gate_fixed: float = 0.5, w_gate_um: float = 1.0) -> SpiceCellSpec:
    """Task clln-pixel-2-widths (clln_edges/cells/gate_nmos.py CellGWFamCell): cell G with the knob device's WIDTH as the parameter: the
    gate-driven NMOS_65 (drain a, gate node g, source at the internal node m) at the fixed width w_gate_um and the knob NMOS_65 (drain m,
    source b) at the subckt parameter wk (metres; the knob theta is in um) with its gate on the shared bias line VGF at v_gate_fixed (knob
    "width", pins a b g) or on pin k (knob "both", pins a b g k: theta (E, 2), the width as the parameter and the gate as the VK source).
    Each device carries its threshold offset as a subckt parameter (dvt1 the gate-driven device, dvt2 the knob device; BSIM4's delvto) for the
    corner and mismatch evaluations."""
    both = knob == "both"
    name = "cell_gw_ptm" + ("_both" if both else "") + f"_wg{w_gate_um:g}".replace(".", "p") + ("" if both else f"_vg{v_gate_fixed:g}".replace(".", "p"))
    pins = "a b g k" if both else "a b g"
    extra = [] if both else [f"VGF vgf 0 {v_gate_fixed:.12g}"]
    body = ([f".subckt {name} {pins} wk={0.1e-6:.4g} dvt1=0 dvt2=0"] + extra
            + [f"M1 a g m 0 NMOS_65 l={BSIM4_L:.4g} w={w_gate_um * 1e-6:.6g} delvto={{dvt1}}",
               _ptm_nmos_shift_line("M2", "m", "k" if both else "vgf", "b", "wk", "dvt2"), f".ends {name}"])
    fmt = lambda th: f"{th * 1e-6:.12g}"
    lo = theta_lo if not both else tuple(theta_lo); hi = theta_hi if not both else tuple(theta_hi)
    return SpiceCellSpec(name, "\n".join(body), {"NMOS_65": bsim4_card()}, 2, lo if not both else lo[1], hi if not both else hi[1], "none",
                         notes=dict(body="ground", card="PTM 65 nm BSIM4 NMOS_65, L 65 nm", gate="network node g", knob=knob, v_gate_fixed=v_gate_fixed,
                                    w_gate_um=w_gate_um, width_unit="theta in um, wk in metres"), pins=pins, vm_node="m", knob_param="wk", knob_param_fmt=fmt,
                         shift_params=("dvt1", "dvt2"), knob_both=both)


def gate_wf_ptm_spec(theta_lo: float = 0.1, theta_hi: float = 3.2) -> SpiceCellSpec:
    """Task clln-pixel-2-widths (GateWFamCell): one gate-driven NMOS_65 (drain a, source b, gate g, body at ground) whose width is the subckt
    parameter wk (metres; theta in um) with its threshold offset dvt1: the all-transistor bias element."""
    name = "gate_wf_ptm"
    body = [f".subckt {name} a b g wk={0.1e-6:.4g} dvt1=0", _ptm_nmos_shift_line("M1", "a", "g", "b", "wk", "dvt1"), f".ends {name}"]
    fmt = lambda th: f"{th * 1e-6:.12g}"
    return SpiceCellSpec(name, "\n".join(body), {"NMOS_65": bsim4_card()}, 0, theta_lo, theta_hi, "none",
                         notes=dict(body="ground", card="PTM 65 nm BSIM4 NMOS_65, L 65 nm", gate="network node g", knob="width", width_unit="theta in um, wk in metres"),
                         pins="a b g", knob_param="wk", knob_param_fmt=fmt, shift_params=("dvt1",))


def spec_from_cell_name(cell: str, params: Optional[dict] = None) -> SpiceCellSpec:
    """Registry used by the torch-free ngspice side. `cell` names match the torch cells."""
    p = dict(params or {})
    if cell == "resistor":
        return synthetic_spec("resistor", 0.0, p.get("w_lo", 1e-6), p.get("w_hi", 1e-1))
    if cell.startswith("syn_"):
        fam = cell[4:]
        return synthetic_spec(fam, float(p["beta"]), p.get("w_lo", 1e-6), p.get("w_hi", 1e-1))
    if cell == "mos_lvl1":
        return mos_lvl1_spec(p.get("body", "ground"), p.get("theta_lo", 0.4), p.get("theta_hi", 8.0))
    if cell in ("diode_nmos", "diode_nmos_fast"):      # E2: the fast cell is the same physical cell
        return diode_nmos_spec(p.get("body", "ground"), p.get("theta_lo", 0.4), p.get("theta_hi", 8.0))
    if cell == "diode_pair_nmos":
        return diode_pair_nmos_spec(p.get("body", "ground"), p.get("theta_lo", 0.4), p.get("theta_hi", 8.0))
    if cell == "diode2_nmos":
        return diode2_nmos_spec(p.get("body", "ground"), p.get("theta_lo", 0.4), p.get("theta_hi", 8.0))
    if cell == "mosdiode_nmos":
        return mosdiode_nmos_spec(p.get("body", "ground"), p.get("theta_lo", 0.4), p.get("theta_hi", 8.0))
    if cell == "diode_nmos_var":
        return diode_nmos_var_spec(p.get("gate_ref", "ground"), p.get("body", "ground"), p.get("theta_lo", 0.4), p.get("theta_hi", 8.0),
                                   p.get("diode", "1n4148"))
    if cell == "diode_r_nmos":
        return diode_r_nmos_spec(float(p.get("r_series", 100.0)), p.get("body", "ground"), p.get("theta_lo", 0.4), p.get("theta_hi", 8.0))
    if cell == "diode_pmos":
        return diode_pmos_spec(p.get("theta_lo", 0.4), p.get("theta_hi", 8.0))
    if cell == "mos_bsim4":
        return bsim4_spec(p.get("body", "ground"), p.get("theta_lo", 0.0), p.get("theta_hi", 1.0))
    if cell == "gate_nmos":
        return gate_nmos_spec()
    if cell == "cell_g":
        return cell_g_spec(p.get("theta_lo", 0.4), p.get("theta_hi", 8.0))
    if cell == "cell_gs":
        return cell_gs_spec(p.get("theta_lo", 0.4), p.get("theta_hi", 8.0), p.get("diode", "1n5817_on"))
    if cell == "cell_g_ptm":
        return cell_g_ptm_spec(p.get("theta_lo", 0.0), p.get("theta_hi", 1.2), p.get("knob", "gate"), p.get("v_gate_fixed", 1.0), p.get("w_mult", 1.0))
    if cell == "diode_ptm_nmos":
        return diode_ptm_nmos_spec(p.get("theta_lo", 0.0), p.get("theta_hi", 1.2), p.get("diode", "1n5817_on"), p.get("knob", "gate"), p.get("v_gate_fixed", 1.0),
                                   p.get("w_mult", 1.0))
    if cell == "cell_p_ptm":
        return cell_p_ptm_spec(p.get("theta_lo", 0.0), p.get("theta_hi", 1.2), p.get("knob", "gate"), p.get("v_gate_fixed", 1.0), p.get("w_mult", 1.0), p.get("vdd", 1.0))
    if cell in ("gate_w_ptm", "gate_wp_ptm"):
        return gate_w_ptm_spec(p.get("theta_lo", 0.05), p.get("theta_hi", 20.0), "nmos" if cell == "gate_w_ptm" else "pmos", p.get("w_mult", 1.0), p.get("vdd", 1.0))
    if cell == "mosdiode_ptm":
        return mosdiode_ptm_spec(p.get("theta_lo", 0.0), p.get("theta_hi", 1.2), p.get("knob", "gate"), p.get("v_gate_fixed", 1.0), p.get("w_mult", 1.0))
    if cell == "cell_gw_ptm":
        return cell_gw_ptm_spec(p.get("theta_lo", 0.1), p.get("theta_hi", 3.2), p.get("knob", "width"), p.get("v_gate_fixed", 0.5), p.get("w_gate_um", 1.0))
    if cell == "gate_wf_ptm":
        return gate_wf_ptm_spec(p.get("theta_lo", 0.1), p.get("theta_hi", 3.2))
    if cell == "ota_pmos":
        return ota_pmos_spec(p.get("w_lo", 1e-6), p.get("w_hi", 1.5e-4), p.get("vdd", OTA_VDD), p.get("vcasc", OTA_VCASC))
    raise KeyError(cell)


def rule_update_np(spec: SpiceCellSpec, dv_free: np.ndarray, dv_clamped: np.ndarray, gamma: float,
                   theta: Optional[np.ndarray] = None, dI_dtheta: Optional[np.ndarray] = None,
                   dvt_free: Optional[np.ndarray] = None, dvt_clamped: Optional[np.ndarray] = None) -> np.ndarray:
    """Local update from the edge's own drops in the two phases (numpy, used by the ngspice trainer).
    exact: -gamma [calF(dv_C) - calF(dv_F)] (co-content rule, RESEARCH_PLAN.md 4.1)
    dv2:   -gamma [dv_C^2 - dv_F^2]         (paper Methods, eq. methods-local-update)
    dith:  -gamma dI/dtheta|_F (dv_C - dv_F) (cell-specific first-order rule, E2b, the numpy twin of rules.dith_update;
           dI_dtheta is the edge's free-phase knob sensitivity from spec.dI_dtheta)
    dvt2:  -rule_sign gamma [dv_t,C^2 - dv_t,F^2] (the rule of 2026-09-28 on the knob transistor's OWN drop dv_t = V_m - V_b, read from
           the cell's internal node `spec.vm_node` in each phase; the numpy twin of runbatch.VarCellLaw.local_update_codes code 3; dvt_free and
           dvt_clamped are those drops, the whole cell drop for a cell without such a node)
    For a cell whose knob coordinate is w (cell E) the update is delta w and calF takes the edge's current
    w = theta_to_w(theta); apply it with apply_update_np."""
    if spec.rule == "dvt2":
        if dvt_free is None or dvt_clamped is None:
            raise ValueError("rule 'dvt2' needs the knob transistor's own drop in both phases (dvt_free, dvt_clamped)")
        return -float(spec.rule_sign) * gamma * (np.asarray(dvt_clamped, dtype=np.float64) ** 2 - np.asarray(dvt_free, dtype=np.float64) ** 2)
    if spec.rule == "dith":
        if dI_dtheta is None:
            raise ValueError("rule 'dith' needs the free-phase dI/dtheta of every edge (spec.dI_dtheta)")
        return -gamma * np.asarray(dI_dtheta, dtype=np.float64) * (dv_clamped - dv_free)
    if spec.rule == "exact":
        if spec.knob_coordinate == "w":
            w = spec.theta_to_w(np.asarray(theta, dtype=np.float64))
            return -gamma * (spec.calF(dv_clamped, w) - spec.calF(dv_free, w))
        return -gamma * (spec.calF(dv_clamped) - spec.calF(dv_free))
    return -gamma * (dv_clamped ** 2 - dv_free ** 2)


def apply_update_np(spec: SpiceCellSpec, theta: np.ndarray, update: np.ndarray) -> np.ndarray:
    """theta <- clip(theta + update) in the cell's knob coordinate (the numpy twin of rules.apply_updates)."""
    if spec.knob_coordinate == "w":
        w = np.clip(spec.theta_to_w(theta) + update, spec.w_lo, spec.w_hi)
        return spec.w_to_theta(w)
    return np.clip(theta + update, spec.theta_lo, spec.theta_hi)
