"""Cell registry: name -> constructor. Names match clln_edges.cells.spice_specs.spec_from_cell_name.
Imports are lazy so that `clln_edges.cells.spice_specs` (torch-free) can be imported by the
ngspice workers without pulling in torch."""
from __future__ import annotations


def make_cell(name: str, params=None):
    p = dict(params or {})
    if name == "resistor":
        from clln_edges.cells.synthetic import ResistorCell
        return ResistorCell(p.get("w_lo", 1e-6), p.get("w_hi", 1e-1))
    if name.startswith("syn_"):
        from clln_edges.cells.synthetic import SyntheticCell
        return SyntheticCell(name[4:], float(p["beta"]), p.get("w_lo", 1e-6), p.get("w_hi", 1e-1))
    if name == "mos_lvl1":
        from clln_edges.cells.mos_lvl1 import MosLvl1Cell
        return MosLvl1Cell(p.get("body", "ground"), p.get("theta_lo", 0.4), p.get("theta_hi", 8.0))
    if name == "diode_nmos":
        from clln_edges.cells.diode_nmos import DiodeNmosCell
        return DiodeNmosCell(p.get("body", "ground"), p.get("theta_lo", 0.4), p.get("theta_hi", 8.0))
    if name == "diode_nmos_fast":
        from clln_edges.cells.diode_nmos_fast import DiodeNmosFastCell
        return DiodeNmosFastCell(p.get("body", "ground"), p.get("theta_lo", 0.4), p.get("theta_hi", 8.0))
    if name == "diode_pair_nmos":
        from clln_edges.cells.diode_pair_nmos import DiodePairNmosCell
        return DiodePairNmosCell(p.get("body", "ground"), p.get("theta_lo", 0.4), p.get("theta_hi", 8.0))
    if name == "diode_nmos_var":
        from clln_edges.cells.diode_nmos_var import DiodeNmosVarCell
        return DiodeNmosVarCell(p.get("gate_ref", "ground"), p.get("body", "ground"), p.get("theta_lo", 0.4), p.get("theta_hi", 8.0),
                                compile=p.get("compile"), diode=p.get("diode", "1n4148"), temp_c=float(p.get("temp_c", 27.0)))
    if name == "diode_r_nmos":
        from clln_edges.cells.diode_r_nmos import DiodeRNmosCell
        return DiodeRNmosCell(float(p.get("r_series", 100.0)), p.get("body", "ground"), p.get("theta_lo", 0.4), p.get("theta_hi", 8.0), compile=p.get("compile"))
    if name == "diode_pmos":
        from clln_edges.cells.diode_pmos import DiodePmosCell
        return DiodePmosCell(p.get("theta_lo", 0.4), p.get("theta_hi", 8.0), compile=p.get("compile"))
    if name == "diode2_nmos":
        from clln_edges.cells.diode2_nmos import Diode2NmosCell
        return Diode2NmosCell(p.get("body", "ground"), p.get("theta_lo", 0.4), p.get("theta_hi", 8.0), compile=p.get("compile"))
    if name == "mosdiode_nmos":
        from clln_edges.cells.mosdiode_nmos import MosDiodeNmosCell
        return MosDiodeNmosCell(p.get("body", "ground"), p.get("theta_lo", 0.4), p.get("theta_hi", 8.0))
    if name == "ota_pmos":
        from clln_edges.cells.ota_pmos import OtaPmosCell
        return OtaPmosCell(p.get("w_lo", 1e-6), p.get("w_hi", 1.5e-4), vdd=p.get("vdd", 5.0), vcasc=p.get("vcasc", 2.3))
    if name == "mos_bsim4":
        from clln_edges.cells.mos_bsim4 import MosBsim4Cell
        return MosBsim4Cell(p.get("body", "ground"), surface=p.get("surface"), transform=p.get("transform", "linear"))
    raise KeyError(name)


def cell_cases():
    """(cell name, params, theta init range, input scale) for every shipped cell; used by the
    tests and by experiments/m0_parity.py."""
    return [
        ("resistor", {}, (1e-4, 1e-2), 1.0),
        ("syn_tanh", {"beta": 10.0}, (1e-4, 1e-2), 1.0),
        ("syn_exp", {"beta": 10.0}, (1e-4, 1e-2), 1.0),
        ("syn_sinh", {"beta": 5.0}, (1e-4, 1e-2), 1.0),
        ("syn_cubic", {"beta": 5.0}, (1e-4, 1e-2), 1.0),
        ("mos_lvl1", {"body": "ground"}, (0.4, 8.0), 1.0),
        ("mos_lvl1", {"body": "source"}, (0.4, 8.0), 1.0),
        ("diode_nmos", {"body": "ground"}, (0.4, 8.0), 1.0),
        ("diode_nmos_fast", {"body": "ground"}, (0.4, 8.0), 1.0),
        ("diode_pair_nmos", {"body": "ground"}, (0.4, 8.0), 1.0),
        ("diode_nmos_var", {"gate_ref": "b", "body": "source"}, (0.4, 8.0), 1.0),     # E2b: the drop-only wiring of cell A
        ("diode_nmos_var", {"gate_ref": "m", "body": "ground"}, (0.4, 8.0), 1.0),
        ("diode2_nmos", {"body": "ground"}, (0.4, 8.0), 2.5),                      # edge screen 1, C2: two series diodes plus the knob nMOS; both new
        ("mosdiode_nmos", {"body": "ground"}, (0.4, 8.0), 2.5),                    # cells need 2.5 V inputs to conduct (two turn-on drops), C5: a MOS diode plus the knob nMOS
        # edge screen 2 (task clln-edge-screen-2): cell A with stock diode cards (D1 Schottky, D2 LED), a series resistor (D3), the pMOS channel (D5);
        # the LED cards need inputs above their turn-on (1.7 and 2.5 V at 1 mA) to conduct, so their graphs run at 3.5 and 4.5 V
        ("diode_nmos_var", {"gate_ref": "ground", "body": "ground", "diode": "1n5817_di"}, (0.4, 8.0), 1.0),
        ("diode_nmos_var", {"gate_ref": "ground", "body": "ground", "diode": "1n5817_on"}, (0.4, 8.0), 1.0),
        ("diode_nmos_var", {"gate_ref": "ground", "body": "ground", "diode": "qtlp690c"}, (0.4, 8.0), 3.5),
        ("diode_nmos_var", {"gate_ref": "ground", "body": "ground", "diode": "lxhl_bw02"}, (0.4, 8.0), 4.5),
        ("diode_r_nmos", {"r_series": 100.0, "body": "ground"}, (0.4, 8.0), 2.5),
        ("diode_r_nmos", {"r_series": 1000.0, "body": "ground"}, (0.4, 8.0), 2.5),
        ("diode_pmos", {}, (0.4, 8.0), 2.5),
        ("mos_bsim4", {"body": "ground"}, (0.0, 1.0), 1.0),
        ("ota_pmos", {}, (3.9, 4.3), 1.0),          # cell E: theta 3.9 to 4.3 V is a tail current of 138 to 5.5 uA
    ]


__all__ = ["make_cell", "cell_cases"]
