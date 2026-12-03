"""ngspice's temperature model of the shipped DC cards, torch-free (task clln-temperature, 2026-10-11).

Everything the simulator does with `.options TEMP=T TNOM=27` to the diode and the Level-1 MOSFET parameters, transcribed from
ngspice 42 (`src/spicelib/devices/dio/diotemp.c` DIOtempUpdate and `mos1/mos1temp.c` MOS1temp, the patched build under
`the patched ngspice 42 source tree`), so the SPICE-free cells can be built at a temperature and agree with
ngspice at it (the parity gates of results/temperature/summary.md Part 0).

Diode (DIOtempUpdate; area 1, no TRS1/TRS2, no breakdown):
  vt = k T / q,  vte = N vt,
  IS(T) = IS exp( (T / TNOM - 1) EG / vte + (XTI / N) ln(T / TNOM) ),
  RS unchanged; the DC law keeps its form with vte(T) and IS(T) (cells/diode_nmos.diode_junction takes `vt`).
A card without EG and XTI gets ngspice's defaults EG 1.11 eV and XTI 3 (a silicon pn junction); the OnSemi 1N5817's own values are
EG 0.69, XTI 2 (spice_specs.DIODE_CARDS["1n5817_on_t"]).

Level-1 MOSFET (MOS1temp; type +1 for the nMOS):
  egfet(T) = 1.16 - 7.02e-4 T^2 / (T + 1108)   (the bandgap, eV),
  pbfact(T) = -2 vt (1.5 ln(T / 300.15) + q arg(T)),  arg(T) = -egfet(T) / (2 k T) + 1.1150877 / (2 k 300.15),
  KP(T) = KP (T / TNOM)^-1.5                       (the transconductance; mobility as T^-1.5),
  PHI(T) = (T / 300.15) (PHI - pbfact(TNOM)) / (TNOM / 300.15) + pbfact(T),
  VBI(T) = VTO - gamma sqrt(PHI) + 0.5 (egfet(TNOM) - egfet(T)) + 0.5 (PHI(T) - PHI),
  VTO(T) = VBI(T) + gamma sqrt(PHI(T)),
  IS_j(T) = IS_j exp(-egfet(T) / vt + egfet(TNOM) / vtnom)   (the bulk junctions),
and the load uses VBI(T), gamma and PHI(T) in the body-effect threshold (von = VBI + gamma sqrt(PHI(T) - vbs)), KP(T) in beta.
NOT modelled by the Level-1 card: the sheet resistance (rsh, no temperature coefficient: the series resistances are fixed), lambda and
gamma (constants), any subthreshold conduction (Level 1 has none, so the leakage growth with temperature that a real device shows is
absent), self-heating. Not modelled by the diode card: RS's coefficient, self-heating, the Schottky barrier's physics beyond EG and XTI.

`vt_at`, `diode_params_at` and `mos1_params_at` return the scaled parameter dicts; at TNOM they return the inputs unchanged (bit-identical
cells at 27 C). `temperature_options` lives in clln_edges/spice/options.py.
"""
from __future__ import annotations

import math
from typing import Dict

# ngspice const.h (ngspice 42): CONSTboltz, CHARGE, REFTEMP = 27 C in K, CONSTKoverQ = CONSTboltz / CHARGE
CONST_BOLTZ = 1.38064852e-23
CONST_CHARGE = 1.6021766208e-19
CONST_CTOK = 273.15
REFTEMP_K = 27.0 + CONST_CTOK
K_OVER_Q = CONST_BOLTZ / CONST_CHARGE          # 8.617333262e-5 to 10 digits (spice_specs.K_OVER_Q)
TNOM_C = 27.0
EG_DEFAULT = 1.11                              # diode model defaults (diomodel / dioset): activation energy (eV) and saturation-current exponent
XTI_DEFAULT = 3.0


def kelvin(temp_c: float) -> float:
    return float(temp_c) + CONST_CTOK


def vt_at(temp_c: float) -> float:
    """The thermal voltage k T / q at temp_c (ngspice: CONSTKoverQ * T)."""
    return K_OVER_Q * kelvin(temp_c)


def diode_is_factor(temp_c: float, n: float, eg: float = EG_DEFAULT, xti: float = XTI_DEFAULT, tnom_c: float = TNOM_C) -> float:
    """IS(T) / IS(TNOM) of the diode (diotemp.c: exp(arg1 + arg2))."""
    T, Tn = kelvin(temp_c), kelvin(tnom_c)
    vte = n * K_OVER_Q * T
    arg1 = (T / Tn - 1.0) * eg / vte
    arg2 = xti / n * math.log(T / Tn)
    return math.exp(arg1 + arg2)


def diode_params_at(d: Dict[str, float], temp_c: float, tnom_c: float = TNOM_C) -> Dict[str, float]:
    """The diode card's DC parameters at temp_c: IS scaled (EG and XTI from the card, ngspice's defaults when absent), N and RS unchanged;
    `vt` carries the thermal voltage the junction law must use. At tnom_c the dict is the input plus `vt` (no scaling applied)."""
    out = dict(d)
    out["vt"] = vt_at(temp_c)
    out["temp_c"] = float(temp_c)
    if float(temp_c) == float(tnom_c):
        return out
    eg = float(d.get("eg", EG_DEFAULT)); xti = float(d.get("xti", XTI_DEFAULT))
    out["is_"] = float(d["is_"]) * diode_is_factor(temp_c, float(d["n"]), eg, xti, tnom_c)
    return out


def _egfet(T: float) -> float:
    return 1.16 - (7.02e-4 * T * T) / (T + 1108.0)


def _pbfact(T: float) -> float:
    vt = T * K_OVER_Q
    kt = T * CONST_BOLTZ
    arg = -_egfet(T) / (kt + kt) + 1.1150877 / (CONST_BOLTZ * (REFTEMP_K + REFTEMP_K))
    return -2.0 * vt * (1.5 * math.log(T / REFTEMP_K) + CONST_CHARGE * arg)


def mos1_params_at(p: Dict[str, float], temp_c: float, tnom_c: float = TNOM_C, mos_type: int = 1) -> Dict[str, float]:
    """The Level-1 card at temp_c (mos1temp.c): vto -> VTO(T), kp -> KP(T), phi -> PHI(T), is_ -> IS_j(T); gamma, lambda_, rsh, l, w,
    nrd, nrs unchanged; `vt` the thermal voltage. At tnom_c the dict is the input plus `vt`."""
    out = dict(p)
    out["vt"] = vt_at(temp_c)
    out["temp_c"] = float(temp_c)
    if float(temp_c) == float(tnom_c):
        return out
    T, Tn = kelvin(temp_c), kelvin(tnom_c)
    vt, vtnom = T * K_OVER_Q, Tn * K_OVER_Q
    fact1, fact2 = Tn / REFTEMP_K, T / REFTEMP_K
    egfet1, egfet = _egfet(Tn), _egfet(T)
    pbfact1, pbfact = _pbfact(Tn), _pbfact(T)
    ratio = T / Tn
    ratio4 = ratio * math.sqrt(ratio)
    phi, vto, gamma = float(p["phi"]), float(p["vto"]), float(p["gamma"])
    phio = (phi - pbfact1) / fact1
    t_phi = fact2 * phio + pbfact
    t_vbi = vto - mos_type * gamma * math.sqrt(phi) + 0.5 * (egfet1 - egfet) + mos_type * 0.5 * (t_phi - phi)
    t_vto = t_vbi + mos_type * gamma * math.sqrt(t_phi)
    out["kp"] = float(p["kp"]) / ratio4
    out["phi"] = t_phi
    out["vto"] = t_vto
    if "is_" in p:
        out["is_"] = float(p["is_"]) * math.exp(-egfet / vt + egfet1 / vtnom)
    return out


def summary(temp_c: float, d: Dict[str, float], p: Dict[str, float]) -> Dict[str, float]:
    """A small record of what the scaling did at temp_c (for declared.json and the summary tables)."""
    dt, pt = diode_params_at(d, temp_c), mos1_params_at(p, temp_c)
    return dict(temp_c=float(temp_c), vt=dt["vt"], diode_is=dt["is_"], diode_is_factor=dt["is_"] / float(d["is_"]), diode_eg=float(d.get("eg", EG_DEFAULT)),
                diode_xti=float(d.get("xti", XTI_DEFAULT)), nmos_vto=pt["vto"], nmos_kp=pt["kp"], nmos_phi=pt["phi"], nmos_is=pt.get("is_"),
                nmos_vto_shift_mV=(pt["vto"] - float(p["vto"])) * 1e3, nmos_kp_factor=pt["kp"] / float(p["kp"]))
