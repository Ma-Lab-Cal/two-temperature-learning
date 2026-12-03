"""Regenerate every figure of the paper from the stored data in data/.

Run from the repository root:  python figures/make_all.py              (all figures)
                                python figures/make_all.py fig4_heat    (one script, by name)
Each script writes figures/out_v7/<figure>.pdf and a PNG beside it, and its panels to figures/out_v7/panels/.
"""
import subprocess
import sys
from pathlib import Path

V7 = Path(__file__).resolve().parent / "v7"
SCRIPTS = [
    "fig1_run",            # Fig. 1  fig1_concept.pdf
    "fig3_gain_law_size",  # Fig. 2  fig3_ownsize.pdf
    "fig4_heat",           # Fig. 3  fig4_heat.pdf
    "fig5_circuit",        # Fig. 4  fig5_circuit.pdf
    "fig5_predictions",    # Fig. 5  fig5_predictions.pdf
    "fig7_design",         # Fig. 6  fig7_design.pdf
    "si_mf_class_v7",      # Supplementary figures, in the order of the Supplementary Information
    "si_collapse_swap",
    "si_generality",
    "si_heat_theory",
    "si_conduction",
    "si_kink",
    "si_fashion",
    "si_circuit",
    "si_design_rule",
    "si_blind",
    "si_design_gd",
]


def main():
    only = {a.removesuffix(".py") for a in sys.argv[1:]}
    (V7 / "_numbers").mkdir(exist_ok=True)
    (V7.parent / "out_v7" / "panels").mkdir(parents=True, exist_ok=True)
    bad = []
    for s in SCRIPTS:
        if only and s not in only:
            continue
        print("== figures/v7/%s.py" % s, flush=True)
        if subprocess.run([sys.executable, s + ".py"], cwd=V7).returncode:
            bad.append(s)
    print("failed: " + ", ".join(bad) if bad else "figures written to figures/out_v7/")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
