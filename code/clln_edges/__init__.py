"""clln_edges: interaction-nonlinear edge cells for contrastive local learning networks.

Package layout (see AGENTS.md): graph.py (numpy, torch-free), cells/ (torch laws plus
torch-free spice specs), solver.py (batched damped Newton with the IFT hook), clamps.py,
rules.py, data.py, spice/ (netlist emitter, load-once runner, torch-free worker and trainer,
parity harness, surface tabulation).
"""
__version__ = "0.1.0"
