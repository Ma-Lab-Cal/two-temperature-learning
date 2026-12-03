# Ordering and dissipation in two-temperature learning machines

Code and data for the manuscript *"Ordering and dissipation in two-temperature learning machines"* (P. Pandey, 2026, submitted).
The repository holds the simulation package and the drivers of the experiments in the paper, and the scripts and stored data
that regenerate every figure of the paper and its Supplementary Information.

## Install

Python 3.11:

```
conda env create -f code/environment.yml && conda activate two-temp
# or: python3.11 -m venv .venv && . .venv/bin/activate
#     pip install --extra-index-url https://download.pytorch.org/whl/cpu -r code/requirements.txt
```

The figure scripts also use `pypdf`, `pdftoppm` (poppler), `tectonic` (some pages are assembled with a small LaTeX picture) and the
Open Sans font (`OpenSans-*.ttf` in `~/.local/share/fonts/`; without it matplotlib falls back to DejaVu Sans).

## Figures

```
python figures/make_all.py                # every figure, about a minute on one core
python figures/make_all.py fig4_heat      # one script
```

Each script writes `figures/out_v7/<file>.pdf` and a PNG. The scripts read only the stored files in `data/`; nothing is retrained.
The shared style is `figures/v7/style_final.py` (with the base modules `style_*.py` beside it); `figures/v6/` holds helper modules the
scripts import.

| figure | file | script (`figures/v7/`) | data read (`data/`) |
|---|---|---|---|
| Fig. 1 | `fig1_concept.pdf` | `fig1_run.py` (drawings `fig1_fig12.py`) | `v8_logistic/run_m14_rbm_y1.npz`, `v8_logistic/curves/mnist14_rbm_y1_nh784_s{0,1,2}.csv.gz`, `v8_logistic/train_curves.json` |
| Fig. 2 | `fig3_ownsize.pdf` | `fig3_gain_law_size.py` | `v8_logistic/general2t_curves.json`, `v8_logistic/own_size.json`, `v8_logistic/curves/mnist14_rbm_y{0p25,1,4}_nh784_s{0,1,2}.csv.gz` |
| Fig. 3 | `fig4_heat.pdf` | `fig4_heat.py` | `v8_logistic/run_m14_rbm_y1.npz`, `v8_logistic/scan_m14_rbm_y1.npz`, `v8_logistic/heat_theory.json` |
| Fig. 4 | `fig5_circuit.pdf` | `fig5_circuit.py` | `new/e4_fig5/running_example_circuit.npz`, `new/e4_rkm_part3/{running_example,wired_tau}.json`, `v6/foundry_t32.json` |
| Fig. 5 | `fig5_predictions.pdf` | `fig5_predictions.py` | `new/e4_fig5/final_predictor_rbm.json` |
| Fig. 6 | `fig7_design.pdf` | `fig7_design.py` | `new/e4_design_rule/{ed_design_rule,scored_gen}.json` |
| SI | `si_mf_class.pdf` | `si_mf_class_v7.py` (with `figures/v6/mf_class/figs.py`) | `e4_mf_class/{fss_summary,protocol_bias,tl_exponents}.json`, `e4_mf_class/fss/*.json` (36 files) |
| SI | `si_collapse_swap.pdf` | `si_collapse_swap.py` | `v52/general2t_curves.json`, `src/results/{e4_fss_prl,e4_fss_realpanel,e4_fss_mnist28_pair,e4_rkm_reseed}/analysis.json` |
| SI | `si_generality.pdf` | `si_generality.py` | `v52/general2t_curves.json`, `v52/m28_peaks.json`, `new/e4_rkm_part3/wired_tau.json` |
| SI | `si_heat_theory.pdf` | `si_heat_theory.py` | `new/e4_heat_theory/{scan_lg,kink_49,kink_196,kink_784,kink_summary,steps2}.json` |
| SI | `si_conduction.pdf` | `si_conduction.py` | `new/e4_heat_theory/scan_lg.json` |
| SI | `si_kink.pdf` | `si_kink.py` | `new/e4_heat_theory/grid_kink.json` |
| SI | `si_fashion.pdf` | `si_fashion.py` | `v52/fashion_rbm_t.npz`, `v6/cascade.json`, `v6/cascade_flips.json` |
| SI | `si_circuit.pdf` | `si_circuit.py` | `new/e4_rkm_part3/{running_example,own_size,fdr_mixing}.json`, `new/e4_rkm_part3/fashion_staircase/analysis.json`, `v52/{circuit_curves,circuit_directions,fashion_staircase_curves}.npz` |
| SI | `si_design_rule.pdf` | `si_design_rule.py` | `new/e4_design_rule/{ed_design_rule,scored_gen}.json` |
| SI | `si_blind.pdf` | `si_blind.py` | `new/e4_fig5/final_predictor_rkm.json` |
| SI | `si_design_gd.pdf` | `si_design_gd.py` | `design_gd/{gd_theory,sim_rows}.json` |

Machines: `data/v8_logistic` holds the logistic two-temperature RBM (196 visible by 784 hidden, 14 x 14 MNIST) of Figs. 1 to 3;
`data/v52` the probit grid and the circuit runs, where the arm `rbm_y1` is the probit two-temperature RBM at the circuit's temperatures.
The data files are compact extracts (curves, peaks, predictions and analysis summaries) of the simulation runs; the raw per-run
records are not included.

## Experiments

Run from `code/` (it is the import root). Results go to `$CLLN_EDGES_RESULTS/<experiment>/` (default `code/results/`); set
`OMP_NUM_THREADS` to pin threads. MNIST is read from `~/.keras/datasets/mnist.npz`, Fashion-MNIST from
`$CLLN_EDGES_DATASETS/fashion_mnist/raw/` (the four Zalando `.gz` files). Everything runs on a CPU; the transistor-level check also
needs PySpice 1.5 and ngspice (in `code/environment.yml`). The `experiments/` drivers list their subcommands with `--help`
(`declare | run | analyze | figures`, where `declare` writes the run plan before the first row).

| experiment | code |
|---|---|
| simulation package: two-temperature RBM and RKM samplers, training rules, observables, SPICE cells | `code/clln_edges/` |
| RKM simulator and its theory | `code/experiments/e4_rkm.py`, `e4_rkm_theory.py`, `e4_rkm_noneq.py` |
| two-temperature RBM training on MNIST, the general grid and its variations | `code/experiments/e4_general_2t.py` (with `e4_layer_asymmetry.py`), `code/runs/logistic/e4log.py` (logistic machine; `make_v8_logistic.py` and `compute_train_curves.py` write `data/v8_logistic`), `code/runs/rkm_runs/` (probit grid and circuit runs, running example, wiring temperatures, own-size peaks, mixing check, Fashion-MNIST staircase) |
| per-layer finite-size scaling | `code/experiments/e4_fss_prl.py`, `e4_fss_realpanel.py`, `e4_fss_mnist28_pair.py`, `e4_rkm_reseed.py`; `code/runs/mf_class/` (mean-field class scans) |
| heat-flow theory, conduction law and kink | `code/runs/heat_theory/` |
| theory predictor and the comparison with simulation | `code/runs/predictor/predict.py` (with `pred_theory.py` and the flow modules), training rows `code/experiments/pred_train.py`; the comparison is `figures/v7/fig5_predictions.py` and `si_blind.py` |
| feature cascade on Fashion-MNIST | `code/runs/cascade/` |
| design rule and gradient-based design | `code/runs/design_rule/`, `code/runs/design_gd/gd.py` |
| transistor-level check | `code/runs/transistor/` (StrongARM-latch comparators on the IHP SG13G2 models, ngspice; `run_row.py` runs a row, `analysis_t32.py` writes the data of Fig. 4e), with `code/experiments/e4_rkm_physical.py`, `e4_rkm_physical_2.py` and `code/clln_edges/spice/` |

Smoke test: `cd code && python -m pytest -q tests/`.

## License

MIT (see `LICENSE`).
