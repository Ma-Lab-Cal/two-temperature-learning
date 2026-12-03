"""Copy column-reduced training curves of the general-2t runs (circuit arm `paper` and the two-temperature RBM arms)
from the unlanded branch scout/clln-e4-general-2t of clln-edges (read-only, via git show) into
results/general2t_curves/<run>.csv.gz, with config.json and eval.json beside them. Provenance: results/general2t_curves/SOURCE.json."""
import gzip, io, json, os, subprocess, sys
from pathlib import Path
import pandas as pd
REPO = os.environ.get("CLLN_EDGES_ROOT", str(Path(__file__).resolve().parents[2]))
BR = "scout/clln-e4-general-2t"
OUT = Path(__file__).resolve().parents[1] / "results" / "general2t_curves"
COLS = ["step", "weff_u1", "mode1_weff", "sv1", "chi_u1", "chiabs_u1", "chih_u1", "chiabsh_u1", "binder_u1", "binderh_u1",
        "m2_u1", "m4_u1", "mabs_u1", "m2h_u1", "mabsh_u1", "tau_u1", "gain_h_mean", "gain_v_mean", "gain_h_cv", "gain_v_cv",
        "beta_lin_h", "beta_lin_v", "M_h_mean", "M_v_mean", "sig_sigma_per_spin", "sig_sigma_per_spin_se", "sig_sigma_lin",
        "sig_sigma_lin_se", "sig_sigma_lin_cv", "sig_sigma_cv", "sig_sigma_nl_cv", "sig_dE_h", "sig_n_spins", "flips_per_sweep", "e_tot", "e_p1", "bf_count", "unif_g_h", "unif_g_v",
        "unif_sigma_per_spin", "unif_e_tot", "recon_loglik_per_spin", "w_rms", "q_h", "q_v"]
sha = subprocess.check_output(["git", "-C", REPO, "rev-parse", BR], text=True).strip()
names = subprocess.check_output(["git", "-C", REPO, "ls-tree", "--name-only", f"{BR}:results/e4_general_2t/runs"], text=True).split()
OUT.mkdir(parents=True, exist_ok=True)
keep = [n for n in names if n.startswith(("mnist14_", "mnist7_"))]
for n in keep:
    base = f"results/e4_general_2t/runs/{n}"
    raw = subprocess.check_output(["git", "-C", REPO, "show", f"{sha}:{base}/metrics.csv"])
    df = pd.read_csv(io.BytesIO(raw))
    cols = [c for c in COLS if c in df.columns]
    df[cols].to_csv(OUT / f"{n}.csv.gz", index=False, compression="gzip")
    for f in ("config.json", "eval.json"):
        try:
            b = subprocess.check_output(["git", "-C", REPO, "show", f"{sha}:{base}/{f}"], stderr=subprocess.DEVNULL)
            (OUT / f"{n}.{f}").write_bytes(b)
        except subprocess.CalledProcessError:
            pass
json.dump(dict(repo=REPO, branch=BR, commit=sha, path="results/e4_general_2t/runs/*/metrics.csv", columns=COLS, runs=keep),
          open(OUT / "SOURCE.json", "w"), indent=1)
print(len(keep), "runs", sha)
