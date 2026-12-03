"""Development check (D01 shape only): sensitivity of the first-transition predictions to the hidden pattern's fourth moment.
The hidden pattern family eta = erf(b z) / norm with z the Gaussian quantiles; b set so that <eta^4> = kappa (kappa 3 = Gaussian)."""
import json, sys
from pathlib import Path
import numpy as np
from scipy import special, optimize
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pred_theory as T, pred_data as D


def eta_kappa(n_h, k):
    z = D.hidden_pattern(n_h)
    if k >= 2.999:
        return z
    kurt = lambda b: (lambda e: (e ** 4).mean() / (e ** 2).mean() ** 2)(special.erf(b * z))
    b = optimize.brentq(lambda b: kurt(b) - k, 1e-3, 20)
    e = special.erf(b * z); return e / np.sqrt((e ** 2).mean())


if __name__ == "__main__":
    S = np.load(Path(__file__).resolve().parents[2] / "data" / "mnist14.npz")["spins"]; xi, u = D.visible_pattern(S); m0 = S @ xi / 196
    out = {}
    for k in (3.0, 2.6, 2.4, 2.2, 2.0):
        r = T.transition("probit", 196, 784, 2.0, 0.1, 0.1, xi, eta_kappa(784, k), m0, np.arange(0.95, 1.40, 0.001), reps=12, var="marg")
        out[str(k)] = {kk: v for kk, v in r.items() if kk != "curves"}
        print(k, "chi_v %.3f chi_h %.3f ratio %.3f w %.4f s02 %.3f" % (r["chi_v"], r["chi_h"], r["ratio"], r["w_peak"], r["s_e02"]), flush=True)
    json.dump(out, open(Path(__file__).resolve().parents[2] / "kappa_dev.json", "w"), indent=1)
