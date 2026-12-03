"""Check of the field chain against the full Gibbs sampler of the machine itself (no training): W = W0 + theta xi_hat eta0^T with the learned
biases a = (H_v / (sqrt(2/pi) g_v)) xi, b = (H_h / (sqrt(2/pi) g_h)) eta (eta = sqrt(N_h) eta0), at the (theta, H_v, H_h) of the predicted
trajectory; the rows' measurement (128 data-started chains, 300 sweeps, 75 discarded, connected chi along the top singular pair of W).
Usage: python th_fullsim.py OUT.json MACHINE SEED [nobias]"""
import json, math, sys, time
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
CODE = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(CODE))
from clln_edges import rkm
from experiments import pred_data as BD
from pred_kappa import eta_kappa
from th_learn import Learner
from th_chain import FieldChain
from th_dev import machine_inputs, MACH, RATE, DATA
K = math.sqrt(2 / math.pi)


def full_measure(model, X, U1, V1, gen, n_chains=128, n_sweeps=300, burn=75, logistic=False):
    idx = torch.randint(0, X.shape[0], (n_chains,), generator=gen); x = X[idx].clone(); mv, mh = [], []
    for t in range(n_sweeps):
        if logistic:
            ph = torch.sigmoid(2 * K * model.field_h(x)); y = 2 * (torch.rand(ph.shape, generator=gen, dtype=ph.dtype) < ph).to(x.dtype) - 1
            pv = torch.sigmoid(2 * K * model.field_v(y)); x = 2 * (torch.rand(pv.shape, generator=gen, dtype=pv.dtype) < pv).to(x.dtype) - 1
        else:
            y = model.sample_h(x, gen); x = model.sample_v(y, gen)
        if t >= burn:
            mv.append((x @ U1).numpy()); mh.append((y @ V1).numpy())
    mv = np.array(mv); mh = np.array(mh)
    return dict(chi_v=float((mv ** 2).mean() - np.abs(mv).mean() ** 2), chi_h=float((mh ** 2).mean() - np.abs(mh).mean() ** 2), m2_v=float((mv ** 2).mean() / model.n_v), m2_h=float((mh ** 2).mean() / model.n_h))


def main():
    out, name, seed = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]); nobias = len(sys.argv) > 4
    torch.set_num_threads(1); m = MACH[name]
    W0, gh, gv, circ = machine_inputs(m, seed); assert circ is None
    S = np.load(DATA / f"{m['dataset']}.npz")["spins"]; xi, _ = BD.visible_pattern(S); m0 = S @ xi / m["n_v"]
    eta = eta_kappa(m["n_h"], 2.393)
    L = Learner(m["law"], m["n_v"], m["n_h"], m["tau"], m["V_h"], m["V_v"], gh, gv, W0, RATE, S, xi, eta)
    tr = L.run(40000, dt=10, reps=2, seed=seed, w_stop=1.36)
    model = rkm.ProbitRBM(m["n_v"], m["n_h"], 1e-3, seed, 0.1); model.set_betas(0.1 * m["y"], 0.1 / m["y"])
    X = torch.tensor(S, dtype=torch.float32); gen = torch.Generator().manual_seed(5 + seed)
    pc = FieldChain(m["law"], m["n_v"], m["n_h"], m["tau"], m["V_h"], m["V_v"], xi, eta, var="marg"); rng = np.random.default_rng(seed)
    rows = []
    for wt in np.arange(1.00, 1.34, 0.01):
        i = int(np.argmin(abs(tr["w"] - wt))); th, Hv, Hh = tr["theta"][i], tr["Hv"][i], tr["Hh"][i]
        if nobias:
            Hv = Hh = 0.0
        W = W0 + th * np.outer(L.xh, L.eta0)
        model.W = torch.tensor(W, dtype=torch.float32); model.a = torch.tensor(Hv / (K * gv) * xi, dtype=torch.float32)
        model.b = torch.tensor(Hh / (K * gh) * math.sqrt(m["n_h"]) * L.eta0, dtype=torch.float32)
        Uu, sv, Vt = np.linalg.svd(W, full_matrices=False); u1 = Uu[:, 0] * np.sign(Uu[:, 0] @ xi); v1 = Vt[0] * np.sign(Uu[:, 0] @ xi)
        w = K * math.sqrt(gh * gv) * sv[0]
        fs = [full_measure(model, X, torch.tensor(u1, dtype=torch.float32), torch.tensor(v1, dtype=torch.float32), gen, logistic=m["law"] == "logistic") for _ in range(8)]
        x0 = rng.choice(m0, 128 * 8); o = pc.measure_f(w, Hv, Hh, x0, reps=8, rng=rng)
        rows.append(dict(w=w, theta=th, Hv=Hv, Hh=Hh, full_chi_v=[f["chi_v"] for f in fs], full_chi_h=[f["chi_h"] for f in fs], full_m2_v=[f["m2_v"] for f in fs],
                         full_m2_h=[f["m2_h"] for f in fs], chain_chi_v=o["chi_v"].tolist(), chain_chi_h=o["chi_h"].tolist(), chain_m2_v=o["m2_v"].tolist(), chain_m2_h=o["m2_h"].tolist(),
                         align=float(abs(u1 @ xi) / math.sqrt(m["n_v"]))))
        r = rows[-1]
        print(f"{name}:{seed} w {w:.4f} Hv {Hv:.4f} Hh {Hh:.4f} chi_v full {np.mean(r['full_chi_v']):.3f} chain {np.mean(r['chain_chi_v']):.3f}  chi_h full {np.mean(r['full_chi_h']):.3f} chain {np.mean(r['chain_chi_h']):.3f}  m2v {np.mean(r['full_m2_v']):.4f} {np.mean(r['chain_m2_v']):.4f} align {r['align']:.3f}", flush=True)
    res = json.load(open(out)) if out.exists() else {}; res[f"{name}:{seed}{':nobias' if nobias else ''}"] = rows; json.dump(res, open(out, "w"))


if __name__ == "__main__":
    main()
