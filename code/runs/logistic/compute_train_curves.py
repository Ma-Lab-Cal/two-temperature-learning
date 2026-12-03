"""Training curves of the logistic MNIST machine (196 x 784, tau = 2, seeds 0 to 2) from the runs' own stored coupling checkpoints
(viz/m14_h784_rbm_y1_s<seed>_W.npz of the v8_logistic work directory: W, a, b at 201 updates from 0 to 30000).
Per checkpoint (updates 4 to 3000, about 40 of them):
  ce      reconstruction cross-entropy per pixel, -mean_i log P(v_i = data_i | h), h sampled once from P(h | data) (one Gibbs half round trip)
  err     reconstruction error per pixel: fraction of pixels where v' differs from the data, v' sampled from P(v | h) (one full Gibbs round trip)
  on the machine's own 6000-image training subset ("train") and on the 6000 held-out validation images ("test") at the same binarization.
  probe   linear-probe accuracy: multinomial logistic regression on the hidden-layer means <h | v> = tanh(kappa g_h (v W + b)), fit on 10,000
          training-pool images, tested on 2,000 held-out validation images; also train accuracy; and the same probe on the raw pixels (reference).
Conditionals of the logistic machine (papers/data/v8_logistic/code/e4log.py LogitRBM): P(h=+1|v) = sigmoid(2 kappa g_h (vW+b)),
P(v=+1|h) = sigmoid(2 kappa g_v (W h + a)), g_h, g_v from the run config (curves/<run>.config.json)."""
import json, math, sys, time
from pathlib import Path
import numpy as np
if sys.argv[1] == "merge":
    R = [json.load(open(Path(sys.argv[2]) / f"train_curves_s{s}.json")) for s in (0, 1, 2)]
    assert all(r["step"] == R[0]["step"] for r in R), "seeds evaluated at different updates"
    out = dict(source=__doc__, machine="logistic MNIST 196 x 784, tau = 2, arm rbm_y1, seeds 0 1 2", step=R[0]["step"], seeds=R)
    json.dump(out, open(Path(__file__).resolve().parent / "data" / "train_curves_logistic.json", "w"), indent=1)
    sys.exit(0)
import torch
sys.path[:0] = [sys.argv[1], sys.argv[1] + "/experiments"]
import e4_layer_asymmetry as LA
from clln_edges import data as cd
torch.set_num_threads(int(sys.argv[4]) if len(sys.argv) > 4 else 8)
seed = int(sys.argv[2]); V = sys.argv[3]
KAPPA = math.sqrt(2 / math.pi)
L = "papers/data/v8_logistic"
cfg = json.load(open(f"{L}/curves/mnist14_rbm_y1_nh784_s{seed}.config.json"))["config"]["general_2t"]
gh, gv = cfg["g_h"], cfg["g_v"]
E = LA.eval_data("mnist14")
Xtr, Xte = torch.tensor(E["S"], dtype=torch.float64), torch.tensor(E["Sv"], dtype=torch.float64)
d = cd.load_images("mnist", pool=2)
pool = np.setdiff1d(np.asarray(d.train_pool), np.asarray(d.val_indices))
rng = np.random.default_rng(12345)
ip = rng.choice(pool, 10000, replace=False)
xp = torch.tensor(np.where(np.asarray(d[0])[ip] > 0.5, 1.0, -1.0)); yp = torch.tensor(np.asarray(d[1])[ip]).long()
iv = rng.choice(len(E["yv"]), 2000, replace=False)
xq = Xte[iv]; yq = torch.tensor(np.asarray(E["yv"])[iv]).long()
Z = np.load(f"{V}/m14_h784_rbm_y1_s{seed}_W.npz")
steps = Z["steps"]
sel = [i for i, s in enumerate(steps) if 4 <= s <= 3000]
sel = sorted(set(sel[int(np.argmin(np.abs(np.log(steps[sel]) - np.log(t))))] for t in np.geomspace(4, 3000, 48)))   # log-spaced, nearest stored

def probe(ftr, ytr, fte, yte, iters=150, l2=1e-3):
    mu, sd = ftr.mean(0), ftr.std(0) + 1e-6
    ftr, fte = (ftr - mu) / sd, (fte - mu) / sd
    Wc = torch.zeros(ftr.shape[1], 10, dtype=ftr.dtype, requires_grad=True); bc = torch.zeros(10, dtype=ftr.dtype, requires_grad=True)
    opt = torch.optim.LBFGS([Wc, bc], lr=1, max_iter=iters, history_size=20, line_search_fn="strong_wolfe")
    def clo():
        opt.zero_grad(); loss = torch.nn.functional.cross_entropy(ftr @ Wc + bc, ytr) + l2 * (Wc ** 2).sum(); loss.backward(); return loss
    opt.step(clo)
    with torch.no_grad():
        return float(((ftr @ Wc + bc).argmax(1) == ytr).double().mean()), float(((fte @ Wc + bc).argmax(1) == yte).double().mean())

g = torch.Generator().manual_seed(1000 + seed)
def recon(X, W, a, b):
    ph = torch.sigmoid(2 * KAPPA * gh * (X @ W + b))
    h = 2 * (torch.rand(ph.shape, generator=g, dtype=X.dtype) < ph).to(X.dtype) - 1
    u = 2 * KAPPA * gv * (h @ W.T + a)
    ce = float(torch.nn.functional.softplus(-X * u).mean())            # -log sigmoid(x u) for x = +-1
    pv = torch.sigmoid(u)
    v = 2 * (torch.rand(pv.shape, generator=g, dtype=X.dtype) < pv).to(X.dtype) - 1
    return ce, float((v != X).double().mean())

out = dict(seed=seed, step=[], ce_train=[], ce_test=[], err_train=[], err_test=[], probe_train=[], probe_test=[])
px = probe(xp, yp, xq, yq); out["pixel_probe_train"], out["pixel_probe_test"] = px
t0 = time.time()
for i in sel:
    W = torch.tensor(Z["W"][i], dtype=torch.float64); a = torch.tensor(Z["a"][i], dtype=torch.float64); b = torch.tensor(Z["b"][i], dtype=torch.float64)
    c1, e1 = recon(Xtr, W, a, b); c2, e2 = recon(Xte, W, a, b)
    p1, p2 = probe(torch.tanh(KAPPA * gh * (xp @ W + b)), yp, torch.tanh(KAPPA * gh * (xq @ W + b)), yq)
    for k, v in zip(("step", "ce_train", "ce_test", "err_train", "err_test", "probe_train", "probe_test"), (int(steps[i]), c1, c2, e1, e2, p1, p2)):
        out[k].append(v)
    print(seed, int(steps[i]), "ce %.4f %.4f err %.4f %.4f probe %.3f %.3f  %.0fs" % (c1, c2, e1, e2, p1, p2, time.time() - t0), flush=True)
json.dump(out, open(f"{sys.argv[5]}/train_curves_s{seed}.json", "w"), indent=1)
# Usage (about 4 min for three seeds in parallel on 32 cores):
#   S=<scratch copy of context/code with branches/scout/clln-e4-general-2t overlaid>; V=<v8_logistic work dir>/viz
#   for s in 0 1 2; do (cd $S && python compute_train_curves.py $S $s $V 10 <outdir>) & done; wait
#   python compute_train_curves.py merge <outdir>    -> papers/figures/v7/data/train_curves_logistic.json
