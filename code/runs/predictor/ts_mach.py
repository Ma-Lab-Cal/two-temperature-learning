"""Task e4-th-slope: a held-out or development machine's initial couplings, gains and data, built exactly as the training row builds them
(pred_predict.init_W and rkm.ProbitRBM.set_betas), plus the a-priori patterns."""
import json, math, sys
from pathlib import Path
import numpy as np
import os
# a work tree: WORK/code = context/code with the general-2t branch overlaid and the pred_*.py files in experiments/, WORK/data = the pred datasets
WORK = Path(os.environ.get("E4TS_WORK", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(WORK / "code")); sys.path.insert(0, str(WORK / "code" / "experiments"))
from clln_edges import rkm  # noqa
from clln_edges import rkm_noneq as RQ  # noqa
from experiments import pred_data as BD  # noqa
MACH = json.load(open(WORK / "code" / "experiments" / "pred_machines.json"))
SQ2PI = math.sqrt(2 / math.pi)


def machine(name, seed):
    m = dict(MACH[name]); nv, nh = m["n_v"], m["n_h"]
    S = np.load(WORK / "data" / f"{m['dataset']}.npz")["spins"]
    xi, u = BD.visible_pattern(S)
    if m["circuit"]:
        from experiments import e4_rkm_collapse as C
        mod = C.make_rkm(nv, nh, seed, "cpu", dict(C.SETTING)); ch = RQ.chain_of(mod)
        W = ch.W.numpy().copy(); a = ch.a.numpy().copy(); b = ch.b.numpy().copy()
        k_h = ch.gain_h().numpy(); k_v = ch.gain_v().numpy()
        law = "probit"; extra = dict(beta=ch.beta, g_leak=ch.g_leak)
    else:
        mod = rkm.ProbitRBM(nv, nh, 1e-3, seed, 0.1); mod.set_betas(0.1 * m["y"], 0.1 / m["y"])
        W = mod.W.double().numpy().copy(); a = np.zeros(nv); b = np.zeros(nh)
        law = m["law"]
        if law == "logistic":
            k_h = np.full(nh, SQ2PI * mod.g_h); k_v = np.full(nv, SQ2PI * mod.g_v)     # LogisticChain(beta = K g)
        else:
            k_h = np.full(nh, mod.g_h); k_v = np.full(nv, mod.g_v)
        extra = dict(g_h=mod.g_h, g_v=mod.g_v)
    return dict(spec=m, W=W, a=a, b=b, k_h=k_h, k_v=k_v, law=law, spins=S, xi=xi, u=u, **extra)


def unit_beta(law, k):
    return np.asarray(k) if law == "logistic" else SQ2PI * np.asarray(k)


def circuit_gains(W, a, b, beta=0.1, g_leak=1e-4):
    nv, nh = W.shape
    return math.sqrt(beta * nv) / (np.abs(W).sum(0) + np.abs(b) + g_leak), math.sqrt(beta * nh) / (np.abs(W).sum(1) + np.abs(a) + g_leak)
