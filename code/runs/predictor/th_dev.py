"""Development evaluation of the revised predictor on the first held-out set (now development data; NOT held-out validation).
Usage: python th_dev.py OUT.json H03:0 H03:1 ...   (machine:seed; the seed fixes W0 exactly as the training row drew it)"""
import json, math, sys, time
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
CODE = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(CODE))
DATA = CODE.parent / "data"
from clln_edges import rkm
from clln_edges import rkm_noneq as Q
import th_predict as P
MACH = json.load(open(HERE / "pred_machines.json")); RATE = 1.2750000000000003e-06
import os; VERSION = int(os.environ.get("E4THP_VERSION", "2")); FREEZE = os.environ.get("E4THP_FREEZE", "0") == "1"


def machine_inputs(m, seed):
    """(W0, g_h, g_v, circuit) exactly as the training row draws them (pred_predict.init_W)."""
    if m["circuit"]:
        from experiments import e4_rkm_collapse as C
        mod = C.make_rkm(m["n_v"], m["n_h"], seed, "cpu", dict(C.SETTING)); ch = Q.chain_of(mod)
        return ch.W.double().numpy(), float(ch.gain_h().mean()), float(ch.gain_v().mean()), dict(beta=ch.beta, g_leak=ch.g_leak)
    mod = rkm.ProbitRBM(m["n_v"], m["n_h"], 1e-3, seed, 0.1); mod.set_betas(0.1 * m["y"], 0.1 / m["y"])
    return mod.W.double().numpy(), mod.g_h, mod.g_v, None


def main():
    out = Path(sys.argv[1]); res = json.load(open(out)) if out.exists() else {}
    torch.set_num_threads(1)
    for job in sys.argv[2:]:
        name, seed = job.split(":"); seed = int(seed); m = MACH[name]; t0 = time.time()
        if f"{name}:{seed}" in res:
            continue
        W0, gh, gv, circ = machine_inputs(m, seed)
        S = np.load(DATA / f"{m['dataset']}.npz")["spins"]
        if VERSION == 2:
            Vc = None
            if os.environ.get("E4THP_VCHAIN", "nominal") == "nominal":
                lam2 = np.linalg.svd(W0, compute_uv=False) ** 2; K2 = 2 / math.pi
                Vc = (K2 * gh * gh * lam2.sum() / m["n_h"], K2 * gv * gv * lam2.sum() / m["n_v"])
            r = P.predict2(m["law"], m["n_v"], m["n_h"], m["tau"], m["V_h"], m["V_v"], W0, gh, gv, RATE, S, circuit=circ, seed=seed, V_chain=Vc, ablation=(seed == 0) and not FREEZE, freeze_bias=FREEZE)
        else:
            r = P.predict(m["law"], m["n_v"], m["n_h"], m["tau"], m["V_h"], m["V_v"], W0, gh, gv, RATE, S, circuit=circ, seed=seed)
        r["seconds"] = time.time() - t0; res[f"{name}:{seed}"] = r
        print(f"{name}:{seed} w* {r['w_peak']:.4f} ({r.get('w_peak_nobias', float('nan')):.4f}) chi_v {r['chi_v']:.3f} chi_h {r['chi_h']:.3f} t* {r['t_peak']:.0f} kink {r['w_kink']:.4f} ({r.get('w_kink_nobias', float('nan')):.4f}) kurt_h {r.get('kurt_h_peak', float('nan')):.3f} "
              f"(w_c nom {r['w_c_nominal']:.4f} sc {r['w_c_sc']:.4f}) Hv {r['Hv_peak']:.4f} Hh {r['Hh_peak']:.4f} {r['seconds']:.0f}s", flush=True)
        json.dump(res, open(out, "w"))


if __name__ == "__main__":
    main()
