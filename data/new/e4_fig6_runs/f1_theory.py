"""w_edge1, s0, c* and the predicted onset ratio of machine F1 (196 x 784, mnist14_test) for seeds 300 to 302 (dr_theory.w0_quantities)."""
import json, os, sys
import numpy as np
X = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, X + "/code"); sys.path.insert(0, X + "/code/experiments")
os.environ["HTC_MACHINES"] = "fig6_machines.json"
import htc_train as HT, dr_patch as DP, dr_theory as TH
from experiments import e4_layer_asymmetry as LA
HT.install(HT.load_machines())
m = json.load(open(X + "/code/experiments/fig6_machines.json"))["F1"]
Xd = np.load(os.environ["HTC_DATA"] + "/%s.npz" % m["dataset"])["spins"]
out = {}
for s in (300, 301, 302):
    DP.install(0.1, 0.1)
    mod = DP.make_rkm(m["n_v"], m["n_h"], s, "cpu", LA.run_setting(m["dataset"], m["n_h"], 1000))
    we, s0 = TH.w0_quantities(mod.W.detach().double().numpy(), Xd); c = TH.rule_c(we)
    out[str(s)] = dict(w_edge1=we, s0=s0, c_star=c, c_crit=1 / we ** 2, onset_ratio_pred=TH.onset_ratio(c, s0))
json.dump(out, open(X + "/f1_theory.json", "w"), indent=1); print(json.dumps(out, indent=1))
