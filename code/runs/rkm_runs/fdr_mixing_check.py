"""Check of the FDR-temperature reading: in the paramagnet of an alternating two-temperature chain, a layer's static
fluctuation-dissipation temperature along the ordering direction is the loop-weighted mixture
    T_eff,l = (T_l + lam * T_other) / (1 + lam),   lam = K_h K_v = w_eff^2,
(linear Gaussian AR(1) reading of the round trip; derivation in report.md section 2). Reads the landed FDR rows of
clln-edges results/e4_rkm_noneq/analysis.json (read-only record) and scores every paramagnetic row (w_eff < 0.95).
Output: results/fdr_mixing.json"""
import json, sys, numpy as np
from pathlib import Path
SRC = Path("clln-edges/results/e4_rkm_noneq/analysis.json")
OUT = Path(__file__).resolve().parents[1] / "results" / "fdr_mixing.json"
d = json.load(open(SRC))
res = {}
for r in d["rows"]:
    if not r.get("fdr"):
        continue
    nv, nh, arm = r["n_v"], r["nh"], r["arm"]
    if arm == "rbm_pcd":
        q = 1.0                                   # one temperature
    else:
        q = (nv / nh) ** 0.5                      # bath ratio T_h / T_v = 1/tau = sqrt(N_v/N_h)
    key = f"{nv}_{nh}_{arm}"
    for f in r["fdr"]:
        w = f["w"]
        if not (w < 0.95):
            continue
        lam = w * w
        pv = (1 + lam * q) / (1 + lam)            # T_eff,v / T_v
        ph = (1 + lam / q) / (1 + lam)            # T_eff,h / T_h
        res.setdefault(key, []).append(dict(w=w, Tv=f["Tv"], Th=f["Th"], Tv_pred=pv, Th_pred=ph,
                                            ratio=f["ratio"], ratio_pred=q * ph / pv))
summ = {}
for k, rows in sorted(res.items()):
    a = {c: np.array([x[c] for x in rows]) for c in rows[0]}
    summ[k] = dict(n=len(rows), w_mean=float(a["w"].mean()),
                   Tv=float(a["Tv"].mean()), Tv_pred=float(a["Tv_pred"].mean()),
                   Th=float(a["Th"].mean()), Th_pred=float(a["Th_pred"].mean()),
                   ratio=float(a["ratio"].mean()), ratio_pred=float(a["ratio_pred"].mean()),
                   bath_ratio_Th_over_Tv=float(rows[0]["ratio_pred"] if False else 0) or None)
    nv, nh = map(int, k.split("_")[:2]); arm = k.split("_", 2)[2]
    summ[k]["bath_ratio_Th_over_Tv"] = 1.0 if arm == "rbm_pcd" else (nv / nh) ** 0.5
    summ[k]["rms_rel_err_Tv"] = float(np.sqrt(np.mean((a["Tv"] / a["Tv_pred"] - 1) ** 2)))
    summ[k]["rms_rel_err_Th"] = float(np.sqrt(np.mean((a["Th"] / a["Th_pred"] - 1) ** 2)))
OUT.parent.mkdir(parents=True, exist_ok=True)
json.dump(dict(source=str(SRC), rule="paramagnetic rows w_eff < 0.95 (the record's own teff_paramagnetic selection)", summary=summ, rows=res), open(OUT, "w"), indent=1)
print(f"{'machine':22s} {'n':>3s} {'w':>5s} {'Tv':>6s} {'pred':>6s} {'Th':>6s} {'pred':>6s} {'Th/Tv':>6s} {'pred':>6s} {'bath':>5s}")
for k, s in summ.items():
    print(f"{k:22s} {s['n']:3d} {s['w_mean']:5.2f} {s['Tv']:6.3f} {s['Tv_pred']:6.3f} {s['Th']:6.3f} {s['Th_pred']:6.3f} {s['ratio']:6.3f} {s['ratio_pred']:6.3f} {s['bath_ratio_Th_over_Tv']:5.2f}")
