"""Compare the closed LG theory (theory_lg.heat, no sim input except the couplings) with the planted scans."""
import json, math, sys
import numpy as np
sys.path.insert(0, "heat_theory")
import theory_lg as T
res = json.load(open(sys.argv[1])); out = []
groups = {}
for o in res:
    groups.setdefault((o["kind"], o["law"], o["y"]), []).append(o)
for key, rs in groups.items():
    rs = sorted(rs, key=lambda o: o["w_bare"]); p = rs[0]; kind, law, y = key
    lam2 = np.asarray(p["sv_bulk"]) ** 2
    th0 = T.heat(law, p["bh"], p["bv"], lam2, p["nv"], p["nh"], kind=kind)
    cv, ch, _ = T.coefficients(law, p["bh"], p["bv"], lam2, p["nv"], p["nh"], kind=kind)
    line = dict(kind=kind, law=law, y=y, tau=p["tau"], Q0_sim=p["Q"], Q0_th=th0["Q"], Q0_bare=(p["bv"] - p["bh"]) * float(lam2.sum()),
                n_v_sim=p["n_v"], n_v_th=th0["n_v"], n_h_sim=p["n_h"], n_h_th=th0["n_h"], V_h=th0["V_h"], V_v=th0["V_v"], G=th0["G"],
                beta_eff_ratio_h=th0["beta_eff_h"] / p["bh"], beta_eff_ratio_v=th0["beta_eff_v"] / p["bv"], c_v=cv, c_h=ch, sigma_lin0_th=th0["sigma_lin"], sigma_lin0_sim=p["sigma_lin"], sigma0_sim=p["sigma"], pts=[])
    print(f"{kind:7s} {law:8s} tau={p['tau']:5.2f}  Q0 sim {p['Q']:9.2f} theory {th0['Q']:9.2f} bare {line['Q0_bare']:9.2f}  V_h {th0['V_h']:.3f} V_v {th0['V_v']:.3f} G {th0['G']:.3f}  c_v {cv:.3f} c_h {ch:.3f}")
    for o in rs[1:]:
        qv, qh = max(o["q_v_split"], 0.0), max(o["q_h_split"], 0.0)
        if qv > 0.999 or qh > 0.999:
            continue
        mid = rs[0]
        lam2o = np.asarray(o["sv_bulk"]) ** 2
        t0 = T.heat(law, o["bh"], o["bv"], lam2o, o["nv"], o["nh"], kind=kind)
        t = T.heat(law, o["bh"], o["bv"], lam2o, o["nv"], o["nh"], q_v=qv, q_h=qh, kind=kind, V0=(t0["V_h"], t0["V_v"]))
        s = math.sqrt(o["mh2_split"] / o["mv2_split"]) if o["mv2_split"] > 1e-6 and o["mh2_split"] > 0 else float("nan")
        pt = dict(w_eff=o["w_eff"], q_v=qv, q_h=qh, e=o["e_split"], s=s, Qrel_sim=o["Q"] / p["Q"], Qrel_th=t["Q"] / th0["Q"], Qrel_first=1 - cv * qv - ch * qh,
                  sig_rel_sim=o["sigma"] / p["sigma"], lin_rel_sim=o["sigma_lin"] / p["sigma_lin"])
        line["pts"].append(pt)
        print(f"     w {o['w_eff']:.3f} e {pt['e']:.3f} q_v {qv:.3f} q_h {qh:.3f} s {s:.3f} | Q/Q0 sim {pt['Qrel_sim']:.4f} LG {pt['Qrel_th']:.4f} first {pt['Qrel_first']:.4f} | sigma/sigma0 {pt['sig_rel_sim']:.4f}")
    E = np.array([q["e"] for q in line["pts"]]); Ys = np.array([q["Qrel_sim"] for q in line["pts"]]); Yt = np.array([q["Qrel_th"] for q in line["pts"]]); S = np.array([q["s"] for q in line["pts"]])
    Ysig = np.array([q["sig_rel_sim"] for q in line["pts"]])
    o_ = np.argsort(E)
    if E.size and E.max() > 0.2:
        for nm, Y in (("sim", Ys), ("th", Yt), ("sigma", Ysig)):
            line[f"k_sec_{nm}"] = (1 - float(np.interp(0.2, E[o_], Y[o_]))) / 0.2
        line["s_0p2"] = float(np.interp(0.2, E[o_], S[o_])); line["k_first_0p2"] = cv / line["s_0p2"] + ch * line["s_0p2"]
        print(f"   k_e secant at e=0.2: sim {line['k_sec_sim']:.3f}  LG theory {line['k_sec_th']:.3f}  sigma-based {line['k_sec_sigma']:.3f}  first-order c_v/s+c_h s {line['k_first_0p2']:.3f} (s {line['s_0p2']:.3f})")
    out.append(line)
json.dump(out, open(sys.argv[2], "w"), indent=1)
