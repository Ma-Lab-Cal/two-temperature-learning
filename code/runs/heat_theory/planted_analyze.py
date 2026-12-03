"""Analyze planted scans: measured Q/Q0 against (i) the linear-Gaussian mode formula with measured noise and slopes, (ii) the first-order law
in the frozen fractions, and the measured heat-law coefficient k_e (secant at e = 0.2 and the first-order slope) against c_v / s + c_h s."""
import json, math, sys
import numpy as np
KAP = 1 - math.pi / 4


def lg_heat(o):
    """Q_LG = (b_v n_h - b_h n_v) sum_k lam_k^2 / (1 + b_h b_v lam_k^2), b = beta * mean slope, n = 1 - <mu^2>, over the bulk singular values."""
    lam2 = np.asarray(o["sv_bulk"]) ** 2
    bh = o["bh"] * o["slh"]; bv = o["bv"] * o["slv"]
    S = float((lam2 / (1 + bh * bv * lam2)).sum())
    return (bv * o["n_h"] - bh * o["n_v"]) * S          # Q = <dE_h> = Phi_v - Phi_h


def G_of(o):
    lam2 = np.asarray(o["sv_bulk"]) ** 2
    g = o["bh"] * o["slh"] * o["bv"] * o["slv"] * lam2; w = lam2 / (1 + g)
    return float((w * g / (1 + g)).sum() / w.sum())


def coeffs(law, tau, G):
    if law == "logistic":
        return 1 - G, 1 - G
    return 1 - G * (1 - KAP) - KAP / (1 - tau), 1 - G * (1 - KAP) + KAP * tau / (1 - tau)


res = json.load(open(sys.argv[1]))
groups = {}
for o in res:
    groups.setdefault((o["kind"], o["law"], o["y"]), []).append(o)
summary = []
for key, rs in groups.items():
    rs = sorted(rs, key=lambda o: o["w_bare"])
    p = rs[0]
    assert p["w_bare"] == 0.0
    Q0 = p["Q"]; tau = p["tau"]; G = G_of(p)
    cv, ch = coeffs(p["law"], tau, G)
    lg0 = lg_heat(p)
    line = dict(kind=key[0], law=key[1], y=key[2], tau=tau, Q0=Q0, Q0_LG=lg0, Q0_lead=(p["bv"] - p["bh"]) * float((np.asarray(p["sv_bulk"]) ** 2).sum()),
                sigma0=p["sigma"], sigma_lin0=p["sigma_lin"], G=G, c_v=cv, c_h=ch, pts=[])
    for o in rs[1:]:
        qv, qh = max(o["q_v_split"], 0), max(o["q_h_split"], 0)
        e = o["e_split"]; s = math.sqrt(o["mh2_split"] / o["mv2_split"]) if o["mv2_split"] > 1e-6 and o["mh2_split"] > 0 else float("nan")
        line["pts"].append(dict(w_eff=o["w_eff"], Qrel=o["Q"] / Q0, Qrel_LG=lg_heat(o) / lg0, Qrel_first=1 - cv * qv - ch * qh, sig_rel=o["sigma"] / p["sigma"],
                                lin_rel=o["sigma_lin"] / p["sigma_lin"], q_v=qv, q_h=qh, e=e, s=s, q_over_m2_v=qv / o["mv2_split"] if o["mv2_split"] > 1e-4 else float("nan"),
                                n_v=o["n_v"], n_h=o["n_h"], sl_v=o["slv"], sl_h=o["slh"]))
    pts = [q for q in line["pts"] if q["e"] > 0.02]
    # secant at e = 0.2 by interpolation, and the low-e slope through the origin (e < 0.15)
    E = np.array([q["e"] for q in line["pts"]]); Y = np.array([q["Qrel"] for q in line["pts"]]); S_ = np.array([q["s"] for q in line["pts"]])
    o_ = np.argsort(E); E, Y, S_ = E[o_], Y[o_], S_[o_]
    if E.max() > 0.2:
        y2 = float(np.interp(0.2, E, Y)); s2 = float(np.interp(0.2, E, S_))
        line["k_e_secant_0p2"] = (1 - y2) / 0.2; line["s_at_0p2"] = s2; line["k_pred_0p2"] = cv / s2 + ch * s2
        ylg = float(np.interp(0.2, E, [q["Qrel_LG"] for q in np.array(line["pts"])[o_]]))
        line["k_LG_secant_0p2"] = (1 - ylg) / 0.2
    sel = (E > 0.01) & (E < 0.15)
    if sel.sum() >= 2:
        line["k_e_low"] = float((E[sel] * (1 - Y[sel])).sum() / (E[sel] ** 2).sum()); line["s_low"] = float(np.nanmean(S_[sel]))
        line["k_pred_low"] = cv / line["s_low"] + ch * line["s_low"]
    summary.append(line)
    print(f"{key[0]:7s} {key[1]:8s} tau={tau:5.2f}  Q0 {Q0:9.2f} LG {lg0:9.2f} lead {line['Q0_lead']:9.2f}  G {G:.3f}  c_v {cv:.3f} c_h {ch:.3f}  "
          f"k_e(sec .2) {line.get('k_e_secant_0p2', float('nan')):.3f} [LG {line.get('k_LG_secant_0p2', float('nan')):.3f}] pred {line.get('k_pred_0p2', float('nan')):.3f} s {line.get('s_at_0p2', float('nan')):.3f} | "
          f"k_e(low) {line.get('k_e_low', float('nan')):.3f} pred {line.get('k_pred_low', float('nan')):.3f} s {line.get('s_low', float('nan')):.3f}")
    for q in line["pts"]:
        print(f"      w {q['w_eff']:.3f} e {q['e']:.3f} q_v {q['q_v']:.3f} q_h {q['q_h']:.3f} s {q['s']:.3f} | Q/Q0 {q['Qrel']:.4f}  LG {q['Qrel_LG']:.4f}  first {q['Qrel_first']:.4f} | sigma/s0 {q['sig_rel']:.4f}")
json.dump(summary, open(sys.argv[2], "w"), indent=1)
