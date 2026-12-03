import json, math, torch, glob, sys
s0, wedge, gam = float(sys.argv[1]), float(sys.argv[2]), 0.30
cedge = (1/wedge)**2; cstar = (0.95/wedge)**2
def E(lc, ly):  # comparator energy to first onset, relative to default (c=1,y=1)
    c, y = lc.exp(), ly.exp()
    per_sweep = c*(y+1/y)/2            # sum of noise precisions x decisions per sweep: N_vN_h beta c (y+1/y)
    t1 = (c.rsqrt()-s0)*c.pow(-gam)/(1-s0)
    return per_sweep*t1
def L(lc, ly, mu=1e-3):  # barrier: untrained machine disordered, sqrt(c) w_edge < 0.95 (5% margin as in the rule)
    return E(lc, ly)
x = torch.tensor([0.0, math.log(1.6)], requires_grad=True)   # start: default c=1, and an off-design split y=1.6
opt = torch.optim.Adam([x], lr=0.03); path=[]
for it in range(600):
    opt.zero_grad(); l = L(x[0], x[1]); l.backward(); path.append([math.exp(x[0].item()), math.exp(x[1].item()), E(x[0],x[1]).item()]); opt.step()
    with torch.no_grad(): x[0].clamp_(max=math.log(cstar))   # projection onto the disordered set
x0 = torch.tensor([0.0, 0.0])
res = dict(s0=s0, w_edge=wedge, gamma=gam, c_star=cstar, c_edge=cedge, opt_c=path[-1][0], opt_y=path[-1][1], E_opt=path[-1][2],
           E_rule=E(torch.tensor(math.log(cstar)), torch.tensor(0.)).item(), E_default=1.0,
           c_interior_max=((0.5-gam)/(s0*(1-gam)))**2, path=path[::10])
json.dump(res, open("gd_theory.json","w"), indent=1)
print({k:v for k,v in res.items() if k!='path'})
