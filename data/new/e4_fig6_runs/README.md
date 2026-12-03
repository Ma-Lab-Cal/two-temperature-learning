# New runs for main Fig. 6 b 

`f1_runs.json`: six training runs of the Kirchhoff-law RKM, machine F1 (`fig6_machines.json`: test machine T07 of e4-design-rule,
mnist14_test, 196 visible x 784 hidden), seeds 300 to 302, at the default noise (c = 1) and at the rule (c = c*), rate multiplier m = 2,
1,000 updates. The driver is `code/experiments (design-rule driver dr_train.py)`, run from a copy of that task's code tree with
HTC_MACHINES=fig6_machines.json, one core each:
`python dr_train.py --machine F1 --arm A0|A1 --c 1|auto --y 1 --m 2 --seed 30X --steps 1000`.
`f1_theory.py` computes `theory` (w_edge1, s0, c*, 1/w_edge1^2, predicted onset ratio per seed) with dr_theory.py.
