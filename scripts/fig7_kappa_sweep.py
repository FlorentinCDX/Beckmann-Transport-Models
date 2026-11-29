"""Fig. 7 - mass-allocation error vs the EqM schedule exponent kappa (c_s = (1-s)^kappa).

Left: MAE of the endpoint weights (mean +- std over seeds) for the consistent BTM loss and the
EqM loss (22); dashed: EqM population field computed exactly (no network). Right: per-atom
masses at kappa = 0.8.
"""
import numpy as np
import torch
from common import atoms, cli, dump, flow_until_still, train_drift
from btm import exact, metrics
from btm.plotting import BTM_COLOR, EQM_COLOR, SAND, plt, save

args = cli(steps=5000, seeds=3)
dev = args.device
kappas = [0.0, 0.4, 0.8] if args.fast else [round(0.1 * k, 1) for k in range(10)]
seeds = range(1 if args.fast else args.seeds)
steps = 1500 if args.fast else args.steps
tgt = atoms(dev)
p = tgt.weights.cpu().numpy()
x0 = torch.randn(20000, 2, device=dev, generator=torch.Generator(dev).manual_seed(1))

res = {"kappas": kappas, "target": p.tolist(), "BTM": {}, "EqM": {}, "EqM_exact": {}}
for k in kappas:
    for name, loss in [("BTM", "btm"), ("EqM", "eqm")]:
        ms = [metrics.basin_masses(flow_until_still(train_drift(tgt, loss, s, steps, dev, kappa=k, a=1 + k), x0),
                                   tgt.atoms).cpu().numpy() for s in seeds]
        res[name][str(k)] = [m.tolist() for m in ms]
    fe = lambda y, k=k: exact.atom_field(y, tgt.atoms, tgt.weights, kind="eqm", kappa=k)  # noqa: E731
    res["EqM_exact"][str(k)] = metrics.basin_masses(flow_until_still(fe, x0), tgt.atoms).cpu().numpy().tolist()
    mae = {n: np.abs(np.array(res[n][str(k)]) - p).mean(-1) for n in ("BTM", "EqM")}
    print(f"kappa={k}: BTM MAE {mae['BTM'].mean():.4f}  EqM MAE {mae['EqM'].mean():.4f}  "
          f"EqM exact {np.abs(np.array(res['EqM_exact'][str(k)]) - p).mean():.4f}", flush=True)
dump("fig7_kappa_sweep", res)

fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4))
for name, c in [("BTM", BTM_COLOR), ("EqM", EQM_COLOR)]:
    mae = np.array([np.abs(np.array(res[name][str(k)]) - p).mean(-1) for k in kappas])
    ax.errorbar(kappas, mae.mean(1), mae.std(1), color=c, marker="o", capsize=3, label=f"{name} loss")
ex = [np.abs(np.array(res["EqM_exact"][str(k)]) - p).mean() for k in kappas]
ax.plot(kappas, ex, "--", color=EQM_COLOR, alpha=0.5, label="EqM, exact population field")
ax.set(xlabel=r"schedule exponent $\kappa$   ($c_s=(1-s)^\kappa$)", ylabel="mass-allocation MAE")
ax.legend(frameon=False)

k = 0.8 if 0.8 in kappas else kappas[-1]
j = np.arange(len(p))
bx.bar(j - 0.27, p, 0.27, color=SAND, label=r"target $p_j$")
for off, name, c in [(0, "BTM", BTM_COLOR), (0.27, "EqM", EQM_COLOR)]:
    m = np.array(res[name][str(k)])
    bx.bar(j + off, m.mean(0), 0.27, yerr=m.std(0), color=c, label=name, capsize=2)
bx.set(xticks=j, xticklabels=[f"$a_{i + 1}$" for i in j], ylabel="mass fraction", title=rf"per-atom mass, $\kappa={k}$")
bx.legend(frameon=False)
save(fig, "fig7_kappa_sweep")
