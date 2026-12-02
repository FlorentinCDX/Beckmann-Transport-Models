"""Fig. 2 - one-step map learned with the stop-gradient loss (21), and its iterates T^k(x0).

A trained map lands near the atoms with the right weights; applying it again pulls the
remaining samples onto the data (per-atom contraction, right panel).
"""
import numpy as np
import torch
from common import atoms, cli, dump
from btm import interpolants, losses, metrics, models, sampling
from btm.plotting import ATOM_COLORS, INK, mass_bars, plt, save, scatter

args = cli(steps=50000, lam=30.0, k=3, batch=4096)
dev = args.device
steps = 1500 if args.fast else args.steps
tgt = atoms(dev)
p = tgt.weights.cpu().numpy()
lin = interpolants.Power(1.0)

torch.manual_seed(args.seed)
T = models.Map(2, 512, depth=4).to(dev)
B = args.batch
models.fit(T, lambda T: losses.flow_map_loss(T, torch.randn(B, 2, device=dev), tgt.sample(B), lin, args.lam), steps)
xs = sampling.iterate_map(T.eval(), torch.randn(20000, 2, device=dev), args.k)

res = {"target": p.tolist(), "steps": steps, "lam": args.lam, "iterates": []}
for k, x in enumerate(xs):
    m = metrics.basin_masses(x, tgt.atoms).cpu().numpy()
    dist = metrics.per_atom_distance(x, tgt.atoms).cpu().numpy()
    res["iterates"].append({"k": k, "masses": m.tolist(), "mae": float(np.abs(m - p).mean()),
                            "mean_dist_per_atom": dist.tolist()})
    print(f"T^{k}: masses {np.round(m, 3)}  MAE {np.abs(m - p).mean():.4f}  mean dist {np.round(dist, 3)}")
dump("fig2_iterated_map", res)
dump("fig2_points", {"atoms": tgt.atoms.cpu().tolist(), "weights": p.tolist(),  # used by the project page
                     "iterates": [x[:2500].cpu().numpy().round(3).tolist() for x in xs]})

n = len(xs)
fig = plt.figure(figsize=(3.2 * (n + 1), 5.2))
gs = fig.add_gridspec(2, n + 1, height_ratios=[3, 1.2], width_ratios=[1] * n + [1.2], hspace=0.35, wspace=0.4)
a = tgt.atoms.cpu().numpy()
for k, x in enumerate(xs):
    ax = fig.add_subplot(gs[0, k])
    scatter(ax, x.cpu().numpy(), a, p, title=r"$x_0\sim\mathcal{N}(0,I)$" if k == 0 else f"$T^{k}(x_0)$")
    bx = fig.add_subplot(gs[1, k])
    mass_bars(bx, p, res["iterates"][k]["masses"])
    bx.set_ylim(0, 0.45)
    if k:
        bx.get_legend().remove()
ax = fig.add_subplot(gs[:, n])
d = np.array([r["mean_dist_per_atom"] for r in res["iterates"]])
for j in range(len(p)):
    ax.semilogy(range(n), d[:, j], "o-", color=ATOM_COLORS[j], label=f"$a_{j + 1}$  ($p={p[j]:.2f}$)")
ax.set(xticks=range(n), xticklabels=["$x_0$"] + [f"$T^{k}$" for k in range(1, n)],
       ylabel=r"mean $|x-a_j|$", title="per-atom contraction")
ax.legend(frameon=False, fontsize=8)
ax.tick_params(colors=INK)
save(fig, "fig2_iterated_map")
