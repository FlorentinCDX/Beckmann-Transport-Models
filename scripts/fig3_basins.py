"""Fig. 3 - basins of attraction of the learned autonomous field: BTM (consistent loss) vs EqM.

EqM uses eq. (22) with c_s = (1-s)^kappa on the linear path; BTM uses the same schedule inside the
straight interpolant, alpha_s = (1-s)^(1+kappa), and regresses on dI_s/ds (eq. 5).
"""
import numpy as np
import torch
from common import atoms, cli, dump, flow_until_still, train_drift
from btm import exact, metrics
from btm.plotting import ATOM_COLORS, BTM_COLOR, EQM_COLOR, plt, save
from matplotlib.colors import to_rgb

args = cli(kappa=0.8, steps=10000, grid=400)
dev, kappa = args.device, args.kappa
steps = 2000 if args.fast else args.steps
tgt = atoms(dev)
p = tgt.weights.cpu().numpy()

lim, n = 2.5, (150 if args.fast else args.grid)
g = torch.linspace(-lim, lim, n, device=dev)
grid = torch.stack(torch.meshgrid(g, g, indexing="xy"), -1).reshape(-1, 2)
x0 = torch.randn(20000 if args.fast else 100000, 2, device=dev, generator=torch.Generator(dev).manual_seed(1))

out, res = {}, {"kappa": kappa, "target": p.tolist()}
for name, loss in [("BTM", "btm"), ("EqM", "eqm")]:
    b = train_drift(tgt, loss, args.seed, steps, dev, kappa=kappa, a=1 + kappa)
    lab = metrics.assign(flow_until_still(b, grid), tgt.atoms).reshape(n, n).cpu().numpy()
    m = metrics.basin_masses(flow_until_still(b, x0), tgt.atoms).cpu().numpy()
    kind = dict(kind="eqm", kappa=kappa) if loss == "eqm" else dict(kind="btm", a=1 + kappa)
    fe = lambda y, kind=kind: exact.atom_field(y, tgt.atoms, tgt.weights, **kind)  # noqa: E731
    m_exact = metrics.basin_masses(flow_until_still(fe, x0[:20000]), tgt.atoms).cpu().numpy()
    with torch.no_grad():
        sg = torch.linspace(-lim, lim, 60, device=dev)
        V = b(torch.stack(torch.meshgrid(sg, sg, indexing="xy"), -1).reshape(-1, 2)).reshape(60, 60, 2).cpu().numpy()
    out[name] = (lab, m, V)
    res[name] = {"masses": m.tolist(), "mae": float(np.abs(m - p).mean()),
                 "exact_field_masses": m_exact.tolist(), "exact_field_mae": float(np.abs(m_exact - p).mean())}
    print(name, np.round(m, 3), "MAE %.4f" % res[name]["mae"], "| exact field MAE %.4f" % res[name]["exact_field_mae"])
dump("fig3_basins", res)

# basin colour, shaded by the Gaussian density mu_0 (the source), white separatrices
xx = np.linspace(-lim, lim, n)
rho = np.exp(-(xx[None, :] ** 2 + xx[:, None] ** 2) / 2)[..., None]
cols = np.array([to_rgb(c) for c in ATOM_COLORS])
fig, axs = plt.subplots(1, 3, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1, 1, 1.1]})
sg = np.linspace(-lim, lim, 60)
for ax, (name, (lab, m, V)) in zip(axs, out.items()):
    img = 1 - (1 - cols[lab]) * (0.25 + 0.75 * rho)
    edge = np.zeros_like(lab, bool)
    edge[1:, :] |= lab[1:, :] != lab[:-1, :]
    edge[:, 1:] |= lab[:, 1:] != lab[:, :-1]
    img[edge] = 1.0
    ax.imshow(img, extent=(-lim, lim, -lim, lim), origin="lower", interpolation="nearest")
    ax.streamplot(sg, sg, V[..., 0], V[..., 1], color="white", linewidth=0.5, density=1.1, arrowsize=0.6)
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim))
    a = tgt.atoms.cpu().numpy()
    ax.scatter(a[:, 0], a[:, 1], s=900 * p, c=ATOM_COLORS, edgecolors="white", linewidths=1.5, zorder=3)
    ax.set_title(f"{name}:  MAE = {res[name]['mae']:.3f}")
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
j = np.arange(len(p))
ax = axs[2]
ax.bar(j - 0.27, p, 0.27, color="#cfc8b8", label=r"target $p_j$")
ax.bar(j, out["BTM"][1], 0.27, color=BTM_COLOR, label="BTM")
ax.bar(j + 0.27, out["EqM"][1], 0.27, color=EQM_COLOR, label="EqM")
ax.set(xticks=j, xticklabels=[f"$a_{k + 1}$" for k in j], ylabel="mass reaching each atom", title="Mass allocation")
ax.legend(frameon=False)
fig.suptitle(rf"Basins of attraction, $c_s=(1-s)^{{{kappa}}}$  (colour = destination atom, shading = $\mu_0$)", y=0.98)
save(fig, "fig3_basins")
