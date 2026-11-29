"""Fig. 6 - one-step generation: flow-map BTM vs Drifting (Deng et al., 2026) on the 6-D spiral.

Same network (T = id + MLP), batch and number of steps for every method. BTM uses the stop-gradient
loss (21) with the linear and the piecewise self-stopping (eq. 72) interpolants; Drifting uses the
kernel mean-shift field of eq. (73) with two Gaussian bandwidths and a cosine kernel.
"""
import torch
from common import cli, dump
from btm import interpolants, losses, models, targets
from btm.plotting import INK, NAVY, RUST, plt, save

args = cli(d=6, steps=20000, batch=2048, lam=1.0, tau=0.1)
dev, d, B = args.device, args.d, args.batch
steps = 2000 if args.fast else args.steps
data = lambda n: targets.spiral(n, d=d, device=dev)  # noqa: E731
noise = lambda n: torch.randn(n, d, device=dev)  # noqa: E731

methods = {
    "BTM (linear interpolant)": lambda T: losses.flow_map_loss(T, noise(B), data(B), interpolants.Power(1.0), args.lam),
    "BTM (piecewise self-stopping)": lambda T: losses.flow_map_loss(T, noise(B), data(B), interpolants.Piecewise(0.8), args.lam),
    "Drifting (Gaussian, h = 1.0)": lambda G: losses.drifting_loss(G, noise(B), data(B), "gaussian", 1.0),
    "Drifting (Gaussian, h = 0.5)": lambda G: losses.drifting_loss(G, noise(B), data(B), "gaussian", 0.5),
    f"Drifting (cosine, tau = {args.tau})": lambda G: losses.drifting_loss(G, noise(B), data(B), "cosine", args.tau),
}
x0, ref = noise(10000), data(50000)
panels, res = {"Spiral - true data": data(10000)}, {}
for name, step in methods.items():
    torch.manual_seed(args.seed)
    net = models.Map(d, 512, depth=4).to(dev)
    models.fit(net, step, steps)
    with torch.no_grad():
        x = net.eval()(x0)
    panels[name] = x
    res[name] = {"median_dist_to_data": torch.cdist(x, ref).min(-1).values.median().item()}
    print(f"{name:34s} 1-NFE median distance to data: {res[name]['median_dist_to_data']:.4f}", flush=True)
dump("fig6_drifting", res)

fig, axs = plt.subplots(1, len(panels), figsize=(3.1 * len(panels), 3.4))
for ax, (name, x) in zip(axs, panels.items()):
    x = x.cpu().numpy()
    c = INK if "true" in name else NAVY if "BTM" in name else RUST
    ax.scatter(x[:, 0], x[:, 1], s=0.6, alpha=0.35, color=c, linewidths=0, rasterized=True)
    ax.set(xlim=(-1.3, 1.3), ylim=(-1.3, 1.3), aspect="equal", xticks=[], yticks=[])
    ax.set_title(name, fontsize=9)
save(fig, "fig6_drifting")
