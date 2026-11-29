"""Fig. 4 - flow vs one-step map on a 2D spiral embedded in d = 6 (mu_0 = N(0, I_6)), linear path.

Panels: target; autonomous flow of the learned b; one and three applications of a partially
trained map T_theta; one application of a longer-trained map. T_theta = id + MLP starts at X_0 = id.
"""
import numpy as np
import torch
from common import cli, dump
from btm import interpolants, losses, models, sampling, targets
from btm.plotting import INK, NAVY, plt, save

args = cli(d=6, steps_b=20000, steps_partial=20000, steps_full=100000, lam=1.0, batch=4096)
dev, d = args.device, args.d
scale = 0.1 if args.fast else 1.0
lin = interpolants.Power(1.0)
data = lambda n: targets.spiral(n, d=d, device=dev)  # noqa: E731
noise = lambda n: torch.randn(n, d, device=dev)  # noqa: E731
torch.manual_seed(args.seed)

b = models.MLP(d).to(dev)
models.fit(b, lambda b: losses.btm_drift_loss(b, noise(2048), data(2048), lin), int(scale * args.steps_b))
fm_step = lambda T: losses.flow_map_loss(T, noise(args.batch), data(args.batch), lin, args.lam)  # noqa: E731
T = models.Map(d, 512, depth=4).to(dev)
models.fit(T, fm_step, int(scale * args.steps_partial))
T_full = models.Map(d, 512, depth=4).to(dev)
models.fit(T_full, fm_step, int(scale * args.steps_full))

x0 = noise(10000)
ref = data(50000)
with torch.no_grad():
    x_flow = sampling.integrate(b.eval(), x0, dt=0.005, t_max=4.0)[0]
    x1, _, x3 = sampling.iterate_map(T.eval(), x0, 3)[1:]
    x_full = T_full.eval()(x0)

panels = {"Target $\\mu_1$": data(10000), "Flow with $b$": x_flow, "$T^1(x_0)$": x1, "$T^3(x_0)$": x3,
          "$T^1(x_0)$, longer training": x_full}
res = {}
for name, x in panels.items():
    dist = torch.cdist(x, ref).min(-1).values  # distance to the data (in R^d)
    res[name] = {"median_dist_to_data": dist.median().item(), "mean_offplane_norm": x[:, 2:].norm(dim=-1).mean().item()}
    print(f"{name:32s} median dist to data {res[name]['median_dist_to_data']:.4f}  "
          f"mean |x_perp| {res[name]['mean_offplane_norm']:.4f}")
dump("fig4_spiral", res)

fig, axs = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.4), sharey=True)
for ax, (name, x) in zip(axs, panels.items()):
    x = x.cpu().numpy()
    ax.scatter(x[:, 0], x[:, 1], s=0.6, alpha=0.35, color=NAVY if "Target" not in name else INK,
               linewidths=0, rasterized=True)
    ax.set(xlim=(-1.3, 1.3), ylim=(-1.3, 1.3), aspect="equal", title=name, xlabel="$x_1$")
axs[0].set_ylabel("$x_2$")
save(fig, "fig4_spiral_flow_vs_map")
