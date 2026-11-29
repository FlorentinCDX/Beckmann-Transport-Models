"""Fig. 9 - training-free Coulomb transport (nu = 1, Proposition 2) onto a Swiss roll in d = 5.

b = grad(phi) with Delta phi = mu_0 - mu_1: the Gaussian part is analytic (Gauss's law), the target
part is a Monte-Carlo estimate from a fresh minibatch of target samples at every step. No network,
no training. Speeds are rescaled and clipped per particle (direction unchanged, so the streamlines
and the endpoint map are unchanged); a particle freezes once it is within delta of the data.
"""
import math
import numpy as np
import torch
from common import cli, dump
from scipy.ndimage import gaussian_filter
from btm import exact, targets
from btm.plotting import plt, save

args = cli(d=5, n=5000, batch=1000, t_max=30.0, dt=1e-3, vmax=10.0, delta=0.02)
dev, d = args.device, args.d
torch.manual_seed(args.seed)
data = lambda n: targets.spiral(n, d=d, device=dev)  # noqa: E731
ref = data(20000)
boost = 2 * math.pi ** (d / 2) / math.gamma(d / 2) * d ** ((d - 2) / 2)  # undo the 1/omega_d decay at |x| ~ sqrt(d)

x = torch.randn(1000 if args.fast else args.n, d, device=dev)
frozen = torch.zeros(len(x), dtype=torch.bool, device=dev)
steps = int((3.0 if args.fast else args.t_max) / args.dt)
for k in range(steps):
    if k % 20 == 0:
        frozen |= torch.cdist(x, ref).min(-1).values < args.delta
        if frozen.all():
            break
    a = ~frozen
    v = boost * exact.coulomb_field(x[a], data(args.batch))
    v = v * (args.vmax / v.norm(dim=-1, keepdim=True)).clamp(max=1.0)
    x[a] = x[a] + args.dt * v

dist = torch.cdist(x, ref).min(-1).values
res = {"frozen_fraction": frozen.float().mean().item(), "median_dist_to_data": dist.median().item(),
       "mean_offplane_norm": x[:, 2:].norm(dim=-1).mean().item(), "t_end": k * args.dt}
print(res)
dump("fig9_coulomb", res)

lim, nb = 1.2, 160
fig, axs = plt.subplots(1, 2, figsize=(8, 4))
for ax, (name, pts) in zip(axs, [(r"reference $\mu_1$", data(len(x))), ("Coulomb transport (no training)", x)]):
    pts = pts.cpu().numpy()
    h, _, _ = np.histogram2d(pts[:, 0], pts[:, 1], bins=nb, range=[[-lim, lim], [-lim, lim]])
    ax.imshow(gaussian_filter(h.T, 1.2), origin="lower", extent=(-lim, lim, -lim, lim), cmap="bone_r")
    ax.set(title=name, xticks=[], yticks=[])
    for sp in ax.spines.values():
        sp.set_visible(False)
save(fig, "fig9_coulomb")
