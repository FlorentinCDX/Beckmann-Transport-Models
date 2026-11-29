"""Fig. 8 - convergence speed vs correctness for alpha_s = (1-s)^a.

a = 1 (linear, |b| ~ 1 at the data, sigma = 0) and a = 2 (self-stopping, |b| ~ r^{1/2}, sigma = 1/2)
both reach the atoms in finite autonomous time and both give the right masses.
A particle is frozen when it comes within delta of an atom.
As in the paper, the clock is normalised by a (we integrate b/a, i.e. regress dI_s/ds / a): this only
rescales time, the streamlines and the masses are unchanged.
"""
import numpy as np
import torch
from common import atoms, cli, dump, train_drift
from btm import exact, metrics, sampling
from btm.plotting import NAVY, RUST, SAND, plt, save

args = cli(steps=10000, delta=0.02, dt=0.005, t_max=10.0)
dev = args.device
steps = 2000 if args.fast else args.steps
tgt = atoms(dev)
p = tgt.weights.cpu().numpy()
x0 = torch.randn(20000, 2, device=dev, generator=torch.Generator(dev).manual_seed(1))
freeze = sampling.near_atoms(tgt.atoms, args.delta)
tgrid = np.linspace(0, args.t_max, 201)

res = {"target": p.tolist(), "delta": args.delta, "t": tgrid.tolist()}
for a in (1.0, 2.0):
    b = train_drift(tgt, "btm", args.seed, steps, dev, a=a)
    fe = lambda y, a=a: exact.atom_field(y, tgt.atoms, tgt.weights, kind="btm", a=a)  # noqa: E731
    for name, f in [("learned", b), ("exact", fe)]:
        xf, hit, _ = sampling.integrate(lambda y, f=f, a=a: f(y) / a, x0, args.dt, args.t_max, freeze=freeze)
        hit = hit.cpu().numpy()
        m = metrics.basin_masses(xf, tgt.atoms).cpu().numpy()
        r = {"frozen_fraction": [(hit <= t).mean() for t in tgrid], "t99": float(np.quantile(hit, 0.99)),
             "masses": m.tolist(), "mae": float(np.abs(m - p).mean())}
        res[f"a={a:g} {name}"] = r
        print(f"a={a:g} {name}: 99% frozen at t={r['t99']:.2f}, frozen at end {r['frozen_fraction'][-1]:.4f}, MAE {r['mae']:.4f}")
dump("fig8_hitting_time", res)

fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4))
for a, c, sig in [(1, NAVY, "0"), (2, RUST, "1/2")]:
    r, rex = res[f"a={a} learned"], res[f"a={a} exact"]
    ax.plot(tgrid, r["frozen_fraction"], color=c, lw=2, label=rf"$a={a}$ ($\sigma={sig}$), learned")
    ax.plot(tgrid, rex["frozen_fraction"], color=c, lw=1, ls="--", label=rf"$a={a}$, exact field")
    if np.isfinite(r["t99"]):
        ax.axvline(r["t99"], color=c, lw=0.8, ls=":")
        ax.text(r["t99"] + 0.1, 0.3 + 0.12 * a, f"99% at t = {r['t99']:.1f}", color=c, fontsize=9)
ax.set(xlabel="autonomous time t", ylabel="fraction of particles frozen", ylim=(0, 1.02))
ax.legend(frameon=False, fontsize=8, loc="lower right")
j = np.arange(len(p))
bx.bar(j - 0.27, p, 0.27, color=SAND, label=r"target $p_j$")
for off, a, c in [(0, 1, NAVY), (0.27, 2, RUST)]:
    r = res[f"a={a} learned"]
    bx.bar(j + off, r["masses"], 0.27, color=c, label=f"$a={a}$  (MAE {r['mae']:.3f})")
bx.set(xticks=j, xticklabels=[f"$a_{i + 1}$" for i in j], ylabel="mass fraction")
bx.legend(frameon=False)
save(fig, "fig8_hitting_time")
