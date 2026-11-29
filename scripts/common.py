"""Shared bits for the figure scripts: CLI, drift training on the 5-atom target, samplers."""
import argparse
import json
import os
import sys
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
warnings.filterwarnings("ignore", message="Unable to import Axes3D")

import torch  # noqa: E402
from btm import interpolants, losses, models, sampling, targets  # noqa: E402


def cli(**extra):
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--fast", action="store_true", help="fewer steps/seeds (CPU-friendly smoke run)")
    ap.add_argument("--seed", type=int, default=0)
    for k, v in extra.items():
        ap.add_argument(f"--{k}", type=type(v), default=v)
    args = ap.parse_args()
    os.makedirs("figures", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    return args


def dump(name, obj):
    with open(f"results/{name}.json", "w") as f:
        json.dump(obj, f, indent=1)
    print(f"saved results/{name}.json")


def train_drift(target, loss, seed, steps, device, kappa=0.0, a=1.0, batch=2048, hidden=256):
    """loss = 'btm' (consistent FM, alpha_s = (1-s)^a) or 'eqm' (eq. 22 with c_s = (1-s)^kappa)."""
    torch.manual_seed(seed)
    net = models.MLP(target.d, hidden).to(device)
    sched = interpolants.Power(a)

    def step(b):
        x0 = torch.randn(batch, target.d, device=device)
        x1 = target.sample(batch)
        if loss == "eqm":
            return losses.eqm_loss(b, x0, x1, kappa)
        return losses.btm_drift_loss(b, x0, x1, sched)

    models.fit(net, step, steps)
    return net.eval()


def flow_until_still(b, x, dt=0.02, t_max=12.0, eps=0.02):
    """Euler flow; a particle stops for good once |b(x)| < eps (field vanishes on the data)."""
    with torch.no_grad():
        return sampling.integrate(b, x, dt, t_max, freeze=lambda y: b(y).norm(dim=-1) < eps)[0]


def atoms(device, d=2):
    return targets.Atoms(d=d).to(device)
