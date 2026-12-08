"""Samplers: autonomous ODE with per-particle freezing, and iterated one-step maps."""
import torch


@torch.no_grad()
def integrate(field, x0, dt=0.01, t_max=10.0, freeze=None, n_record=0, method="euler"):
    """Integrate dX/dt = field(X) until t_max; particles with freeze(X) == True stop moving.

    Returns (X_final, hit_time, path) where hit_time = inf for never-frozen particles and
    path is [x0] followed by n_record snapshots if n_record > 0 (equally spaced in time up to
    rounding to a step, the last one at t_max; at most one per step).
    """
    x = x0.clone()
    hit = torch.full((x.shape[0],), float("inf"), device=x.device)
    frozen = torch.zeros(x.shape[0], dtype=torch.bool, device=x.device)
    n_steps = int(round(t_max / dt))
    path = [x.clone()] if n_record else None
    n_record = min(n_record, n_steps)
    rec_steps = {j * n_steps // n_record for j in range(1, n_record + 1)}
    for k in range(n_steps):
        if freeze is not None:
            newly = freeze(x) & ~frozen
            hit[newly] = k * dt
            frozen |= newly
            if frozen.all():
                if n_record:
                    path += [x.clone()] * (n_record + 1 - len(path))
                break
        act = ~frozen
        xa = x[act]
        if method == "heun":
            v1 = field(xa)
            v2 = field(xa + dt * v1)
            x[act] = xa + 0.5 * dt * (v1 + v2)
        else:
            x[act] = xa + dt * field(xa)
        if k + 1 in rec_steps:
            path.append(x.clone())
    return x, hit, path


def near_atoms(atoms, delta):
    """Freezing rule: stop when within distance delta of an atom."""
    return lambda x: torch.cdist(x, atoms).min(-1).values < delta


@torch.no_grad()
def iterate_map(T, x0, k):
    """[x0, T(x0), T^2(x0), ..., T^k(x0)]."""
    xs = [x0]
    for _ in range(k):
        xs.append(T(xs[-1]))
    return xs
