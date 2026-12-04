import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from btm import exact, interpolants, losses, metrics, models, sampling, targets  # noqa: E402

torch.manual_seed(0)
TGT = targets.Atoms()


def test_single_atom_field_points_to_atom():
    a = torch.tensor([[0.5, -0.2]])
    x = torch.randn(50, 2)
    b = exact.atom_field(x, a, torch.ones(1))
    assert torch.allclose(torch.nn.functional.cosine_similarity(b, a - x), torch.ones(50), atol=1e-5)


def test_eqm_with_kappa_zero_is_btm():
    x = torch.randn(100, 2)
    b1 = exact.atom_field(x, TGT.atoms, TGT.weights, kind="btm", a=1.0)
    b2 = exact.atom_field(x, TGT.atoms, TGT.weights, kind="eqm", kappa=0.0)
    assert torch.allclose(b1, b2, atol=1e-6)


def test_schedule_changes_speed_not_direction():
    x = torch.randn(100, 2)
    b1 = exact.atom_field(x, TGT.atoms, TGT.weights, a=1.0)
    b2 = exact.atom_field(x, TGT.atoms, TGT.weights, a=2.0)
    assert torch.allclose(torch.nn.functional.cosine_similarity(b1, b2), torch.ones(100), atol=1e-5)


def test_exact_btm_flow_gives_target_masses():
    # Proposition 1: mu_0(B_j) = p_j for the population field.
    f = lambda y: exact.atom_field(y, TGT.atoms, TGT.weights, n_quad=128)  # noqa: E731
    x, _, _ = sampling.integrate(f, torch.randn(3000, 2), dt=0.02, t_max=6.0,
                                 freeze=sampling.near_atoms(TGT.atoms, 0.03))
    assert metrics.mass_mae(x, TGT.atoms, TGT.weights) < 0.015


def test_map_loss_vanishes_at_true_map():
    # Theorem 3 with one atom: the endpoint map is T(x) = a; transport and boundary residuals vanish.
    a = torch.tensor([[0.3, 0.4]])
    T = lambda x: a.expand_as(x) + 0 * x  # noqa: E731
    loss = losses.flow_map_loss(T, torch.randn(256, 2), a.expand(256, 2), interpolants.Power(1.0))
    assert loss.item() < 1e-12


def test_drifting_loss_runs():
    G = models.Map(2)
    assert torch.isfinite(losses.drifting_loss(G, torch.randn(64, 2), TGT.sample(64)))


def test_integrate_snapshots_span_the_whole_trajectory():
    # Unit speed from 0: a snapshot's value is its time. 100 steps is not a multiple of n_record.
    unit = lambda y: torch.ones_like(y)  # noqa: E731
    for n_record in (10, 30, 60):
        x, _, path = sampling.integrate(unit, torch.zeros(1, 1), dt=0.01, t_max=1.0, n_record=n_record)
        t = torch.cat(path).squeeze(1)
        assert len(path) == n_record + 1
        assert torch.equal(path[-1], x)
        assert torch.allclose(t, torch.linspace(0, 1, n_record + 1), atol=0.0101)  # within one step
