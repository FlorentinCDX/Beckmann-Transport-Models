# Beckmann Transport Models

**From Autonomous Flows to One-Step Maps** · NeurIPS 2026

Lee Cheuk-Kit, Florentin Coeurdoux, Yuyuan Chen, Sophia Tang, Peter Potaptchik, Yilun Du, Michael S. Albergo, Eric Vanden-Eijnden

[Paper (arXiv 2608.01692)](https://arxiv.org/abs/2608.01692) · [OpenReview PDF](https://openreview.net/pdf/2e88c045551078d2aab7b03117d41dc17c1c229b.pdf) · [Project page](https://florentincdx.github.io/Beckmann-Transport-Models/) · [Tutorial notebook](notebooks/btm_tutorial.ipynb)

<p align="center"><img src="figures/fig3_basins.png" width="820" alt="Basins of the BTM and EqM fields on five weighted atoms"></p>

Flow matching learns a velocity field that changes with time. **BTM uses the same interpolant and the same regression loss, but never gives the network the time.** The learned field is the time average of the flow-matching fields, $b = j/\nu$, with $\nabla\cdot j = \mu_0 - \mu_1$:

- **Exact transport.** For Gaussian noise, a straight interpolant and data of codimension at least two, following $\dot X_t = b(X_t)$ until the particle stops lands exactly on the data distribution.
- **Any schedule, exact weights.** With $\alpha_s=(1-s)^{1+\kappa}$ the field vanishes on the data, as in Equilibrium Matching, and every data point still receives exactly its weight.
- **Flow-map BTM.** The endpoint map $T$ is constant along the flow. That gives a stop-gradient loss for one-step generation, with no teacher and no time input.

This repository contains a **self-contained tutorial notebook** and a small PyTorch package with scripts that reproduce every low-dimensional figure in the paper. The ImageNet experiments are not included.

## Install

```bash
pip install -e .          # torch, numpy, scipy, matplotlib
pip install -e ".[dev]"   # + pytest, jupyter
```

## Start here: the tutorial

[`notebooks/btm_tutorial.ipynb`](notebooks/btm_tutorial.ipynb) uses plain PyTorch and does not import the package. Five weighted points in 2D:

1. Train $b(x)$ with the flow-matching loss without time, then follow it from noise until particles stop. Each point receives its weight.
2. Swap in the Equilibrium Matching loss. The weights come out wrong.
3. Train a one-step map $T(x)$ with the flow-map BTM loss and apply it 1, 2 or 3 times.

It runs in under a minute on a GPU and in about 1.5 minutes on a laptop CPU (`OMP_NUM_THREADS=4` helps on many-core machines).

The two losses, as in the notebook:

```python
# BTM: flow-matching loss without time input
s = torch.rand(n, 1)
alpha, dalpha = (1 - s) ** 2, -2 * (1 - s)            # any alpha_s with alpha_0 = 1, alpha_1 = 0
I, dI = alpha * x0 + (1 - alpha) * x1, dalpha * (x0 - x1)
loss = ((b(I) - dI) ** 2).sum(1).mean()

# Flow-map BTM: stop-gradient transport term + identity on the data
out = T(I)
with torch.no_grad():
    _, dT = torch.func.jvp(T, (I,), (dI,))           # dI . grad T(I)
    target = out + dT
loss = ((out - target) ** 2).sum(1).mean() + lam * ((T(x1) - x1) ** 2).sum(1).mean()
```

## Package

| module | content |
|---|---|
| `btm/interpolants.py` | $\alpha_s=(1-s)^a$ and the piecewise self-stopping schedule (eq. 72) |
| `btm/targets.py` | the five weighted atoms, the spiral / Swiss roll, zero-padding to $\mathbb R^d$ |
| `btm/exact.py` | exact population fields for atomic targets (BTM, EqM; eqs. 49–50) and the Coulomb field (eq. 14) |
| `btm/losses.py` | BTM, EqM (eq. 22), flow-map BTM (eq. 21), Drifting (eq. 73) |
| `btm/models.py` | MLP, residual map $T = x + \mathrm{MLP}(x)$, training loop |
| `btm/sampling.py` | Euler/Heun with per-particle freezing, map iteration |
| `btm/metrics.py`, `btm/plotting.py` | basin masses, MAE, distances; poster palette |

`pytest tests/` takes about 4 s on CPU. The tests check, among other things, that the exact BTM field gives the right basin masses and that the map loss vanishes at the true map.

## Reproducing the figures

```bash
bash scripts/reproduce_all.sh            # all figures, GPU recommended
python scripts/fig3_basins.py --fast     # any single figure; --fast = short CPU smoke run
```

Every script writes `figures/<name>.png|pdf` and `results/<name>.json`. The table lists the numbers we obtained (one NVIDIA A10, default arguments, seed 0) next to the paper's values.

| figure | script | what it shows | this repo | paper |
|---|---|---|---|---|
| 2 | `fig2_iterated_map.py` | one-step map on 5 atoms, iterates $T^k$ | $T^1$ mass MAE 0.001; mean dist. to atoms 0.04 → 0.005 → 0.001 | iterates sharpen |
| 3 | `fig3_basins.py` | basins, BTM vs EqM at κ = 0.8 | MAE **0.003** (BTM) vs **0.105** (EqM) | 0.005 vs 0.102 |
| 4 | `fig4_spiral_flow_vs_map.py` | 6-D spiral: flow vs map, $T^1$/$T^3$ | median distance to data: flow 0.002; $T^1$ 0.012 → $T^3$ 0.002; longer-trained $T^1$ 0.009 | qualitative |
| 6 | `fig6_drifting.py` | one-step BTM vs Drifting, 6-D spiral | median distance: BTM 0.021 (linear) / 0.023 (piecewise); Drifting 0.049 / 0.037 / 0.056 (Gauss 1.0 / 0.5 / cosine) | qualitative |
| 7 | `fig7_kappa_sweep.py` | mass MAE vs κ, 3 seeds | EqM 0.003 → 0.120 (κ 0 → 0.9); BTM ≈ 0.003 flat | EqM grows with κ, BTM flat |
| 8 | `fig8_hitting_time.py` | fraction of particles stopped vs $t$ | 99 % at $t$ = 4.1 (a = 1), 6.5 (a = 2); MAE 0.005 / 0.002 | ≈ 4 and ≈ 6 |
| 9 | `fig9_coulomb.py` | training-free Coulomb sampler, Swiss roll in $d$ = 5 | 91 % of particles stopped at $t$ = 30, median dist. 0.003 | qualitative |

Approximate runtimes on one A10: figures 2, 3 and 8 take a few minutes each; 7 takes about 15 min; 4, 6 and 9 take 30–60 min.

Notes on choices that are not fixed by the paper:

- **Exact fields.** For atomic targets, `btm.exact.atom_field` computes the population minimiser of each loss by quadrature. Figures 3, 7 and 8 report it alongside the trained networks as a noise-free reference: exact BTM masses match $p$ to Monte-Carlo error, and exact EqM at κ = 0.8 has MAE 0.095.
- **Sampler.** BTM and EqM use the same Euler sampler. A particle is frozen when $|b| < 0.02$ (figs. 3, 7) or within δ = 0.02 of an atom (fig. 8).
- **Fig. 8 clock.** With $\alpha_s=(1-s)^a$ the field is $a$ times faster. We integrate $b/a$ so that the curves for different $a$ share one clock, as in the paper.
- **Map parametrisation.** All maps (figs. 2, 4, 6) use $T = x + \mathrm{MLP}(x)$ with a zero-initialised last layer, so training starts from $X_0 = \mathrm{id}$ (eq. 18), together with a wider network (512 × 4); λ = 30 in 2D (fig. 2, 50k steps) and λ = 1 in 6-D. With a plain MLP the 6-D map collapsed to a blob within our budget.
- **Iterating a learned map.** With the converged 2-D map, iterating moves the stragglers onto the atoms and keeps the weights (mass MAE 0.002 at $T^3$). A briefly trained map (5k steps, plain MLP) instead lets the smallest atom lose mass under iteration.

## Follow-up

[Scalable Beckmann Maps](https://tullebulle.github.io/projects/sbm/) ([arXiv 2611.28286](https://arxiv.org/abs/2611.28286), [code](https://github.com/shiyiwang958/Scalable-Beckmann-Maps)) scales flow-map BTM to one-step FID 1.6 on ImageNet 256, with guidance, text-to-image and world models.

## Citation

```bibtex
@inproceedings{lee2026beckmann,
  title     = {Beckmann Transport Models: From Autonomous Flows to One-Step Maps},
  author    = {Lee, Cheuk-Kit and Coeurdoux, Florentin and Chen, Yuyuan and Tang, Sophia
               and Potaptchik, Peter and Du, Yilun and Albergo, Michael S.
               and Vanden-Eijnden, Eric},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```
