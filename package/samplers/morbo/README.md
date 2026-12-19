---
author: Hiroaki NATSUME
title: MORBO Sampler
description: A Bayesian optimization sampler for expensive multi-objective problems with support for mixed-integer variables and nonlinear constraints.
tags: [sampler, multi-objective, constrained optimization]
optuna_versions: [5.1.0]
license: MIT License
---

## Abstract

MORBOSampler implements [MORBO](https://proceedings.mlr.press/v180/daulton22a.html) (Multi-Objective Regionalized Bayesian Optimization) for problems where each evaluation is costly, such as engineering simulations. It maintains multiple trust regions around promising designs and fits local Gaussian process models to the objectives and constraints in each region.

This SciPy implementation uses Thompson sampling to compare candidates across regions. For each batch, it prioritizes feasible candidates with the largest sampled hypervolume improvement. If no candidate is predicted to be feasible, it selects the one with the smallest total constraint violation.

## APIs

`MORBOSampler` supports at least two objectives and a fixed numeric search space.
Categorical and conditional parameters are unsupported.

All eight arguments are optional and keyword-only.

| Argument           | Type                                    | Default | Meaning                                                                                                                                                            |
| ------------------ | --------------------------------------- | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `n_startup_trials` | `int` or `None`                         | `None`  | Total initial trials shared by all regions. Defaults to `2*d + 2` for `d` nonconstant parameters.                                                                  |
| `n_trust_region`   | `int`                                   | `5`     | Number of trust regions.                                                                                                                                           |
| `batch_size`       | `int`                                   | `10`    | Number of proposals per regular model update.                                                                                                                      |
| `raw_samples`      | `int`                                   | `512`   | Candidate count per region for each proposal. Exact posterior sampling scales cubically with this count.                                                           |
| `budget`           | `int`                                   | `500`   | Number of completed trials, including startup, over which MORBO reduces the probability of changing each variable.                                                 |
| `reference_point`  | `Sequence[float]` or `None`             | `None`  | Hypervolume reference point in original objective units, worse than the front of interest. By default, the sampler adds a margin beyond the feasible Pareto front. |
| `search_space`     | `dict[str, BaseDistribution]` or `None` | `None`  | Fixed numeric distributions. If omitted, the first independent trial discovers the space and counts toward startup.                                                |
| `seed`             | `int` or `None`                         | `None`  | Random seed for reproducible sampling.                                                                                                                             |

Include at least one nonconstant numeric parameter. Constant numeric parameters do not count toward the dimension. A fixed reference point must have one finite value per objective in study order. Automatic inference follows the authors' [feasible front](https://github.com/facebookresearch/morbo/blob/be9c06243e80de1dffca236e1635f4261395896d/morbo/state.py#L361-L389) and uses a 10% margin on the objective ranges (absolute values for a single point), with a minimum margin of 1e-8. Until a feasible observation exists, it uses all observations.

The initial design uses scrambled Sobol points. Set `n_startup_trials` below the planned total to allow model-guided proposals.

### Trial count and search schedule

For most runs, set only `n_trials` in `study.optimize()`. The example runs
30 trials with MORBO's default `budget=500`. Each call to `study.optimize()`
adds up to `n_trials` trials to the study.

Set `budget` only if you want to adjust how quickly MORBO reduces the
probability of changing each variable when generating candidates. For example,
`budget=300` reduces this probability sooner than the default. MORBO updates
the probability at batch boundaries. Sampling can continue past `budget`
at the final probability. Keep the same `budget` when resuming a study.

## Installation

```shell
pip install optunahub "optuna==5.1.0" "numpy>=1.26" "scipy>=1.11"
```

Tested with Python 3.12 and Optuna 5.1.0. This sampler uses Optuna's internal
non-domination ranking and hypervolume APIs. Keep Optuna pinned to 5.1.0 until
compatibility with a newer release has been verified.

## Example

```python
import optuna
from optuna.distributions import FloatDistribution
from optuna.distributions import IntDistribution
import optunahub


mod = optunahub.load_module(package="samplers/morbo")
space = {"x": FloatDistribution(-2, 2), "ribs": IntDistribution(1, 9, step=2)}
sampler = mod.MORBOSampler(search_space=space, seed=42)
study = optuna.create_study(directions=["minimize", "minimize"], sampler=sampler)


def objective(trial: optuna.Trial) -> tuple[float, float]:
    x = trial.suggest_float("x", -2, 2)
    ribs = trial.suggest_int("ribs", 1, 9, step=2)
    trial.set_constraint("limit", x * x - ribs / 2)
    return x * x + ribs / 10, (x - 1) ** 2 + 1 / ribs


study.optimize(objective, n_trials=30)
print(study.best_trials)
```

To run from the registry checkout before publication, replace the loading line
with `mod = optunahub.load_local_module("samplers/morbo", registry_root="package")`
and run the example from the repository root.

## Others

### Implementation notes

Optuna computes the constrained ranks and the hypervolume contributions used to
select trust region centers. For candidate selection, MORBO evaluates hypervolume
improvement in batches using a two-objective formula or Optuna's non-dominated
box decomposition for three or more objectives. Box decomposition can be costly
above four objectives.

Joint posterior sampling adds a diagonal jitter of 1e-8. If Cholesky factorization fails, the sampler rebuilds the covariance and retries with 1e-7 and then 1e-6. These retries leave the training nugget unchanged. A persistent failure raises an error. After a proposal error, the next sampling call rebuilds the trust regions from completed batches. When using ask/tell, close any failed running trial before continuing.

See the [supplement](https://proceedings.mlr.press/v180/daulton22a/daulton22a-supp.pdf) and the [authors' code](https://github.com/facebookresearch/morbo). This SciPy implementation uses concentrated likelihood, warm starts, at most ten L-BFGS-B iterations, and a fixed nugget of 1e-6. It uses five-percent upper winsorization for minimization objectives. Initial length is 0.8, the failure threshold is max(10, d // 3), and expansion is disabled as in appendix D. Success uses strictly positive feasible gain or improved violation. Below 0.01 a restart batch uses random positive hypervolume scalarization over Sobol candidates and previous restart observations, with standard normal draws until two are available. No additional tabu timer is used.

Use the same seed, parameter order and options when resuming. State is rebuilt by replaying the completed batches, which can take time. Keep all constraint names fixed. Set each signed residual with `trial.set_constraint`, with positive values marking violations. Use comparable residual scales because violations are summed.

Each local GP uses at most 2,000 observations. When the training window exceeds that limit, the nearest observations to its center are selected from the full history as in the [authors' implementation](https://github.com/facebookresearch/morbo/blob/be9c06243e80de1dffca236e1635f4261395896d/morbo/trust_region.py#L472-L504). Exact GP fitting can still be expensive for large studies.

### Region coordination

This implementation follows the authors' [candidate selection](https://github.com/facebookresearch/morbo/blob/be9c06243e80de1dffca236e1635f4261395896d/morbo/gen.py#L196-L271)
and [center selection](https://github.com/facebookresearch/morbo/blob/be9c06243e80de1dffca236e1635f4261395896d/morbo/trust_region.py#L771-L813)
for these decisions.

- Each region jointly samples its candidates and the pending batch points inside its bounds. Pending points outside the region do not enter its improvement calculation.
- A positive sampled feasible improvement takes priority. If no candidate improves the hypervolume, each region with feasible candidates draws its own random weights for a weighted sum. Scores can therefore reflect different preferences across regions. If all samples are infeasible, the smallest total violation wins.
- Centers favor unclaimed global Pareto points within the region. If none are available locally, a region may move to an unclaimed Pareto point elsewhere.

### Discrete variables and failed trials

Inputs are normalized to the unit cube. Integer and stepped variables are projected to the native grid. Logarithmic scales are supported. This extension removes duplicate candidates within each local pool and rejects points outside the region after rounding. If all local pools are empty, the sampler tries a global random pool. Repeats remain possible on coarse grids.

Use `study.optimize(n_jobs=1)` or issue synchronous asks through one coordinator. Finish each batch before the next. The sampler records the batch start, proposal slot and region in the trial system attribute `morbo:assignment`. Each failed or pruned trial consumes its slot. After all slots have been issued, random replacements fill the batch. Completed replacements and global fallback points contribute training data, with region ID `-1` excluding them from region counters and restart assignments. A failed restart is retried for the affected region. Trials without assignment metadata are treated as unassigned. Resume with the same sampler version and settings.

### Synchronous batches

Startup uses the remaining initial design, regular batches use `batch_size`, and restarts request one point per restarting region. With an inferred space, complete the discovery trial alone. After the first ask has sampled its parameters, read `remaining_in_batch` before telling any results. It counts additional asks available at that moment. Repeat this block for each batch, including any replacements after failures.

```python
batch = [study.ask(fixed_distributions=space)]
for _ in range(sampler.remaining_in_batch):
    batch.append(study.ask(fixed_distributions=space))
for trial in batch:
    study.tell(trial, objective(trial))
```

### Tests

From the registry root, run `python -m unittest package.samplers.morbo.test_morbo` with the dependencies above.

### Citation

If you use MORBOSampler in your research, please cite the [original MORBO paper](https://proceedings.mlr.press/v180/daulton22a.html).

```bibtex
@InProceedings{pmlr-v180-daulton22a,
  author    = {Daulton, Samuel and Eriksson, David and Balandat, Maximilian and Bakshy, Eytan},
  title     = {Multi-objective {Bayesian} optimization over high-dimensional search spaces},
  booktitle = {Proceedings of the Thirty-Eighth Conference on Uncertainty in Artificial Intelligence},
  series    = {Proceedings of Machine Learning Research},
  volume    = {180},
  pages     = {507--517},
  year      = {2022},
  publisher = {PMLR},
  url       = {https://proceedings.mlr.press/v180/daulton22a.html}
}
```
