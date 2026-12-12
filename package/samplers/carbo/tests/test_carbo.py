from __future__ import annotations

from collections.abc import Sequence
import warnings

import optuna
from optuna.samplers._base import _CONSTRAINTS_KEY
from optuna.trial import FrozenTrial
from optuna.trial import Trial
import optunahub
import pytest


# NOTE(nabenabe): This file content is mostly copied from the Optuna repository.
CARBOSampler = optunahub.load_local_module(
    package="samplers/carbo", registry_root="package/"
).CARBOSampler


@pytest.mark.parametrize("constraint_value", [-1.0, 0.0, 1.0, -float("inf"), float("inf")])
def test_constraints_func(constraint_value: float) -> None:
    n_trials = 5
    constraints_func_call_count = 0

    def constraints_func(trial: FrozenTrial) -> Sequence[float]:
        nonlocal constraints_func_call_count
        constraints_func_call_count += 1

        return (constraint_value + trial.number,)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
        sampler = CARBOSampler(
            n_startup_trials=2, constraints_func=constraints_func, n_local_search=4
        )

    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(lambda t: t.suggest_float("x", 0, 1), n_trials=n_trials)

    assert len(study.trials) == n_trials
    assert constraints_func_call_count == n_trials
    for trial in study.trials:
        for x, y in zip(trial.system_attrs[_CONSTRAINTS_KEY], (constraint_value + trial.number,)):
            assert x == y


def test_constraints_func_nan() -> None:
    n_trials = 5

    def constraints_func(_: FrozenTrial) -> Sequence[float]:
        return (float("nan"),)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
        sampler = CARBOSampler(
            n_startup_trials=2, constraints_func=constraints_func, n_local_search=4
        )

    study = optuna.create_study(direction="minimize", sampler=sampler)
    with pytest.raises(ValueError):
        study.optimize(
            lambda t: t.suggest_float("x", 0, 1),
            n_trials=n_trials,
        )

    trials = study.get_trials()
    assert len(trials) == 1  # The error stops optimization, but completed trials are recorded.
    assert all(0 <= x <= 1 for x in trials[0].params.values())  # The params are normal.
    assert trials[0].values == list(trials[0].params.values())  # The values are normal.
    assert trials[0].system_attrs[_CONSTRAINTS_KEY] is None  # None is set for constraints.


@pytest.mark.skipif(not hasattr(Trial, "set_constraint"), reason="Requires Optuna 5")
def test_named_constraints() -> None:
    sampler = CARBOSampler(
        seed=1,
        n_startup_trials=5,
        deterministic_objective=True,
        n_local_search=8,
        input_noise_rads={"x": 0.01},
    )
    study = optuna.create_study(sampler=sampler)
    for x in (0.05, 0.25, 0.5, 0.75, 0.90):
        study.enqueue_trial({"x": x})

    def objective(trial: Trial) -> float:
        x = trial.suggest_float("x", 0.0, 1.0)
        constraints = {"lower": 0.65 - x, "upper": x - 0.95}
        for name in sorted(constraints, reverse=bool(trial.number % 2)):
            trial.set_constraint(name, constraints[name])
        return x

    study.optimize(objective, n_trials=6)
    assert 0.65 <= study.trials[-1].params["x"] <= 0.95
    assert 0.65 <= sampler.get_robust_trial(study).params["x"] <= 0.95


@pytest.mark.skipif(not hasattr(Trial, "set_constraint"), reason="Requires Optuna 5")
def test_explicit_constraints_take_precedence() -> None:
    sampler = CARBOSampler(
        n_local_search=8, input_noise_rads={"x": 0.01}, constraints_func=lambda _: (1.0,)
    )
    study = optuna.create_study(sampler=sampler)
    trial = study.ask()
    trial.set_constraint("limit", -1.0)
    study.tell(trial, 0.0)
    assert study.trials[0].constraints == {"limit": -1.0}


@pytest.mark.skipif(not hasattr(Trial, "set_constraint"), reason="Requires Optuna 5")
def test_inconsistent_constraint_names() -> None:
    sampler = CARBOSampler(n_local_search=8, input_noise_rads={"x": 0.01}, n_startup_trials=2)
    study = optuna.create_study(sampler=sampler)
    for name in ("lower", "upper"):
        trial = study.ask()
        x = trial.suggest_float("x", 0.0, 1.0)
        trial.set_constraint(name, -1.0)
        study.tell(trial, x)

    with pytest.raises(ValueError, match="constraint names"):
        study.ask().suggest_float("x", 0.0, 1.0)
