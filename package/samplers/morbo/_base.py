"""Fixed-domain Optuna 5.1 adapter. Bundled locally for OptunaHub isolation."""

from __future__ import annotations

from typing import Any

import numpy as np
import optuna
from optuna.distributions import BaseDistribution
from optuna.distributions import FloatDistribution
from optuna.distributions import IntDistribution
from optuna.study import Study
from optuna.trial import FrozenTrial
from optuna.trial import TrialState as State


def numeric(space: dict[str, BaseDistribution]) -> dict[str, BaseDistribution]:
    if not all(isinstance(d, (FloatDistribution, IntDistribution)) for d in space.values()):
        raise TypeError("Only fixed numeric parameters are supported.")
    return {k: d for k, d in space.items() if not d.single()}


class Grid:
    def __init__(self, space: dict[str, BaseDistribution]) -> None:
        self.space: dict[str, FloatDistribution | IntDistribution] = {}
        for name, dist in space.items():
            if not isinstance(dist, (FloatDistribution, IntDistribution)):
                raise TypeError("Only fixed numeric parameters are supported.")
            self.space[name] = dist
        self.steps = [(j, d) for j, d in enumerate(self.space.values()) if d.step is not None]

    def encode(self, params: dict[str, Any]) -> list[float]:
        return [
            np.log(params[k] / d.low) / np.log(d.high / d.low)
            if d.log
            else (params[k] - d.low) / (d.high - d.low)
            for k, d in self.space.items()
        ]

    def repair(self, x: np.ndarray) -> np.ndarray:
        z = np.clip(x, 0.0, 1.0)
        for j, d in self.steps:
            if d.log:
                z[..., j] = np.log(
                    np.rint(d.low * (d.high / d.low) ** z[..., j]) / d.low
                ) / np.log(d.high / d.low)
            else:
                n = round((d.high - d.low) / d.step)
                z[..., j] = np.rint(n * z[..., j]) / n
        return z

    def decode(self, z: np.ndarray) -> dict[str, Any]:
        params = {}
        for (k, d), v in zip(self.space.items(), z):
            val = d.low * (d.high / d.low) ** v if d.log else d.low + (d.high - d.low) * v
            if d.step is not None:
                val = d.low + round((val - d.low) / d.step) * d.step
            params[k] = (int if isinstance(d, IntDistribution) else float)(
                max(d.low, min(val, d.high))
            )
        return params


class Adapter(optuna.samplers.BaseSampler):
    owner: np.ndarray
    _assignment = "morbo:assignment"

    def __init__(
        self,
        search_space: dict[str, BaseDistribution] | None,
        seed: int | None,
        n_startup_trials: int | None,
        batch_size: int,
    ) -> None:
        if n_startup_trials is not None and (
            type(n_startup_trials) is not int or n_startup_trials < 1
        ):
            raise ValueError("n_startup_trials must be a positive integer.")
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer.")
        self.space = None if search_space is None else numeric(search_space)
        if self.space == {}:
            raise ValueError("Provide at least one nonconstant numeric parameter.")
        self._remaining = 0
        self.seed = int(np.random.SeedSequence(seed).entropy)
        self.n_startup_trials = n_startup_trials
        self.batch_size = batch_size
        self._random = optuna.samplers.RandomSampler(seed=self.seed % 2**32)
        self.start = 0
        self._key: tuple[object, ...] | None = None

    @property
    def remaining_in_batch(self) -> int:
        """Additional asks available immediately after sampling the latest trial."""
        return self._remaining

    def reseed_rng(self) -> None:
        raise RuntimeError("Use n_jobs=1 or a single synchronous ask/tell coordinator.")

    def infer_relative_search_space(
        self, study: Study, trial: FrozenTrial
    ) -> dict[str, BaseDistribution]:
        if len(study.directions) < 2:
            raise ValueError("At least two objectives required.")
        if self.space is not None:
            return self.space
        rows = study.get_trials(deepcopy=False, states=(State.COMPLETE,))
        if not rows:
            self._remaining = 0
            return {}
        space = numeric(rows[0].distributions)
        if not space:
            raise ValueError("Provide at least one nonconstant numeric parameter.")
        return space

    def sample_independent(
        self,
        study: Study,
        trial: FrozenTrial,
        param_name: str,
        param_distribution: BaseDistribution,
    ) -> Any:
        numeric({param_name: param_distribution})
        if self.space is not None or study.get_trials(deepcopy=False, states=(State.COMPLETE,)):
            raise ValueError("Use a fixed numeric search space.")
        return self._random.sample_independent(study, trial, param_name, param_distribution)

    def initial(self, d: int) -> int:
        return 2 * d + 2

    def propose(self, x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        raise NotImplementedError

    def design(self) -> np.ndarray:
        raise NotImplementedError

    def sample_relative(
        self, study: Study, trial: FrozenTrial, search_space: dict[str, BaseDistribution]
    ) -> dict[str, Any]:
        if not search_space:
            return {}
        rows = study.get_trials(deepcopy=False, states=(State.COMPLETE,))
        pending = [
            t
            for t in study.get_trials(deepcopy=False, states=(State.RUNNING,))
            if t.number < trial.number
        ]
        n = len(rows)
        key = (
            study.study_name,
            id(study._storage),
            tuple(search_space.items()),
            tuple(study.directions),
        )
        if self._key != key or n < self.start:
            self.d = len(search_space)
            self.grid = Grid(search_space)
            self.sign = np.array([1 if a.name == "MINIMIZE" else -1 for a in study.directions])
            self.m = len(self.sign)
            self.n0 = self.n_startup_trials or self.initial(self.d)
            self.start = 0
            self.points = self.grid.repair(self.design())
            self._key = key
        while n >= self.start + len(self.points):
            end = self.start + len(self.points)
            hist = rows[:end]
            if pending and pending[0].number < hist[-1].number:
                raise RuntimeError("Finish the current batch.")
            names = sorted(hist[0].constraints)
            if any(sorted(t.constraints) != names for t in hist):
                raise ValueError("Use consistent named constraints.")
            if any(
                t.distributions != search_space and numeric(t.distributions) != search_space
                for t in hist
            ):
                raise ValueError("Search space changed.")
            x = np.array([self.grid.encode(t.params) for t in hist])
            y = np.column_stack(
                (
                    np.asarray([t.values for t in hist]) * self.sign,
                    np.array([[t.constraints[k] for k in names] for t in hist]),
                )
            )
            if not np.isfinite(y).all():
                raise ValueError("Expected finite observations.")
            rng = np.random.default_rng([self.seed, end, 1])
            # A failed proposal may already have updated the trust regions.
            # Invalidate the cache until the whole batch is ready for replay.
            self._key = None
            if self.start:
                # Trial numbers include failed and pruned attempts. Recover the
                # actual assignments in trial-number order, also during replay.
                owners = []
                for row in hist[self.start :]:
                    batch, slot, region = row.system_attrs.get(self._assignment, (-1, -1, -1))
                    owners.append(region if batch == self.start and slot >= 0 else -1)
                self.owner = np.asarray(owners, dtype=int)
            points = self.propose(x, y, rng)
            if not np.isfinite(points).all():
                raise FloatingPointError("Non-finite MORBO proposal.")
            self.points = self.grid.repair(points)
            self.start = end
            self._key = key
        pos = n + len(pending) - self.start
        if pos >= len(self.points):
            raise RuntimeError("Finish the current batch.")
        # Each attempt consumes one slot, even if the solver later fails.
        first = rows[self.start - 1].number + 1 if self.start else 0
        slot = trial.number - first
        if slot < len(self.points):
            point = self.points[slot]
            region = int(self.owner[slot]) if self.start else -1
        else:
            point = np.random.default_rng([self.seed, trial.number, 2]).random(self.d)
            region = -1
        study._storage.set_trial_system_attr(
            trial._trial_id, self._assignment, [self.start, slot, region]
        )
        self._remaining = len(self.points) - pos - 1
        return self.grid.decode(point)
