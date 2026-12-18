"""MORBO, Algorithm 1 and supplementary sections A, B and D."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from optuna.distributions import BaseDistribution
from optuna.study import Study
from optuna.trial import FrozenTrial
from scipy.spatial import cKDTree
from scipy.stats import qmc

from ._base import Adapter
from ._gp import GP
from ._hv import contribution
from ._hv import hvi
from ._hv import ranks
from ._hv import reference
from ._hv import violation


def sobol(n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    return qmc.Sobol(d, seed=int(rng.integers(2**32))).random_base2(int(np.ceil(np.log2(n))))[:n]


def _unique(z: np.ndarray) -> np.ndarray:
    """Keep first occurrences in proposal order, without sorting every column."""
    rows = np.ascontiguousarray(z).view(np.dtype((np.void, z.dtype.itemsize * z.shape[1])))
    ids = np.unique(rows, return_index=True)[1]
    return z[np.sort(ids)] if len(ids) < len(z) else z


def _best_candidate(
    draws: np.ndarray, count: int, front: np.ndarray, ref: np.ndarray, rng: np.random.Generator
) -> tuple[int, tuple[int, float]]:
    """Rank candidates by feasible gain, then scalarization, then violation."""
    m = len(ref)
    cv = violation(draws, m)
    feasible = np.flatnonzero(cv[:count] == 0)
    if not len(feasible):
        i = np.argmin(cv[:count])
        return i, (1, -cv[i])

    pending = draws[count:][cv[count:] == 0, :m]
    local = np.vstack((front, pending)) if len(pending) else front
    f = draws[feasible, :m]
    gain = hvi(local, f, ref)
    i = np.argmax(gain)
    if gain[i] > 0:
        return feasible[i], (3, gain[i])
    score = -f @ rng.dirichlet(np.ones(m))
    i = np.argmax(score)
    return feasible[i], (2, score[i])


class MORBOSampler(Adapter):
    """Constrained multi-objective regionalized Bayesian optimization."""

    def __init__(
        self,
        *,
        n_startup_trials: int | None = None,
        n_trust_region: int = 5,
        batch_size: int = 10,
        raw_samples: int = 512,
        budget: int = 500,
        reference_point: Sequence[float] | None = None,
        search_space: dict[str, BaseDistribution] | None = None,
        seed: int | None = None,
    ) -> None:
        super().__init__(search_space, seed, n_startup_trials, batch_size)
        if any(type(v) is not int or v < 1 for v in (n_trust_region, raw_samples, budget)):
            raise ValueError("Use positive integer counts.")
        self.regions = n_trust_region
        self.raw = raw_samples
        self.budget = budget
        self.ref = None if reference_point is None else np.array(reference_point, dtype=float)
        if self.ref is not None and (
            self.ref.ndim != 1 or self.ref.size < 2 or not np.isfinite(self.ref).all()
        ):
            raise ValueError("reference_point must be a finite vector with at least two values.")

    def before_trial(self, study: Study, trial: FrozenTrial) -> None:
        if self.ref is not None and self.ref.size != len(study.directions):
            raise ValueError("reference_point must have one value per objective.")

    def design(self) -> np.ndarray:
        return sobol(self.n0, self.d, np.random.default_rng(self.seed))

    def update(self, y: np.ndarray, ref: np.ndarray) -> None:
        m = self.m
        if len(y) == self.n0:
            self.length = np.full(self.regions, 0.8)
            self.fail = np.zeros(self.regions, int)
            self.center = np.full(self.regions, -1, int)
            self.ard: list[list[np.ndarray] | None] = [None] * self.regions
            self.restarts: list[int] = []
            self.restarting = False
            return
        if self.restarting:
            for i, j in enumerate(self.owner):
                if j < 0:
                    continue
                self.restarts.append(self.start + i)
                self.center[j] = self.start + i
                self.fail[j] = 0
                self.length[j] = 0.8
                self.ard[j] = None
            self.restarting = False
            return
        old, new = y[: self.start], y[self.start :]
        cv = violation(y, m)
        front = old[(ranks(old, m, first_only=True) == 0) & (cv[: self.start] == 0), :m]
        gains = hvi(front, new[:, :m], ref)
        for j in range(self.regions):
            ids = np.flatnonzero(self.owner == j)
            if not len(ids):
                continue
            prev = cv[self.center[j]]
            better = (
                cv[self.start + ids] < prev
                if prev > 0
                else (cv[self.start + ids] == 0) & (gains[ids] > 0)
            )
            self.fail[j] = 0 if better.any() else self.fail[j] + len(ids)
            if self.fail[j] >= max(10, self.d // 3):
                self.fail[j] = 0
                self.length[j] *= 0.5

    def restart(
        self, x: np.ndarray, y: np.ndarray, ref: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        self.restarting = True
        self.owner = np.flatnonzero(self.length < 0.01)
        selected: list[np.ndarray] = []
        gps = (
            [GP(x[self.restarts], col) for col in y[self.restarts].T]
            if len(self.restarts) >= 2
            else []
        )
        for _ in self.owner:
            z = self.grid.repair(sobol(self.raw, self.d, rng))
            if self.grid.steps:
                z = _unique(z)
                used = np.vstack((x, selected)) if selected else x
                unused = z[cKDTree(used).query(z)[0] > 1e-10]
                if len(unused):
                    z = unused
            if gps:
                draw = np.column_stack([gp.predict(z, rng) for gp in gps])
            else:
                draw = rng.normal(size=(len(z), y.shape[1]))
            weight = np.maximum(np.abs(rng.normal(size=self.m)), 1e-12)
            scalar = np.maximum((ref - draw[:, : self.m]) / weight, 0).min(1)
            selected.append(z[np.lexsort((-scalar, violation(draw, self.m)))[0]])
        return np.asarray(selected)

    def models(
        self, x: np.ndarray, y: np.ndarray, pf: np.ndarray, r: np.ndarray
    ) -> list[tuple[np.ndarray, np.ndarray, list[GP], float]]:
        m = self.m
        chosen: set[int] = set()
        models = []
        for j, L in enumerate(self.length):
            local = np.arange(len(x))
            if self.center[j] >= 0:
                local = np.flatnonzero(np.max(abs(x - x[self.center[j]]), 1) <= L / 2 + 1e-12)
            # Prefer unclaimed global Pareto points inside this region, then
            # allow relocation as in the authors' trust_region.py.
            available = [i for i in pf if i not in chosen]
            if available:
                local_set = set(local)
                idx = next((i for i in available if i in local_set), available[0])
            else:
                ordered = local[np.argsort(r[local])]
                idx = next((i for i in ordered if i not in chosen), pf[0])
            self.center[j] = idx
            chosen.add(idx)
            distance = abs(x - x[idx])
            ids = np.flatnonzero(distance.max(1) <= L + 1e-12)
            minimum = min(len(x), 250, 2 * self.d)
            if len(ids) < minimum or len(ids) > 2000:
                count = minimum if len(ids) < minimum else 2000
                ids = np.argsort(np.linalg.norm(distance, axis=1))[:count]
            train = y[ids]
            train[:, :m] = np.minimum(train[:, :m], np.percentile(train[:, :m], 95, axis=0))
            params = self.ard[j] or [None] * y.shape[1]
            inputs = x[ids]
            gps = [GP(inputs, col, t) for col, t in zip(train.T, params)]
            self.ard[j] = [gp.theta for gp in gps]
            active = pf[distance[pf].max(1) <= L / 2 + 1e-12]
            models.append((x[idx], x[active] if len(active) else x[[idx]], gps, L))
        return models

    def propose(self, x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        m = self.m
        r = ranks(y, m)
        pf = np.flatnonzero(r == 0)
        # Rank zero consists either of the feasible Pareto front or of
        # the least-violating points, which can dominate each other.
        feasible = violation(y[pf[:1]], m)[0] == 0
        front = y[pf, :m] if feasible else y[:0, :m]
        ref = self.sign * self.ref if self.ref is not None else reference(front, y[:, :m])
        self.update(y, ref)
        if (self.length < 0.01).any():
            return self.restart(x, y, ref, rng)
        pf = pf[np.argsort(-contribution(y[pf, :m], ref, pareto=feasible))]
        models = self.models(x, y, pf, r)
        b = max(2, self.budget - self.n0)
        prob = min(20 / self.d, 1) * (
            1 - 0.5 * np.log(np.clip(len(x) - self.n0, 1, b)) / np.log(b)
        )
        selected = np.empty((0, self.d))
        owners: list[int] = []
        for _ in range(self.batch_size):
            best = (0, -np.inf)
            point = None
            excluded = cKDTree(np.vstack((x, selected)))
            for j, (center, pool, gps, L) in enumerate(models):
                lo, hi = np.maximum(center - L / 2, 0), np.minimum(center + L / 2, 1)
                z = pool[rng.integers(len(pool), size=self.raw)]
                mask = rng.random(z.shape) < prob
                missing = np.flatnonzero(~mask.any(1))
                mask[missing, rng.integers(self.d, size=len(missing))] = True
                z = self.grid.repair(
                    np.where(mask, lo + sobol(self.raw, self.d, rng) * (hi - lo), z)
                )
                if self.grid.steps:
                    # Rounding a stepped variable can cross a region boundary.
                    z = _unique(z[((z >= lo - 1e-12) & (z <= hi + 1e-12)).all(axis=1)])
                distances, _ = excluded.query(z, distance_upper_bound=2.0e-10)
                z = z[distances > 1.0e-10]
                if not len(z):
                    continue
                # As in the authors' gen.py, jointly resample pending points
                # inside this region and break zero-gain ties per region.
                pending = selected[((selected >= lo - 1e-12) & (selected <= hi + 1e-12)).all(1)]
                both = np.vstack((z, pending)) if len(pending) else z
                draws = np.column_stack([gp.predict(both, rng) for gp in gps])
                i, priority = _best_candidate(draws, len(z), front, ref, rng)
                if priority > best:
                    best = priority
                    point, owner = z[i], j
            if point is None:
                # No local candidate survived. Global exploration supplies
                # training data but cannot change any region's counters.
                pool = self.grid.repair(rng.random((self.raw, self.d)))
                point, owner = pool[np.argmax(excluded.query(pool)[0] > 1e-10)], -1
            selected = np.vstack((selected, point))
            owners.append(owner)
        self.owner = np.asarray(owners)
        return selected
