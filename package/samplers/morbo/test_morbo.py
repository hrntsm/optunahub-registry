"""Regression tests for Optuna 5.1. Run with python -m unittest package.samplers.morbo.test_morbo."""

from __future__ import annotations

from typing import Any
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import optuna
from optuna._hypervolume import compute_hypervolume
from optuna.distributions import FloatDistribution
from optuna.distributions import IntDistribution
from optuna.trial import TrialState

from ._base import Grid
from ._hv import hvi
from ._hv import reference
from .sampler import _best_candidate
from .sampler import _unique
from .sampler import MORBOSampler


SPACE = {"x": FloatDistribution(0, 1)}


def fresh() -> MORBOSampler:
    return MORBOSampler(
        search_space=SPACE,
        seed=19,
        n_startup_trials=3,
        n_trust_region=3,
        batch_size=3,
        raw_samples=12,
    )


class TestMORBO(TestCase):
    def test_single_candidate_and_constants(self) -> None:
        space = {**SPACE, "fixed": FloatDistribution(1, 1), "count": IntDistribution(3, 3)}
        for explicit in (True, False):
            s = MORBOSampler(
                search_space=space if explicit else None,
                seed=3,
                raw_samples=1,
                n_trust_region=1,
                batch_size=1,
            )
            study = optuna.create_study(sampler=s, directions=["minimize"] * 2)
            for i in range(6):
                t = study.ask(fixed_distributions=space)
                self.assertEqual(t.params["fixed"], 1)
                self.assertEqual(t.params["count"], 3)
                if i == 1:
                    self.assertEqual(s.remaining_in_batch, 2)
                t.set_constraint("limit", 1 if i < 4 else 0)
                study.tell(t, [i, -i])
            self.assertEqual(study.trials[-1].system_attrs["morbo:assignment"], [5, 0, 0])
            self.assertEqual(study.best_trials[0].number, 4)

    def test_input_validation(self) -> None:
        for space in ({}, {"x": IntDistribution(3, 3)}):
            with self.assertRaisesRegex(ValueError, "nonconstant"):
                MORBOSampler(search_space=space)
        invalid: list[Any] = [[], [1], [[1, 2]], [np.nan, 2], [3, np.inf]]
        for ref in invalid:
            with self.assertRaisesRegex(ValueError, "reference_point"):
                MORBOSampler(reference_point=ref)
        s = MORBOSampler(reference_point=[1, 2])
        study = optuna.create_study(sampler=s, directions=["minimize"] * 3)
        with self.assertRaisesRegex(ValueError, "one value per objective"):
            study.ask()

    def test_reference_ignores_outliers_after_feasibility(self) -> None:
        observations = np.array([[1e8, 1e8], [2, 4], [4, 1]])
        np.testing.assert_allclose(reference(observations[1:2], observations), [2.2, 4.4])
        np.testing.assert_allclose(reference(observations[1:], observations), [4.2, 4.3])

    def test_local_training_limit(self) -> None:
        s = MORBOSampler(n_trust_region=1)
        s.n0, s.m, s.d = 2001, 2, 1
        y = np.ones((2001, 2))
        s.update(y, np.full(2, 2.0))
        x = np.linspace(0, 0.8, len(y))[:, None]
        with patch("package.samplers.morbo.sampler.GP") as gp:
            s.models(x, y, np.array([0]), np.zeros(len(y)))
        np.testing.assert_array_equal(gp.call_args.args[0], x[:-1])

    def test_rounded_boundary_is_a_local_candidate(self) -> None:
        space = {"x": IntDistribution(0, 5)}
        s = MORBOSampler(
            search_space=space,
            seed=1,
            n_startup_trials=2,
            batch_size=1,
            n_trust_region=1,
            raw_samples=64,
        )
        study = optuna.create_study(sampler=s, directions=["minimize"] * 2)
        for x in (4, 5):
            study.add_trial(
                optuna.trial.create_trial(params={"x": x}, distributions=space, values=[x, x])
            )
        # 0.8 - 0.2 rounds above 0.6. The only unused grid point is on this boundary.
        original = s.update

        def shrink(y: np.ndarray, ref: np.ndarray) -> None:
            original(y, ref)
            s.length[:] = 0.4

        with patch.object(s, "update", shrink):
            t = study.ask(fixed_distributions=space)
        self.assertEqual(t.params["x"], 3)
        self.assertEqual(study.trials[-1].system_attrs["morbo:assignment"], [2, 0, 0])

    def test_failed_slots_and_replay(self) -> None:
        for state in (TrialState.FAIL, TrialState.PRUNED):
            for missing in range(3):
                with self.subTest(state=state, missing=missing):
                    sampler = fresh()
                    study = optuna.create_study(sampler=sampler, directions=["minimize"] * 2)
                    for _ in range(3):
                        t = study.ask(fixed_distributions=SPACE)
                        study.tell(t, [1.0, 1.0])
                    batch = [study.ask(fixed_distributions=SPACE) for _ in range(3)]
                    expected = np.bincount(np.delete(sampler.owner, missing), minlength=3)
                    for i in (2, 0, 1):
                        if i == missing:
                            study.tell(batch[i], state=state)
                        else:
                            study.tell(batch[i], [2.0, 2.0])
                    fill = study.ask(fixed_distributions=SPACE)
                    study.tell(fill, [0.0, 0.0])
                    self.assertEqual(study.trials[-1].system_attrs["morbo:assignment"], [3, 3, -1])
                    first = study.ask(fixed_distributions=SPACE)
                    np.testing.assert_array_equal(sampler.fail, expected)
                    self.assertEqual(sampler.start, 6)
                    study.tell(first, [1.0, 1.0])
                    study.sampler = restored = fresh()
                    trial = study.ask(fixed_distributions=SPACE)
                    np.testing.assert_array_equal(restored.fail, expected)
                    np.testing.assert_array_equal(restored.points, sampler.points)
                    self.assertEqual(trial.params, sampler.grid.decode(sampler.points[1]))

    def test_restart_recovery(self) -> None:
        original = MORBOSampler.update

        def trigger(s: MORBOSampler, y: np.ndarray, ref: np.ndarray) -> None:
            original(s, y, ref)
            if len(y) == s.n0:
                s.length[:2] = 0.005

        with patch.object(MORBOSampler, "update", trigger):
            study = optuna.create_study(directions=["minimize"] * 2, sampler=fresh())
            for _ in range(3):
                study.tell(study.ask(fixed_distributions=SPACE), [1.0, 1.0])
            a = study.ask(fixed_distributions=SPACE)
            self.assertEqual(study.sampler.remaining_in_batch, 1)
            b = study.ask(fixed_distributions=SPACE)
            self.assertEqual(study.sampler.remaining_in_batch, 0)
            study.tell(b, [1.0, 1.0])
            study.tell(a, state=TrialState.FAIL)
            study.tell(study.ask(fixed_distributions=SPACE), [1.0, 1.0])
            study.sampler = s = fresh()
            retry = study.ask(fixed_distributions=SPACE)
            np.testing.assert_array_equal(s.owner, [0])
            self.assertEqual(s.remaining_in_batch, 0)
            self.assertEqual(s.restarts, [3])
            self.assertEqual(s.center[1], 3)
            study.tell(retry, [1.0, 1.0])
            study.sampler = s = fresh()
            study.ask(fixed_distributions=SPACE)
            self.assertEqual(s.restarts, [3, 5])
            np.testing.assert_array_equal(s.length, [0.8] * 3)
            np.testing.assert_array_equal(s.fail, [0] * 3)

    def test_grid_and_empty_region(self) -> None:
        for dist in (IntDistribution(0, 4), FloatDistribution(0, 1, step=0.25)):
            s = MORBOSampler(seed=1, n_trust_region=1, batch_size=1, raw_samples=128)
            s.grid = Grid({"x": dist})
            s.n0, s.m, s.d = 2, 2, 1
            s.sign = np.ones(2)
            x = np.array([[0.5], [0.0]])
            y = np.array([[1.0, 1.0], [2.0, 2.0]])
            s.update(y, np.ones(2))
            for length in (0.3, 0.6):
                s.length[:] = length
                with patch.object(s, "update"):
                    z = s.propose(x, y, np.random.default_rng(8))
                if length == 0.3:
                    self.assertEqual(s.owner[0], -1)
                else:
                    self.assertEqual(s.owner[0], 0)
                    self.assertIn(z[0, 0], (0.25, 0.75))
            np.testing.assert_array_equal(
                _unique(np.array([[0.75], [0.25], [0.75]])), [[0.75], [0.25]]
            )

    def test_shrink_and_unassigned_points(self) -> None:
        s = fresh()
        s.n0, s.m, s.d = 3, 2, 1
        y = np.ones((6, 2))
        s.update(y[:3], np.ones(2) * 2)
        s.center[:] = [0, 1, 2]
        s.start = 3
        s.fail[:] = 9
        s.owner = np.array([2, -1, 2])
        s.update(y, np.ones(2) * 2)
        np.testing.assert_array_equal(s.length, [0.8, 0.8, 0.4])
        np.testing.assert_array_equal(s.fail, [9, 9, 0])

    def test_mixed_directions_and_log_grid(self) -> None:
        s = MORBOSampler(
            seed=4,
            n_startup_trials=4,
            batch_size=2,
            raw_samples=12,
            n_trust_region=2,
            reference_point=[10, -10],
        )
        study = optuna.create_study(sampler=s, directions=["minimize", "maximize"])
        for _ in range(10):
            t = study.ask()
            x = t.suggest_int("k", 1, 16, log=True)
            y = t.suggest_float("depth", 0.1, 0.9, step=0.2)
            self.assertAlmostEqual((y - 0.1) / 0.2, round((y - 0.1) / 0.2))
            t.set_constraint("limit", x - 10.0)
            study.tell(t, [x * y, x - y])
        np.testing.assert_array_equal(s.sign, [1, -1])
        self.assertEqual(s.start, 8)

    def test_local_pending_and_relocation(self) -> None:
        f = np.array([[8.0, 8.0]])
        ref = np.array([10.0, 10.0])
        rng = np.random.default_rng(0)
        z = np.array([[3.0, 3.0], [1.0, 8.0]])
        self.assertEqual(_best_candidate(z, 2, f, ref, rng)[0], 0)
        self.assertEqual(_best_candidate(np.vstack([z, [2.0, 2.0]]), 2, f, ref, rng)[0], 1)
        s = MORBOSampler(n_trust_region=1)
        s.n0, s.m, s.d = 2, 2, 1
        y = np.array([[2.0, 2.0], [1.0, 1.0]])
        s.update(y, ref)
        s.center[0] = 0
        s.length[0] = 0.2
        s.models(np.array([[0.1], [0.9]]), y, np.array([1]), np.array([1, 0]))
        self.assertEqual(s.center[0], 1)

    def test_box_hvi_and_directions(self) -> None:
        for m in (2, 3, 4):
            ref = np.ones(m)
            z = np.random.default_rng(3).random((10, m))
            for front in (z[:0], np.vstack([z[0], z[0], np.maximum(z[0], z[1])])):
                base = compute_hypervolume(front, ref)
                gains = [compute_hypervolume(np.vstack([front, v]), ref) - base for v in z]
                np.testing.assert_allclose(hvi(front, z, ref), gains, atol=1e-12)

    def test_dtlz2(self) -> None:
        for m, constrained in [(2, False), (3, False), (4, False), (3, True)]:
            s = MORBOSampler(
                n_startup_trials=6, seed=9, n_trust_region=2, batch_size=2, raw_samples=12
            )
            study = optuna.create_study(sampler=s, directions=["minimize"] * m)
            for _ in range(12):
                t = study.ask()
                x = np.array([t.suggest_float(str(i), 0.0, 1.0) for i in range(10)])
                a = x[: m - 1] * np.pi / 2
                f = (
                    (1 + np.sum((x[m - 1 :] - 0.5) ** 2))
                    * np.cumprod(np.r_[1.0, np.cos(a)])[::-1]
                    * np.r_[1.0, np.sin(a[::-1])]
                )
                if constrained:
                    centers = np.vstack((np.eye(m), np.ones(m) / np.sqrt(m)))
                    t.set_constraint(
                        "C2", float(np.min(np.sum((centers - f) ** 2, axis=1)) - 0.4**2)
                    )
                study.tell(t, f.tolist())
            self.assertEqual(s.start, 10)
            self.assertTrue(all(t.state == TrialState.COMPLETE for t in study.trials))
