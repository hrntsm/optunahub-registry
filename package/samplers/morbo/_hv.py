"""Minimization, with non-positive residuals."""

from __future__ import annotations

import numpy as np
from optuna._hypervolume import compute_hypervolume
from optuna._hypervolume import get_non_dominated_box_bounds
from optuna.study._multi_objective import _fast_non_domination_rank


def violation(y: np.ndarray, m: int) -> np.ndarray:
    return np.maximum(y[:, m:], 0).sum(axis=1)


def ranks(y: np.ndarray, m: int, *, first_only: bool = False) -> np.ndarray:
    return _fast_non_domination_rank(
        y[:, :m], penalty=violation(y, m), n_below=1 if first_only else None
    )


def reference(front: np.ndarray, observations: np.ndarray) -> np.ndarray:
    if not len(front):
        return observations.max(0) + np.maximum(np.ptp(observations, axis=0) * 0.1, 1e-8)
    span = np.abs(front[0]) if len(front) == 1 else np.ptp(front, axis=0)
    return front.max(0) + 0.1 * np.maximum(span, 1e-7)


def contribution(f: np.ndarray, ref: np.ndarray, *, pareto: bool = False) -> np.ndarray:
    # Optuna requires every input point to dominate or equal the reference.
    inside = (f < ref).all(axis=1)
    points = f[inside]
    result = np.zeros(len(f))
    base = compute_hypervolume(points, ref, assume_pareto=pareto)
    for i, idx in enumerate(np.flatnonzero(inside)):
        rest = compute_hypervolume(np.delete(points, i, axis=0), ref, assume_pareto=pareto)
        result[idx] = max(0.0, base - rest)
    return result


def hvi(f: np.ndarray, z: np.ndarray, ref: np.ndarray) -> np.ndarray:
    f = f[(f < ref).all(1)]
    if len(ref) != 2:
        # Partition once per front and share the boxes across all candidates.
        lower, upper = get_non_dominated_box_bounds(f, np.asarray(ref, dtype=float))
        gain = np.empty(len(z))
        block = max(1, 262144 // max(1, lower.size))
        for i in range(0, len(z), block):
            intersections = np.maximum(z[i : i + block, None, :], lower)
            np.subtract(upper, intersections, out=intersections)
            np.maximum(intersections, 0.0, out=intersections)
            gain[i : i + block] = intersections.prod(axis=2).sum(axis=1)
        return gain
    # Integrate positive height improvements across the horizontal steps.
    f = f[np.argsort(f[:, 0])]
    right = np.r_[f[:, 0], ref[0]]
    left = np.r_[-np.inf, f[:, 0]]
    height = np.minimum.accumulate(np.r_[ref[1], f[:, 1]])
    w = np.maximum(right - np.maximum(z[:, 0, None], left), 0)
    return np.sum(w * np.maximum(height - z[:, 1, None], 0), axis=1)
