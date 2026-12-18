"""Ordinary Kriging with concentrated likelihood and log-scale ARD."""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_solve
from scipy.linalg import cholesky
from scipy.linalg import solve_triangular
from scipy.linalg.blas import dsyrk
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.spatial.distance import pdist
from scipy.spatial.distance import squareform


class GP:
    """Matérn 5/2 GP for joint draws on normalized design variables."""

    def __init__(
        self, x: np.ndarray, y: np.ndarray, theta: np.ndarray | None = None, steps: int = 10
    ) -> None:
        n, d = x.shape
        start = np.full(d, 2.5 / d) if theta is None else theta
        self.noise = 1e-6
        self.std = max(y.std(), 1.0e-12)
        self.mu = y.mean()
        target = (y - self.mu) / self.std
        rhs = np.column_stack([target, np.ones(n)])
        eye = np.eye(n)

        def objective(logt: np.ndarray) -> tuple[float, np.ndarray]:
            t = np.exp(logt)
            X = x * np.sqrt(t)
            K, weight = self.kernel(X, X)
            K.flat[:: n + 1] += self.noise
            L = cholesky(K, lower=True, check_finite=False)
            a, b = cho_solve((L, True), rhs, check_finite=False).T
            beta = a.sum() / b.sum()
            alpha = a - beta * b
            sigma = max((target - beta) @ alpha / n, 1.0e-14)
            # Keep the factorization from the most recent optimizer evaluation.
            self.theta, self.X, self.L = t, X, L
            self.beta, self.alpha, self.sigma = beta, alpha, sigma
            value = np.log(np.diag(L)).sum() + 0.5 * n * np.log(sigma)
            # dK/dlog(theta_j) = -weight * (X_ij - X_kj)^2
            W = (
                np.outer(alpha, alpha) / sigma - cho_solve((L, True), eye, check_finite=False)
            ) * weight
            grad = np.sum(X * (W.sum(1)[:, None] * X - W @ X), axis=0)
            return value, grad

        sol = minimize(
            objective,
            np.log(start),
            jac=True,
            method="L-BFGS-B",
            bounds=[(np.log(1e-5), np.log(200))] * d,
            options={"maxiter": steps, "maxls": 8},
        )
        # Line search can reject the last evaluation and return an earlier fit.
        if not np.array_equal(self.theta, np.exp(sol.x)):
            objective(sol.x)

    def kernel(self, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # For small fits the two squareform calls cost more than they save.
        symmetric = a is b and len(a) >= 60
        q = pdist(a, "sqeuclidean") if symmetric else cdist(a, b, "sqeuclidean")
        r = np.sqrt(5 * q)
        e = np.exp(-r)
        k, weight = (1 + r + 5 * q / 3) * e, 5 / 6 * (1 + r) * e
        if symmetric:
            k, weight = squareform(k), squareform(weight)
            np.fill_diagonal(k, 1.0)
            np.fill_diagonal(weight, 5 / 6)
        return k, weight

    def _covariance(self, X: np.ndarray, Y: np.ndarray | None = None) -> np.ndarray:
        """Prediction needs no kernel derivative. Compute each pair only once."""
        q = pdist(X, "sqeuclidean") if Y is None else cdist(X, Y, "sqeuclidean")
        q *= 5
        r = np.sqrt(q)
        q /= 3
        q += 1 + r
        np.negative(r, out=r)
        np.exp(r, out=r)
        q *= r

        if Y is not None:
            return q
        cov = squareform(q)
        np.fill_diagonal(cov, 1.0)
        return cov

    def predict(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Draw one joint posterior sample across candidates and pending points."""
        X = x * np.sqrt(self.theta)
        k = self._covariance(X, self.X)
        mean = self.beta + k @ self.alpha
        v = solve_triangular(self.L, k.T, lower=True, check_finite=False)
        root = self._joint_root(X, v)
        draw = root @ rng.standard_normal(len(X))
        return self.mu + self.std * (mean + np.sqrt(self.sigma) * draw)

    def _joint_root(self, X: np.ndarray, v: np.ndarray) -> np.ndarray:
        # The transpose of the symmetric C array is a Fortran-contiguous
        # view. Update only the lower triangle consumed by Cholesky.
        for jitter in (1e-8, 1e-7, 1e-6):
            cov = dsyrk(
                -1.0,
                v,
                beta=1.0,
                c=self._covariance(X).T,
                trans=1,
                lower=1,
                overwrite_c=1,
            )
            cov.flat[:: len(X) + 1] += jitter
            try:
                return cholesky(cov, lower=True, check_finite=False, overwrite_a=True)
            except np.linalg.LinAlgError:
                # Failed in-place factorization can leave a partial factor.
                if jitter == 1e-6:
                    raise
        raise AssertionError("No jitter levels configured.")
