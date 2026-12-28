"""Numerical tests for the GBM simulator."""

from __future__ import annotations

import unittest

import numpy as np

from src.market import GBM, time_grid


class TestGBM(unittest.TestCase):
    def setUp(self) -> None:
        self.gbm = GBM(s0=100.0, mu=0.05, sigma=0.2)

    def test_shape_and_initial_value(self) -> None:
        paths = self.gbm.sample_paths(n_paths=7, n_steps=10, T=0.5, seed=1)
        self.assertEqual(paths.shape, (7, 11))
        np.testing.assert_allclose(paths[:, 0], 100.0)
        self.assertTrue(np.all(paths > 0))

    def test_deterministic_for_fixed_seed(self) -> None:
        a = self.gbm.sample_paths(n_paths=10, n_steps=5, T=1.0, seed=123)
        b = self.gbm.sample_paths(n_paths=10, n_steps=5, T=1.0, seed=123)
        np.testing.assert_array_equal(a, b)

    def test_terminal_log_return_moments(self) -> None:
        n_paths = 200_000
        T = 1.0
        paths = self.gbm.sample_paths(n_paths=n_paths, n_steps=50, T=T, seed=42)
        log_returns = np.log(paths[:, -1] / self.gbm.s0)

        emp_mean = log_returns.mean()
        emp_var = log_returns.var(ddof=1)
        theo_mean = self.gbm.log_return_mean(T)
        theo_var = self.gbm.log_return_variance(T)

        se_mean = log_returns.std(ddof=1) / np.sqrt(n_paths)
        se_var = emp_var * np.sqrt(2.0 / (n_paths - 1))
        self.assertLess(abs(emp_mean - theo_mean), 5.0 * se_mean)
        self.assertLess(abs(emp_var - theo_var), 5.0 * se_var)

    def test_validation(self) -> None:
        with self.assertRaises(ValueError):
            GBM(s0=0.0, mu=0.0, sigma=0.2)
        with self.assertRaises(ValueError):
            GBM(s0=100.0, mu=0.0, sigma=-0.1)
        with self.assertRaises(ValueError):
            self.gbm.sample_paths(n_paths=0, n_steps=5, T=1.0, seed=0)
        with self.assertRaises(ValueError):
            self.gbm.log_return_mean(-1.0)

    def test_time_grid(self) -> None:
        grid = time_grid(n_steps=4, T=1.0)
        np.testing.assert_allclose(grid, [0.0, 0.25, 0.5, 0.75, 1.0])
        with self.assertRaises(ValueError):
            time_grid(n_steps=0, T=1.0)


if __name__ == "__main__":
    unittest.main()
