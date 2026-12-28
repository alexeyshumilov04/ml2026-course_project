"""Numerical tests for risk measures."""

from __future__ import annotations

import unittest

import numpy as np

from src.risk_measures import cvar, entropic_risk


class TestRiskMeasures(unittest.TestCase):
    def test_cvar_of_known_sample(self) -> None:
        pnl = np.arange(100, dtype=float) / 100.0
        # alpha=0.9 -> worst 10 outcomes: 0.00 ... 0.09, mean = 0.045
        self.assertAlmostEqual(cvar(pnl, alpha=0.9), 0.045, places=12)

    def test_cvar_of_constant(self) -> None:
        self.assertAlmostEqual(cvar(np.full(50, -3.0), 0.95), -3.0)

    def test_cvar_orientation(self) -> None:
        # A shift up in P&L must improve (increase) CVaR.
        rng = np.random.default_rng(0)
        pnl = rng.normal(size=10_000)
        self.assertGreater(cvar(pnl + 1.0), cvar(pnl))
        self.assertAlmostEqual(cvar(pnl + 1.0), cvar(pnl) + 1.0, places=12)

    def test_cvar_validation(self) -> None:
        with self.assertRaises(ValueError):
            cvar(np.array([1.0]), alpha=1.0)
        with self.assertRaises(ValueError):
            cvar(np.array([1.0]), alpha=0.0)
        with self.assertRaises(ValueError):
            cvar(np.array([]))
        with self.assertRaises(ValueError):
            cvar(np.array([np.nan, 1.0]))

    def test_entropic_shift_property(self) -> None:
        rng = np.random.default_rng(1)
        pnl = rng.normal(size=1000)
        self.assertAlmostEqual(
            entropic_risk(pnl + 2.0, lambda_=0.5),
            entropic_risk(pnl, lambda_=0.5) - 2.0,
            places=10,
        )

    def test_entropic_dominates_negative_mean(self) -> None:
        # By Jensen: log E[exp(-lambda P)] / lambda >= -E[P].
        rng = np.random.default_rng(2)
        pnl = rng.normal(size=1000)
        self.assertGreaterEqual(
            entropic_risk(pnl, lambda_=1.0),
            -pnl.mean() - 1e-12,
        )

    def test_entropic_is_numerically_stable(self) -> None:
        # exp(1000) would overflow; the stable implementation must not.
        self.assertAlmostEqual(
            entropic_risk(np.array([-1000.0, -1000.0]), lambda_=1.0),
            1000.0,
        )
        with self.assertRaises(ValueError):
            entropic_risk(np.array([1.0]), lambda_=0.0)


if __name__ == "__main__":
    unittest.main()
