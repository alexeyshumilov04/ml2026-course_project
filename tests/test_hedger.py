"""Numerical tests for the P&L accounting engine."""

from __future__ import annotations

import unittest

import numpy as np
import torch
import torch.nn as nn

import src.black_scholes as bs
from src.config import MarketConfig
from src.hedger import classical_delta_pnl, hedge_pnl
from src.market import GBM, time_grid
from src.train import compute_pnl


class _ConstantDelta(nn.Module):
    """Small torch policy used to compare the two P&L engines."""

    def __init__(self, delta: float) -> None:
        super().__init__()
        self.delta = delta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.full((x.shape[0],), self.delta, dtype=x.dtype)


class TestHedger(unittest.TestCase):
    def setUp(self) -> None:
        self.market = MarketConfig()
        self.time_grid = time_grid(self.market.n_steps, self.market.T)
        self.delta = 0.5
        self.cost_rate = 0.0005
        self.premium = float(
            bs.call_price(
                self.market.s0, self.market.k, self.market.r,
                self.market.sigma, self.market.T,
            )
        )
        self.paths = GBM(
            s0=self.market.s0, mu=self.market.r, sigma=self.market.sigma
        ).sample_paths(
            n_paths=2_000,
            n_steps=self.market.n_steps,
            T=self.market.T,
            seed=7,
        )

    def _constant_delta(self, s: np.ndarray | float, tau: np.ndarray | float) -> np.ndarray:
        return np.full(np.shape(s), self.delta, dtype=float)

    def test_numpy_and_torch_engines_agree(self) -> None:
        pnl_np, cost_np = hedge_pnl(
            self.paths,
            self._constant_delta,
            self.time_grid,
            self.market.k,
            self.market.r,
            self.cost_rate,
            self.premium,
            return_costs=True,
        )
        pnl_t, cost_t = compute_pnl(
            torch.tensor(self.paths, dtype=torch.float32),
            _ConstantDelta(self.delta),
            self.market.s0,
            self.market.k,
            self.market.r,
            self.market.T,
            self.market.n_steps,
            self.cost_rate,
            self.premium,
            return_costs=True,
        )
        np.testing.assert_allclose(pnl_np, pnl_t.numpy(), atol=1e-4, rtol=1e-5)
        np.testing.assert_allclose(cost_np, cost_t.numpy(), atol=1e-6, rtol=1e-5)

    def test_cost_reduces_pnl_by_terminal_value_of_costs(self) -> None:
        pnl_no_cost = hedge_pnl(
            self.paths, self._constant_delta, self.time_grid,
            self.market.k, self.market.r, 0.0, self.premium,
        )
        pnl_cost, costs = hedge_pnl(
            self.paths, self._constant_delta, self.time_grid,
            self.market.k, self.market.r, self.cost_rate, self.premium,
            return_costs=True,
        )
        self.assertTrue(np.all(costs > 0.0))
        np.testing.assert_allclose(pnl_cost, pnl_no_cost - costs, atol=1e-10)

    def test_zero_cost_classical_hedge_is_approx_fair(self) -> None:
        paths = GBM(
            s0=self.market.s0, mu=self.market.r, sigma=self.market.sigma
        ).sample_paths(
            n_paths=50_000,
            n_steps=self.market.n_steps,
            T=self.market.T,
            seed=42,
        )
        pnl = classical_delta_pnl(
            paths, self.time_grid, self.market.k, self.market.r,
            self.market.sigma, 0.0, self.premium,
        )
        # SE ~= 0.69 / sqrt(50000) ~= 0.003, so 0.05 is a very safe bound.
        self.assertLess(abs(pnl.mean()), 0.05)

    def test_validation(self) -> None:
        with self.assertRaises(ValueError):
            hedge_pnl(
                self.paths, self._constant_delta, self.time_grid[:-1],
                self.market.k, self.market.r, 0.0, self.premium,
            )
        with self.assertRaises(ValueError):
            hedge_pnl(
                self.paths, self._constant_delta, self.time_grid,
                self.market.k, self.market.r, -0.1, self.premium,
            )


if __name__ == "__main__":
    unittest.main()
