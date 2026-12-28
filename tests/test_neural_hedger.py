"""Tests for the HedgeNet architecture and on-policy delta collection."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from src.config import MarketConfig
from src.market import GBM
from src.neural_hedger import HedgeNet
from src.train import collect_deltas


class TestHedgeNet(unittest.TestCase):
    def test_output_shape_and_bounds(self) -> None:
        torch.manual_seed(0)
        model = HedgeNet(n_layers=4, hidden_dim=64)
        x = torch.randn(32, 3)
        delta = model(x)
        self.assertEqual(delta.shape, (32,))
        self.assertTrue(torch.all(delta > 0))
        self.assertTrue(torch.all(delta < 1))

    def test_invalid_architecture(self) -> None:
        with self.assertRaises(ValueError):
            HedgeNet(n_layers=0)
        with self.assertRaises(ValueError):
            HedgeNet(hidden_dim=0)

    def test_collect_deltas_shapes(self) -> None:
        market = MarketConfig()
        paths = GBM(
            s0=market.s0, mu=market.r, sigma=market.sigma
        ).sample_paths(n_paths=50, n_steps=market.n_steps, T=market.T, seed=1)
        model = HedgeNet(n_layers=2, hidden_dim=8)
        model_deltas, bs_deltas = collect_deltas(model, paths, market)
        expected = 50 * market.n_steps
        self.assertEqual(model_deltas.shape, (expected,))
        self.assertEqual(bs_deltas.shape, (expected,))
        self.assertTrue(np.all(model_deltas > 0))
        self.assertTrue(np.all(model_deltas < 1))
        self.assertTrue(np.all((bs_deltas >= 0) & (bs_deltas <= 1)))


if __name__ == "__main__":
    unittest.main()
