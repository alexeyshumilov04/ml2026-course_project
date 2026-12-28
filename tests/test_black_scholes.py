"""Numerical tests for Black-Scholes pricing and Greeks."""

from __future__ import annotations

import unittest

import numpy as np

from src import black_scholes as bs


class TestBlackScholes(unittest.TestCase):
    s, k, r, sigma, tau = 100.0, 100.0, 0.02, 0.2, 0.5

    def test_put_call_parity(self) -> None:
        call = bs.call_price(self.s, self.k, self.r, self.sigma, self.tau)
        put = bs.put_price(self.s, self.k, self.r, self.sigma, self.tau)
        self.assertAlmostEqual(
            call - put,
            self.s - self.k * np.exp(-self.r * self.tau),
            places=8,
        )

    def test_expiry_values(self) -> None:
        np.testing.assert_allclose(
            bs.call_price([90.0, 100.0, 110.0], 100.0, 0.02, 0.2, 0.0),
            [0.0, 0.0, 10.0],
        )
        np.testing.assert_allclose(
            bs.call_delta([90.0, 100.0, 110.0], 100.0, 0.02, 0.2, 0.0),
            [0.0, 0.0, 1.0],
        )
        self.assertEqual(bs.call_gamma(100.0, 100.0, 0.02, 0.2, 0.0), 0.0)
        self.assertEqual(bs.call_vega(100.0, 100.0, 0.02, 0.2, 0.0), 0.0)
        self.assertEqual(bs.call_theta(100.0, 100.0, 0.02, 0.2, 0.0), 0.0)
        self.assertEqual(bs.call_rho(100.0, 100.0, 0.02, 0.2, 0.0), 0.0)

    def test_delta_is_cdf_of_d1(self) -> None:
        from scipy.stats import norm

        d1 = (
            np.log(self.s / self.k)
            + (self.r + 0.5 * self.sigma**2) * self.tau
        ) / (self.sigma * np.sqrt(self.tau))
        self.assertAlmostEqual(
            bs.call_delta(self.s, self.k, self.r, self.sigma, self.tau),
            norm.cdf(d1),
            places=10,
        )

    def test_gamma_matches_finite_difference_of_delta(self) -> None:
        h = 0.01
        finite = (
            bs.call_delta(self.s + h, self.k, self.r, self.sigma, self.tau)
            - bs.call_delta(self.s - h, self.k, self.r, self.sigma, self.tau)
        ) / (2 * h)
        analytic = bs.call_gamma(self.s, self.k, self.r, self.sigma, self.tau)
        self.assertAlmostEqual(finite, analytic, places=5)

    def test_vega_matches_finite_difference_of_price(self) -> None:
        h = 1e-5
        finite = (
            bs.call_price(self.s, self.k, self.r, self.sigma + h, self.tau)
            - bs.call_price(self.s, self.k, self.r, self.sigma - h, self.tau)
        ) / (2 * h)
        analytic = bs.call_vega(self.s, self.k, self.r, self.sigma, self.tau)
        self.assertAlmostEqual(finite, analytic, places=6)

    def test_rho_matches_finite_difference_of_price(self) -> None:
        h = 1e-5
        finite = (
            bs.call_price(self.s, self.k, self.r + h, self.sigma, self.tau)
            - bs.call_price(self.s, self.k, self.r - h, self.sigma, self.tau)
        ) / (2 * h)
        analytic = bs.call_rho(self.s, self.k, self.r, self.sigma, self.tau)
        self.assertAlmostEqual(finite, analytic, places=5)

    def test_theta_matches_finite_difference_in_time_to_maturity(self) -> None:
        h = 1e-5
        # theta = dC/dt = -dC/dtau
        finite = -(
            bs.call_price(self.s, self.k, self.r, self.sigma, self.tau + h)
            - bs.call_price(self.s, self.k, self.r, self.sigma, self.tau - h)
        ) / (2 * h)
        analytic = bs.call_theta(self.s, self.k, self.r, self.sigma, self.tau)
        self.assertAlmostEqual(finite, analytic, places=5)


if __name__ == "__main__":
    unittest.main()
