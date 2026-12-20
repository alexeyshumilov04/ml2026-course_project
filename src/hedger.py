"""P&L accounting engine and classical Black-Scholes delta hedger.

This module simulates a delta-hedging strategy for a short European call position
under proportional transaction costs. Both the classical BS delta hedger and
the neural hedger share the same P&L accounting engine.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from src import black_scholes as bs


def hedge_pnl(
    paths: np.ndarray,
    delta_fn: Callable[[np.ndarray | float, np.ndarray | float], np.ndarray],
    time_grid: np.ndarray,
    k: float,
    r: float,
    sigma: float,
    cost_rate: float,
    initial_option_price: float,
) -> np.ndarray:
    """Simulate P&L for a delta-hedging strategy on a short call position.

    P&L accounting per path:
      t=0:    receive option premium; buy delta_0 shares; pay proportional cost.
      t=i:    rebalance to new delta; pay cost on |trade| * S_i; cash earns r*dt.
      t=T:    liquidate stock position; settle call payoff; terminal cash = P&L.

    Parameters
    ----------
    paths : np.ndarray
        Asset price paths, shape (n_paths, n_steps + 1).
    delta_fn : Callable
        Function (s, tau) -> hedge ratio, returning arrays of shape (n_paths,).
    time_grid : np.ndarray
        Uniform time points [0, T], shape (n_steps + 1,).
    k : float
        Strike price.
    r : float
        Risk-free rate (continuous compounding).
    sigma : float
        Volatility (passed to delta_fn for BS-based strategies).
    cost_rate : float
        Proportional transaction cost (e.g. 0.0005 = 5 bps).
    initial_option_price : float
        Premium received at t=0 for selling the call.

    Returns
    -------
    np.ndarray
        Terminal P&L for each path, shape (n_paths,).
    """
    n_paths, n_steps_plus_1 = paths.shape
    n_steps = n_steps_plus_1 - 1
    T = time_grid[-1]
    dt = T / n_steps

    # ----- t = 0: open position -----
    s0 = paths[:, 0]
    tau_0 = T - time_grid[0]
    delta = delta_fn(s0, tau_0)

    cost = np.abs(delta) * s0 * cost_rate
    cash = initial_option_price - delta * s0 - cost
    cash = cash * np.exp(r * dt)

    # ----- t = 1 .. n_steps - 1: rebalance -----
    for i in range(1, n_steps):
        s_i = paths[:, i]
        tau_i = T - time_grid[i]
        delta_new = delta_fn(s_i, tau_i)

        trade = delta_new - delta
        cost = np.abs(trade) * s_i * cost_rate
        cash = cash - trade * s_i - cost

        delta = delta_new
        cash = cash * np.exp(r * dt)

    # ----- t = T: close position -----
    s_T = paths[:, n_steps]

    liquidation_cost = np.abs(delta) * s_T * cost_rate
    cash = cash + delta * s_T - liquidation_cost

    payoff = np.maximum(s_T - k, 0.0)
    cash = cash - payoff

    return cash


def classical_delta_pnl(
    paths: np.ndarray,
    time_grid: np.ndarray,
    k: float,
    r: float,
    sigma: float,
    cost_rate: float,
    initial_option_price: float,
) -> np.ndarray:
    """Delta-hedge a short call using Black-Scholes delta, return terminal P&L.

    Thin wrapper around hedge_pnl that binds delta_fn to bs.call_delta.
    """
    def delta_fn(s: np.ndarray | float, tau: np.ndarray | float) -> np.ndarray:
        return np.asarray(bs.call_delta(s, k, r, sigma, tau))

    return hedge_pnl(
        paths=paths,
        delta_fn=delta_fn,
        time_grid=time_grid,
        k=k,
        r=r,
        sigma=sigma,
        cost_rate=cost_rate,
        initial_option_price=initial_option_price,
    )