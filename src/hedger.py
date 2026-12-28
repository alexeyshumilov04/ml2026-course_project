"""P&L accounting engine and classical Black-Scholes delta hedger.

This module simulates a delta-hedging strategy for a short European call position
under proportional transaction costs. Both the classical BS delta hedger and
the neural hedger share the same P&L accounting engine.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from src import black_scholes as bs


def _validate_pnl_inputs(
    paths: np.ndarray,
    time_grid: np.ndarray,
    cost_rate: float,
) -> None:
    if paths.ndim != 2 or paths.shape[1] < 2:
        raise ValueError(
            f"paths must have shape (n_paths, n_steps + 1) with n_steps >= 1, "
            f"got {paths.shape}"
        )
    if time_grid.ndim != 1 or len(time_grid) != paths.shape[1]:
        raise ValueError(
            f"time_grid must have length {paths.shape[1]} matching paths, "
            f"got {len(time_grid)}"
        )
    if cost_rate < 0:
        raise ValueError(f"cost_rate must be non-negative, got {cost_rate}")


def hedge_pnl(
    paths: np.ndarray,
    delta_fn: Callable[[np.ndarray | float, np.ndarray | float], np.ndarray],
    time_grid: np.ndarray,
    k: float,
    r: float,
    cost_rate: float,
    initial_option_price: float,
    return_costs: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Simulate P&L for a delta-hedging strategy on a short call position.

    P&L accounting per path:
      t=0:    receive option premium; buy delta_0 shares; pay proportional cost.
      t=i:    rebalance to new delta; pay cost on |trade| * S_i; cash earns r*dt.
      t=T:    liquidate stock position; settle call payoff; terminal cash = P&L.

    All cash flows are accumulated in a continuously compounded money-market
    account.  Transaction costs are optionally returned as their terminal
    (future) value, so they are directly comparable with the terminal P&L.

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
    cost_rate : float
        Proportional transaction cost (e.g. 0.0005 = 5 bps).
    initial_option_price : float
        Premium received at t=0 for selling the call.
    return_costs : bool, optional
        If True, also return the terminal value of all transaction costs per
        path. Default False.

    Returns
    -------
    np.ndarray or tuple[np.ndarray, np.ndarray]
        Terminal P&L for each path, shape (n_paths,). If ``return_costs`` is
        True, returns ``(pnl, costs)`` with ``costs`` of the same shape.
    """
    _validate_pnl_inputs(paths, time_grid, cost_rate)

    n_paths, n_steps_plus_1 = paths.shape
    n_steps = n_steps_plus_1 - 1
    T = time_grid[-1]
    dt = T / n_steps
    if not np.allclose(np.diff(time_grid), dt):
        raise ValueError("time_grid must be uniformly spaced")

    total_cost = np.zeros(n_paths, dtype=float)

    # ----- t = 0: open position -----
    s0 = paths[:, 0]
    tau_0 = T - time_grid[0]
    delta = np.asarray(delta_fn(s0, tau_0), dtype=float)

    cost = np.abs(delta) * s0 * cost_rate
    cash = initial_option_price - delta * s0 - cost
    total_cost = (total_cost + cost) * np.exp(r * dt)
    cash = cash * np.exp(r * dt)

    # ----- t = 1 .. n_steps - 1: rebalance -----
    for i in range(1, n_steps):
        s_i = paths[:, i]
        tau_i = T - time_grid[i]
        delta_new = np.asarray(delta_fn(s_i, tau_i), dtype=float)

        trade = delta_new - delta
        cost = np.abs(trade) * s_i * cost_rate
        cash = cash - trade * s_i - cost
        total_cost = (total_cost + cost) * np.exp(r * dt)

        delta = delta_new
        cash = cash * np.exp(r * dt)

    # ----- t = T: close position -----
    s_T = paths[:, n_steps]

    liquidation_cost = np.abs(delta) * s_T * cost_rate
    total_cost = total_cost + liquidation_cost
    cash = cash + delta * s_T - liquidation_cost

    payoff = np.maximum(s_T - k, 0.0)
    cash = cash - payoff

    if return_costs:
        return cash, total_cost
    return cash


def classical_delta_pnl(
    paths: np.ndarray,
    time_grid: np.ndarray,
    k: float,
    r: float,
    sigma: float,
    cost_rate: float,
    initial_option_price: float,
    return_costs: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Delta-hedge a short call using Black-Scholes delta, return terminal P&L.

    Thin wrapper around ``hedge_pnl`` that binds ``delta_fn`` to
    ``black_scholes.call_delta``.  ``sigma`` is only used to compute the BS
    hedge ratio; it is not otherwise part of the P&L accounting.
    """
    def delta_fn(s: np.ndarray | float, tau: np.ndarray | float) -> np.ndarray:
        return np.asarray(bs.call_delta(s, k, r, sigma, tau))

    return hedge_pnl(
        paths=paths,
        delta_fn=delta_fn,
        time_grid=time_grid,
        k=k,
        r=r,
        cost_rate=cost_rate,
        initial_option_price=initial_option_price,
        return_costs=return_costs,
    )
