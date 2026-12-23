"""Experiment hyperparameters as frozen dataclasses.

All seeds, model dimensions, and market parameters live here.
Notebooks import and instantiate these; they never hardcode values inline.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MarketConfig:
    """GBM market parameters and rebalancing grid."""

    s0: float = 100.0       # Initial stock price
    mu: float = 0.05        # Drift (physical measure)
    r: float = 0.02         # Risk-free rate
    sigma: float = 0.20     # Volatility
    T: float = 0.5          # Time to maturity (years)
    n_steps: int = 50       # Number of rebalancing steps
    k: float = 100.0        # Strike price (ATM)


@dataclass(frozen=True)
class TrainingConfig:
    """Neural hedger training hyperparameters."""

    n_paths: int = 10_000   # Paths per epoch (reduce if low on RAM)
    n_epochs: int = 100     # Training epochs
    lr: float = 1e-3        # Learning rate
    hidden_dim: int = 64    # Hidden layer size
    n_layers: int = 4       # Number of hidden layers
    seed: int = 42          # Base random seed
    cost_rate: float = 0.0  # Proportional transaction cost
    alpha: float = 0.95     # CVaR confidence level