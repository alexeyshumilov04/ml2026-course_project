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
    """Neural hedger training hyperparameters.

    Training has two stages:

    1. **Warm start (behaviour cloning).** The network is fitted by MSE to the
       Black-Scholes delta on simulated states.  This gives the optimizer a
       sensible starting policy and makes the zero-cost sanity check
       meaningful.  Set ``pretrain_epochs=0`` to disable this stage.
    2. **Deep-hedging fine-tuning.** The P&L of the policy is simulated on
       fresh risk-neutral GBM paths and CVaR of terminal P&L is minimised.

    Fine-tuning uses a small learning rate on purpose: the warm start is
    already close to a good policy, and aggressive steps make the noisy CVaR
    objective diverge.
    """

    n_paths: int = 10_000     # Paths per fine-tuning epoch
    n_epochs: int = 40        # CVaR fine-tuning epochs (one gradient step/epoch)
    lr: float = 1e-4          # Fine-tuning learning rate
    hidden_dim: int = 64      # Hidden layer size
    n_layers: int = 4         # Number of hidden layers
    seed: int = 42            # Base random seed
    cost_rate: float = 0.0    # Proportional transaction cost
    alpha: float = 0.95       # CVaR confidence level

    # Warm-start stage (behaviour cloning of the BS delta)
    pretrain_epochs: int = 10
    pretrain_paths: int = 20_000
    pretrain_batch_size: int = 8_192
    pretrain_lr: float = 1e-3

    # Number of PyTorch CPU threads used for training. Small networks are
    # faster with a few threads than with all available cores.
    num_threads: int = 4
