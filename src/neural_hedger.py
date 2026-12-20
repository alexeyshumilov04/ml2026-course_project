"""Neural network hedge-ratio model for deep hedging.

The network maps observable market features at each rebalancing step to a
hedge ratio (number of shares to hold), bounded in [0, 1] by a sigmoid output.

Input features (dimension 3 at each timestep t):
  - S_t / S_0        : normalized stock price
  - tau_t            : time to maturity in years
  - current_delta    : previous period's hedge ratio (in [0, 1])

Output:
  Sigmoid -> hedge ratio in (0, 1), matching the range of BS call delta.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class HedgeNet(nn.Module):
    """Feedforward network mapping market features to a hedge ratio in [0, 1].

    Parameters
    ----------
    n_layers : int
        Total number of hidden layers (including the first projection layer).
        Must be >= 1.
    hidden_dim : int
        Number of units in each hidden layer.
    """

    def __init__(self, n_layers: int = 4, hidden_dim: int = 64) -> None:
        if n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {n_layers}")
        if hidden_dim < 1:
            raise ValueError(f"hidden_dim must be >= 1, got {hidden_dim}")

        super().__init__()

        layers: list[nn.Module] = []

        # Input projection: 3 features -> hidden_dim
        layers.append(nn.Linear(3, hidden_dim))
        layers.append(nn.ReLU())

        # Additional hidden layers
        for _ in range(n_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU())

        # Output layer: hidden_dim -> 1, then sigmoid
        layers.append(nn.Linear(hidden_dim, 1))
        layers.append(nn.Sigmoid())

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map market features to a hedge ratio.

        Parameters
        ----------
        x : torch.Tensor
            Shape (batch, 3). Columns: [S_t/S_0, tau_t, current_delta].

        Returns
        -------
        torch.Tensor
            Shape (batch,). Each element is the recommended hedge ratio in (0, 1).
        """
        return self.net(x).squeeze(-1)