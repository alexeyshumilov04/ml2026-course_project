"""Risk measure functions for hedging evaluation.

All functions are pure: they take a 1D array of P&L outcomes and return a scalar.
Used both as training losses and as evaluation metrics.
"""

from __future__ import annotations

import numpy as np


def cvar(pnl: np.ndarray, alpha: float = 0.95) -> float:
    """Conditional Value at Risk (expected shortfall) at level alpha.

    Computed as the mean of the worst (1 - alpha) fraction of outcomes.
    A higher value means worse tail risk.

    Parameters
    ----------
    pnl : np.ndarray
        Terminal P&L values (1D array).
    alpha : float
        Confidence level in (0, 1). Default 0.95.

    Returns
    -------
    float
        CVaR of the P&L distribution.
    """
    if alpha <= 0 or alpha >= 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    n = len(pnl)
    k = max(1, int(np.ceil((1.0 - alpha) * n)))
    sorted_pnl = np.sort(pnl)
    return float(sorted_pnl[:k].mean())


def entropic_risk(pnl: np.ndarray, lambda_: float = 1.0) -> float:
    """Entropic risk measure: (1/lambda) * log(E[exp(-lambda * PnL)]).

    A convex risk measure that penalizes downside tail losses exponentially.
    Higher values mean worse risk.

    Parameters
    ----------
    pnl : np.ndarray
        Terminal P&L values (1D array).
    lambda_ : float
        Risk aversion coefficient. Default 1.0.

    Returns
    -------
    float
        Entropic risk of the P&L distribution.
    """
    if lambda_ <= 0:
        raise ValueError(f"lambda_ must be positive, got {lambda_}")
    return float((1.0 / lambda_) * np.log(np.exp(-lambda_ * pnl).mean()))