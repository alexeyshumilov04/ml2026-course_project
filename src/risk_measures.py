"""Risk measure functions for hedging evaluation.

All functions are pure: they take a 1D array of P&L outcomes and return a scalar.
Used both as training losses and as evaluation metrics.
"""

from __future__ import annotations

import numpy as np


def _validate_pnl(pnl: np.ndarray) -> np.ndarray:
    values = np.asarray(pnl, dtype=float)
    if values.ndim != 1:
        raise ValueError(f"pnl must be a 1D array, got shape {values.shape}")
    if values.size == 0:
        raise ValueError("pnl must not be empty")
    if not np.all(np.isfinite(values)):
        raise ValueError("pnl must contain only finite values")
    return values


def cvar(pnl: np.ndarray, alpha: float = 0.95) -> float:
    """Conditional Value at Risk (expected shortfall) at level alpha.

    Computed as the mean of the worst (1 - alpha) fraction of outcomes.
    The returned value is a P&L value: larger is better (less negative tail).

    Parameters
    ----------
    pnl : np.ndarray
        Terminal P&L values (1D array).
    alpha : float
        Confidence level in (0, 1). Default 0.95.

    Returns
    -------
    float
        CVaR of the P&L distribution: mean of the worst (1 - alpha) fraction
        of P&L outcomes. Larger is better (less negative tail).
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    values = _validate_pnl(pnl)
    n = len(values)
    k = max(1, int(np.ceil((1.0 - alpha) * n)))
    sorted_pnl = np.sort(values)
    return float(sorted_pnl[:k].mean())


def entropic_risk(pnl: np.ndarray, lambda_: float = 1.0) -> float:
    """Entropic risk measure: (1/lambda) * log(E[exp(-lambda * PnL)]).

    A convex risk measure that penalizes downside tail losses exponentially.
    Higher values mean worse risk.

    The log-sum-exp trick is used to avoid overflow for large losses.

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
    values = _validate_pnl(pnl)
    scaled = -lambda_ * values
    max_scaled = float(scaled.max())
    # log(mean(exp(scaled))) computed in a numerically stable way.
    log_mean_exp = max_scaled + float(
        np.log(np.exp(scaled - max_scaled).mean())
    )
    return float(log_mean_exp / lambda_)
