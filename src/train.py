"""Training utilities for the neural delta hedger.

Training has two stages:

1. **Warm start (behaviour cloning).** Fit HedgeNet by MSE to the Black-Scholes
   delta on simulated states.  This provides a stable starting policy: without
   it, a plain feed-forward network trained with a noisy CVaR objective for a
   small number of epochs does not converge anywhere near the BS benchmark.
2. **CVaR fine-tuning.** Minimise CVaR of terminal P&L of the simulated hedge
   on fresh risk-neutral GBM paths, using a differentiable PyTorch P&L engine.

Key design decisions:
  - The cash account is NOT detached between steps: gradients flow through
    the entire cash trajectory.
  - The previous delta IS detached when used as an input feature to avoid
    a second-order gradient chain through the delta sequence.
  - Loss is CVaR implemented via torch.sort (sub-gradient differentiable).
  - Each fine-tuning epoch uses fresh GBM paths (seed = config.seed + epoch).
  - The zero-cost sanity check can be done on-policy with ``collect_deltas``.
"""

from __future__ import annotations

import gc
import math
from typing import TYPE_CHECKING

import numpy as np
import torch

from src import black_scholes as bs
from src.market import GBM
from src.neural_hedger import HedgeNet

if TYPE_CHECKING:
    from src.config import MarketConfig, TrainingConfig


def set_seed(seed: int) -> None:
    """Seed PyTorch so that model initialisation is reproducible.

    Call this *before* constructing the model.  GBM paths use their own
    explicit NumPy seeds and do not depend on global state.
    """
    torch.manual_seed(seed)


def torch_cvar(pnl: torch.Tensor, alpha: float = 0.95) -> torch.Tensor:
    """Differentiable CVaR of P&L, expressed as a loss to minimise.

    Computes the mean of the worst (1-alpha) fraction of P&L outcomes, with
    the sign flipped so that ``torch_cvar(pnl) = -cvar(pnl)`` and a larger
    value means a worse tail (i.e. a larger optimisation loss).
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if pnl.numel() == 0:
        raise ValueError("pnl must not be empty")
    n = pnl.shape[0]
    k = max(1, math.ceil((1.0 - alpha) * n))
    losses = -pnl
    sorted_losses, _ = torch.sort(losses, descending=True)
    return sorted_losses[:k].mean()


def compute_pnl(
    paths: torch.Tensor,
    model: HedgeNet,
    s0: float,
    k: float,
    r: float,
    T: float,
    n_steps: int,
    cost_rate: float,
    initial_option_price: float,
    return_costs: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Differentiable P&L for a neural delta-hedging strategy on a short call.

    Mirrors the accounting in ``hedger.hedge_pnl``:
      t=0:    receive premium; buy delta_0 shares; pay proportional cost.
      t=1..n-1: rebalance to new delta; pay cost on |trade| * S_t.
              Cash earns continuous interest exp(r * dt) each period.
      t=T:    liquidate position; settle call payoff max(S_T - K, 0).

    Gradients propagate through the cash account across all timesteps.
    The previous delta is detached when used as an input feature to avoid
    complex second-order dependencies.

    Parameters
    ----------
    paths : torch.Tensor
        Asset prices, shape (n_paths, n_steps+1), dtype float32.
    model : HedgeNet
        Network mapping features (S_t/S_0, tau_t, prev_delta) -> delta in [0,1].
    s0, k, r, T, n_steps, cost_rate, initial_option_price : float
        Market and contract parameters.
    return_costs : bool, optional
        If True, also return the terminal value of transaction costs per path.

    Returns
    -------
    torch.Tensor or tuple[torch.Tensor, torch.Tensor]
        Terminal P&L per path, shape (n_paths,). If ``return_costs`` is True,
        returns ``(pnl, costs)``.
    """
    n_paths = paths.shape[0]
    dt = T / n_steps
    compound = math.exp(r * dt)
    total_cost = torch.zeros(n_paths, dtype=paths.dtype, device=paths.device)

    # ---- t = 0: open position ----
    s_curr = paths[:, 0]
    tau_curr = T

    delta_prev = torch.zeros(n_paths, dtype=paths.dtype, device=paths.device)
    feats = torch.stack(
        [s_curr / s0,
         torch.full((n_paths,), tau_curr, dtype=paths.dtype),
         delta_prev],
        dim=1,
    )
    delta = model(feats)

    cost = torch.abs(delta) * s_curr * cost_rate
    cash = initial_option_price - delta * s_curr - cost
    total_cost = (total_cost + cost) * compound
    cash = cash * compound

    # ---- t = 1 .. n_steps-1: rebalance ----
    for i in range(1, n_steps):
        s_curr = paths[:, i]
        tau_curr = T - i * dt

        feats = torch.stack(
            [
                s_curr / s0,
                torch.full((n_paths,), tau_curr, dtype=paths.dtype),
                delta.detach(),
            ],
            dim=1,
        )
        delta_new = model(feats)

        trade = delta_new - delta
        cost = torch.abs(trade) * s_curr * cost_rate
        cash = cash - trade * s_curr - cost
        total_cost = (total_cost + cost) * compound
        delta = delta_new
        cash = cash * compound

    # ---- t = T: close position ----
    s_T = paths[:, n_steps]
    liquidation_cost = torch.abs(delta) * s_T * cost_rate
    total_cost = total_cost + liquidation_cost
    cash = cash + delta * s_T - liquidation_cost

    payoff = torch.clamp(s_T - k, min=0.0)
    cash = cash - payoff

    if return_costs:
        return cash, total_cost
    return cash


def collect_deltas(
    model: HedgeNet,
    paths: np.ndarray,
    market_config: MarketConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Collect on-policy neural deltas and BS deltas at all interior steps.

    The neural policy is rolled out recursively on the supplied paths: the
    previous neural delta is fed back as a feature at the next step, exactly
    as during training and evaluation.  This avoids the off-policy bias of
    evaluating the network on a fixed ``delta_prev`` grid.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Flattened arrays of shape (n_paths * n_steps,) with neural and
        Black-Scholes deltas respectively.
    """
    model.eval()
    n_paths, n_steps_plus_1 = paths.shape
    n_steps = n_steps_plus_1 - 1
    dt = market_config.T / n_steps

    paths_t = torch.tensor(paths, dtype=torch.float32)
    delta_prev = torch.zeros(n_paths, dtype=torch.float32)
    model_deltas: list[np.ndarray] = []
    bs_deltas: list[np.ndarray] = []

    with torch.no_grad():
        for i in range(n_steps):
            s_i = paths_t[:, i]
            tau_i = market_config.T - i * dt
            feats = torch.stack(
                [s_i / market_config.s0,
                 torch.full((n_paths,), tau_i, dtype=torch.float32),
                 delta_prev],
                dim=1,
            )
            delta_model = model(feats)
            model_deltas.append(delta_model.numpy())
            bs_deltas.append(
                np.asarray(
                    bs.call_delta(
                        paths[:, i],
                        market_config.k,
                        market_config.r,
                        market_config.sigma,
                        tau_i,
                    )
                )
            )
            delta_prev = delta_model

    return np.concatenate(model_deltas), np.concatenate(bs_deltas)


def pretrain_bs_delta(
    model: HedgeNet,
    config: TrainingConfig,
    market_config: MarketConfig,
) -> list[float]:
    """Warm-start ``model`` by regressing its delta on the BS delta.

    States are sampled from risk-neutral GBM paths.  The ``delta_prev``
    feature is taken from the BS hedge along each path (zero at t=0), which
    matches how the model is used at the start of a rollout.

    Returns the per-epoch MSE history (empty if ``pretrain_epochs == 0``).
    """
    if config.pretrain_epochs <= 0:
        return []

    model.train()
    gbm = GBM(
        s0=market_config.s0,
        mu=market_config.r,
        sigma=market_config.sigma,
    )
    paths = gbm.sample_paths(
        n_paths=config.pretrain_paths,
        n_steps=market_config.n_steps,
        T=market_config.T,
        seed=config.seed + 10_000,
    )
    n_paths, n_steps_plus_1 = paths.shape
    n_steps = n_steps_plus_1 - 1
    dt = market_config.T / n_steps

    spot = paths[:, :-1]
    bs_deltas = np.stack(
        [
            np.asarray(
                bs.call_delta(
                    paths[:, i],
                    market_config.k,
                    market_config.r,
                    market_config.sigma,
                    market_config.T - i * dt,
                )
            )
            for i in range(n_steps)
        ],
        axis=1,
    )
    prev = np.zeros_like(bs_deltas)
    prev[:, 1:] = bs_deltas[:, :-1]
    taus = market_config.T - np.arange(n_steps) * dt
    features = np.stack(
        [
            spot / market_config.s0,
            np.broadcast_to(taus, spot.shape),
            prev,
        ],
        axis=-1,
    ).reshape(-1, 3)
    targets = bs_deltas.reshape(-1)

    x = torch.tensor(features, dtype=torch.float32)
    y = torch.tensor(targets, dtype=torch.float32)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.pretrain_lr)
    history: list[float] = []

    for _ in range(config.pretrain_epochs):
        permutation = torch.randperm(len(x))
        total_loss = 0.0
        for start in range(0, len(x), config.pretrain_batch_size):
            idx = permutation[start:start + config.pretrain_batch_size]
            loss = torch.mean((model(x[idx]) - y[idx]) ** 2)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(idx)
        history.append(total_loss / len(x))

    return history


def train(
    config: TrainingConfig,
    market_config: MarketConfig,
    model: HedgeNet,
    optimizer: torch.optim.Optimizer,
) -> tuple[HedgeNet, list[float]]:
    """Train HedgeNet: optional BS warm start, then CVaR fine-tuning.

    Generates fresh risk-neutral GBM paths each fine-tuning epoch
    (seed = config.seed + epoch) so the effective training set is effectively
    unlimited and independent across epochs.

    Parameters
    ----------
    config : TrainingConfig
        Training hyperparameters: n_paths, n_epochs, lr, seed, cost_rate, alpha.
    market_config : MarketConfig
        Market parameters: s0, r, sigma, T, n_steps, k.
    model : HedgeNet
        HedgeNet instance. Modified in place via optimizer; also returned.
    optimizer : torch.optim.Optimizer
        Torch optimizer pre-constructed for model.parameters(). It is used
        for the CVaR fine-tuning stage only.

    Returns
    -------
    tuple[HedgeNet, list[float]]
        (trained model, per-epoch CVaR loss history for the fine-tuning stage)
    """
    set_seed(config.seed)
    if config.num_threads > 0:
        torch.set_num_threads(config.num_threads)

    model.train()

    # Stage 1: warm start from the Black-Scholes delta (can be disabled).
    pretrain_bs_delta(model, config, market_config)

    gbm = GBM(s0=market_config.s0, mu=market_config.r, sigma=market_config.sigma)
    initial_option_price = float(
        bs.call_price(
            market_config.s0, market_config.k, market_config.r,
            market_config.sigma, market_config.T,
        )
    )

    loss_history: list[float] = []

    for epoch in range(config.n_epochs):
        # Explicit memory cleanup at start of each epoch: on CPU PyTorch can
        # keep intermediate tensor memory alive until references are dropped.
        if epoch > 0:
            del paths_np, paths_t, pnl, loss
            gc.collect()

        paths_np = gbm.sample_paths(
            n_paths=config.n_paths,
            n_steps=market_config.n_steps,
            T=market_config.T,
            seed=config.seed + epoch,
        )
        paths_t = torch.tensor(paths_np, dtype=torch.float32)

        pnl = compute_pnl(
            paths=paths_t,
            model=model,
            s0=market_config.s0,
            k=market_config.k,
            r=market_config.r,
            T=market_config.T,
            n_steps=market_config.n_steps,
            cost_rate=config.cost_rate,
            initial_option_price=initial_option_price,
        )

        loss = torch_cvar(pnl, alpha=config.alpha)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        loss_history.append(loss.item())

        if (epoch + 1) % 50 == 0 or epoch == config.n_epochs - 1:
            print(f"  Epoch {epoch+1}/{config.n_epochs}, CVaR loss: {loss.item():.4f}")

    return model, loss_history
