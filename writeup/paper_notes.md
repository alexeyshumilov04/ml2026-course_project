# Paper Notes: Buehler et al. (2019) — Deep Hedging

**Paper:** Buehler, H., Gonon, L., Teichmann, J., & Wood, B. (2019). *Deep hedging*. Quantitative Finance, 19(8), 1271-1291. arXiv:1802.03042

---

## Key Insights

### 1. Problems with Classical Approach

Traditional hedging theory assumes:
- Continuous-time trading (impossible in practice)
- No transaction costs (unrealistic)
- Known model dynamics (model risk)
- Perfect replication (only for complete markets)

In reality: markets are incomplete, trading is discrete, costs exist, and models are misspecified.

### 2. Deep Hedging as Sequential Optimisation

The paper frames hedging as a **sequential decision-making problem** under uncertainty:

1. **State:** $X_t$ — all available market information at time $t$
2. **Action:** $\delta_t$ — hedge position to hold
3. **Terminal payoff:** $-\text{PnL}$ after transaction costs
4. **Policy:** $\pi: X_t \mapsto \delta_t$ — neural network

The objective: minimize a **risk measure** of the terminal P&L:

$$\min_{\pi} \rho(-P\&L(\pi))$$

where $\rho$ is a convex risk measure (typically CVaR or entropic risk).

This is an optimisation problem over trading strategies solved end-to-end
with simulated paths. It is often called "reinforcement learning" in a broad
sense, but it is **not** model-free RL in the Q-learning / policy-gradient
sense: the market simulator is known and differentiable, and the entire
strategy is trained by minimising a risk functional directly.

### 3. Key Contributions

- **Deep hedging framework:** Any differentiable risk measure + any market model
- **Theoretical guarantee:** Optimal strategy approximates the solution of a stochastic control problem
- **Practical results:** Outperforms classical delta-hedging under realistic market frictions
- **Path-dependent strategies:** RNN-based hedgers can learn strategies that depend on the full path history (e.g., volatility estimation)

### 4. Architecture

The paper uses:
- LSTM/RNN to handle path dependency
- Output: hedge position for each asset
- Loss: entropic risk or CVaR

### 5. Market Models Used

- GBM (simple baseline)
- Heston stochastic volatility
- Rough volatility models
- Calibrated to real S&P 500 options

---

## Relation to This Project

| Aspect | Original Paper | This Project |
|--------|---------------|--------------|
| Architecture | LSTM / RNN | Feedforward |
| Market model | GBM, Heston, rough volatility | GBM only |
| Risk measure | Entropic risk, CVaR | CVaR (95%) |
| Transaction costs | Yes | Yes |
| Training | End-to-end optimisation over simulated paths | End-to-end optimisation over simulated paths (differentiable P&L; not RL) |
| Assets | Multi-asset | Single asset (1D) |
| Real data | Calibrated to SPX options | Simulated only |

### Simplifications Made

1. **Feedforward instead of LSTM.** We use handcrafted features (S_t/S_0, tau_t, prev_delta) that capture the Markovian state. For a European option under GBM the optimal frictionless hedge is indeed a function of (S_t, t); the previous hedge ratio is added so that the policy can also depend on the current position when costs are present.

2. **GBM only.** Under GBM, Black-Scholes is the true optimal hedger (in the absence of costs). Our neural hedger's advantage comes from adapting to transaction costs, not from model misspecification.

3. **CVaR only.** The paper shows multiple risk measures work. We focus on CVaR because it is intuitive and easy to interpret.

4. **No real data calibration.** Our claims are limited to simulated GBM markets.

---

## Open Questions from the Paper

1. How much does the advantage of neural hedging grow under model misspecification (e.g., hedging a Heston option with a GBM-trained network)?
2. Does the neural hedger learn to implicitly estimate volatility from price history?
3. How does the performance scale to multi-asset and path-dependent options?
4. What is the right balance between network expressiveness and training data requirements?

---

## References

- Buehler, H., Gonon, L., Teichmann, J., & Wood, B. (2019). *Deep hedging*. Quantitative Finance, 19(8), 1271-1291.
- Buehler, H., Gonon, L., Teichmann, J., Wood, B., Mohan, B., & Kochems, J. (2019). *Deep hedging: hedging derivatives under friction*. SSRN.
- Ruf, J., & Wang, W. (2020). *Neural networks for option pricing and hedging: a literature review*. Journal of Computational Finance.
- Carbonneau, A. (2021). *Deep hedging of long-term financial derivatives*. arXiv:2106.06348.