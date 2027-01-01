---
name: alphalab-cross-market-factor-audit
description: Audit a cross-market or ML-vs-linear factor backtest in AlphaLab before recommending deployment. Checks look-ahead leakage, survivorship bias, transaction-cost decay, volatility-regime concentration, Fama-French alpha significance, and market-convention differences.
---

# Cross-market factor audit

Review a candidate factor or walk-forward ML strategy across markets (for example, Xetra European equities versus China A-shares) using verifiable AlphaLab evidence rather than headline backtest Sharpe alone.

## Required audit checklist

1. **Point-in-time leakage check:** Confirm `verify_no_lookahead_leakage(...)` passed on the exact pipeline (`max_abs_diff <= atol`) and that standardization, training windows, and `purge_lag >= 1` never read target values or prices from the prediction date or later.
2. **Survivorship and universe bias:** Report `survivorship_delta(...)` comparing a point-in-time universe (including demotions/delistings) against any current-constituents proxy. Explicitly state when historical delisted tickers are unavailable from the data source.
3. **Transaction-cost and turnover decay:** Compare gross (0 bps), institutional (e.g., 10 bps), and stressed (e.g., 25 bps) net returns, annualized volatility, Sharpe ratio, and max drawdown. Flag any strategy whose edge disappears at realistic spreads.
4. **Volatility-regime concentration:** Report `volatility_regime_report(...)` using strictly lagged volatility labels (`high_vol` vs. `low_vol`). Flag strategies that rely on a single crisis rebound or collapse during high-volatility regimes.
5. **Factor attribution:** Inspect `alpha_beta` (CAPM and multi-factor OLS with Newey-West standard errors against matched regional benchmarks such as Kenneth French Europe 5-Factor + Momentum). Separate statistically significant alpha from known beta/SMB/HML/MOM exposure.
6. **Market-convention comparability:** Explicitly disclose structural differences when comparing markets (`currency`, `lot_size`, `settlement` T+0 vs. T+1, daily price limits vs. `limit_up=limit_down=0` no-limit markets, and sample coverage).

## Decision rule

End every audit with one explicit verdict and short justification:

- **Invest (live candidate):** Passes leakage test, survives net-of-cost stress, retains positive unseen holdout performance without unacceptable survivorship distortion, and demonstrates robust regime/attribution evidence.
- **Paper-trade (monitor):** Passes leakage test with promising holdout signal, but has sample-length, cost-sensitivity, or survivorship gaps that require live monitoring before committing capital.
- **Reject:** Fails leakage verification, collapses net of realistic costs, relies solely on survivorship-biased constituents or a single regime, or lacks economic rationale.

Never invent missing metrics. If an evidence block is absent or inconclusive, lower the verdict accordingly and list the exact artifact needed to close the gap.
