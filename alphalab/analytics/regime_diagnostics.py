"""Volatility-regime split and survivorship-bias delta diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

_VALID_THRESHOLD_MODES = frozenset({"expanding_lagged", "full_sample_reference"})


@dataclass(frozen=True)
class RegimeMetrics:
    """Summary risk/return metrics for a single return subset."""

    regime: str
    n_periods: int
    annual_return: float
    annual_vol: float
    sharpe: float
    max_drawdown: float
    hit_rate: float


@dataclass(frozen=True)
class SurvivorshipDelta:
    """Paired comparison between point-in-time and survivorship-biased returns."""

    n_common_periods: int
    pit: RegimeMetrics
    biased: RegimeMetrics
    annual_return_bias: float
    sharpe_bias: float
    max_drawdown_bias: float


def _compute_metrics(
    returns: pd.Series,
    *,
    label: str,
    periods_per_year: int = 252,
    risk_free_rate: float = 0.0,
) -> RegimeMetrics:
    clean = pd.to_numeric(returns, errors="coerce").dropna().astype(float)
    n = int(len(clean))
    if n == 0:
        return RegimeMetrics(label, 0, 0.0, 0.0, 0.0, 0.0, 0.0)
    equity = (1.0 + clean).cumprod()
    years = n / periods_per_year
    end_wealth = float(equity.iloc[-1])
    annual_return = float(end_wealth ** (1.0 / years) - 1.0) if years > 0 and end_wealth > 0 else -1.0
    std = float(clean.std(ddof=1)) if n > 1 else 0.0
    annual_vol = float(std * np.sqrt(periods_per_year))
    period_rf = (1.0 + risk_free_rate) ** (1.0 / periods_per_year) - 1.0
    excess = clean - period_rf
    excess_std = float(excess.std(ddof=1)) if n > 1 else 0.0
    sharpe = float(excess.mean() / excess_std * np.sqrt(periods_per_year)) if excess_std > 0 else 0.0
    drawdown = equity / equity.cummax() - 1.0
    hit_rate = float((clean > 0.0).mean())
    return RegimeMetrics(
        regime=label,
        n_periods=n,
        annual_return=annual_return,
        annual_vol=annual_vol,
        sharpe=sharpe,
        max_drawdown=float(drawdown.min()),
        hit_rate=hit_rate,
    )


def volatility_regime_report(
    strategy_returns: pd.Series,
    market_returns: pd.Series,
    *,
    vol_window: int = 20,
    high_vol_quantile: float = 0.70,
    periods_per_year: int = 252,
    risk_free_rate: float = 0.0,
    threshold_mode: str = "expanding_lagged",
) -> dict[str, Any]:
    """Evaluate strategy performance across lagged market-volatility regimes.

    By default (``threshold_mode="expanding_lagged"``), both the trailing market
    volatility and its quantile threshold at date ``t`` use strictly past
    observations (``<= t - 1``) so regime labels introduce zero look-ahead.
    ``"full_sample_reference"`` is provided explicitly as an ex-post diagnostic.
    """
    if vol_window < 2:
        raise ValueError("vol_window must be >= 2")
    if not 0.0 < high_vol_quantile < 1.0:
        raise ValueError("high_vol_quantile must lie strictly in (0, 1)")
    if threshold_mode not in _VALID_THRESHOLD_MODES:
        raise ValueError(
            f"threshold_mode must be one of {sorted(_VALID_THRESHOLD_MODES)}"
        )

    strat = pd.to_numeric(strategy_returns, errors="coerce").dropna().copy()
    mkt = pd.to_numeric(market_returns, errors="coerce").dropna().copy()
    strat.index = pd.to_datetime(strat.index)
    mkt.index = pd.to_datetime(mkt.index)

    aligned = pd.concat([strat.rename("strategy"), mkt.rename("market")], axis=1, join="inner")
    aligned = aligned.sort_index().dropna()
    if len(aligned) < vol_window + 2:
        raise ValueError(
            f"Insufficient aligned observations ({len(aligned)}) for vol_window={vol_window}"
        )

    lagged_vol = aligned["market"].rolling(vol_window, min_periods=vol_window).std(ddof=1).shift(1)
    if threshold_mode == "expanding_lagged":
        threshold = (
            lagged_vol.expanding(min_periods=vol_window)
            .quantile(high_vol_quantile)
            .shift(1)
        )
    else:
        cutoff_val = float(lagged_vol.dropna().quantile(high_vol_quantile))
        threshold = pd.Series(cutoff_val, index=lagged_vol.index, dtype=float)

    classified = pd.DataFrame(
        {"strategy": aligned["strategy"], "lagged_vol": lagged_vol, "threshold": threshold}
    ).dropna()
    is_high = classified["lagged_vol"] >= classified["threshold"]
    high_metrics = _compute_metrics(
        classified.loc[is_high, "strategy"],
        label="high_vol",
        periods_per_year=periods_per_year,
        risk_free_rate=risk_free_rate,
    )
    low_metrics = _compute_metrics(
        classified.loc[~is_high, "strategy"],
        label="low_vol",
        periods_per_year=periods_per_year,
        risk_free_rate=risk_free_rate,
    )
    return {
        "threshold_mode": threshold_mode,
        "vol_window": int(vol_window),
        "high_vol_quantile": float(high_vol_quantile),
        "n_classified_periods": int(len(classified)),
        "high_vol": high_metrics,
        "low_vol": low_metrics,
    }


def survivorship_delta(
    pit_returns: pd.Series,
    biased_returns: pd.Series,
    *,
    periods_per_year: int = 252,
    risk_free_rate: float = 0.0,
) -> SurvivorshipDelta:
    """Quantify return/Sharpe/drawdown distortion (``biased - pit``)."""
    pit = pd.to_numeric(pit_returns, errors="coerce").dropna().copy()
    biased = pd.to_numeric(biased_returns, errors="coerce").dropna().copy()
    pit.index = pd.to_datetime(pit.index)
    biased.index = pd.to_datetime(biased.index)

    aligned = pd.concat([pit.rename("pit"), biased.rename("biased")], axis=1, join="inner").dropna()
    if len(aligned) < 2:
        raise ValueError(
            f"Need at least 2 overlapping periods to compute survivorship delta, got {len(aligned)}"
        )

    pit_m = _compute_metrics(
        aligned["pit"],
        label="pit",
        periods_per_year=periods_per_year,
        risk_free_rate=risk_free_rate,
    )
    biased_m = _compute_metrics(
        aligned["biased"],
        label="biased",
        periods_per_year=periods_per_year,
        risk_free_rate=risk_free_rate,
    )
    return SurvivorshipDelta(
        n_common_periods=int(len(aligned)),
        pit=pit_m,
        biased=biased_m,
        annual_return_bias=float(biased_m.annual_return - pit_m.annual_return),
        sharpe_bias=float(biased_m.sharpe - pit_m.sharpe),
        max_drawdown_bias=float(biased_m.max_drawdown - pit_m.max_drawdown),
    )


__all__ = [
    "RegimeMetrics",
    "SurvivorshipDelta",
    "survivorship_delta",
    "volatility_regime_report",
]
