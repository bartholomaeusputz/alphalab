from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alphalab.analytics.regime_diagnostics import (
    survivorship_delta,
    volatility_regime_report,
)


def test_volatility_regime_report_is_lagged_and_separates_regimes() -> None:
    dates = pd.bdate_range("2022-01-03", periods=80)
    rng = np.random.default_rng(123)
    # First 45 days calm, last 35 days volatile.
    mkt_vals = np.concatenate([rng.normal(0.0, 0.004, 45), rng.normal(0.0, 0.035, 35)])
    strat_vals = np.concatenate([rng.normal(0.001, 0.003, 45), rng.normal(-0.002, 0.02, 35)])
    mkt = pd.Series(mkt_vals, index=dates)
    strat = pd.Series(strat_vals, index=dates)

    report = volatility_regime_report(
        strat,
        mkt,
        vol_window=10,
        high_vol_quantile=0.70,
        threshold_mode="expanding_lagged",
    )
    assert report["high_vol"].n_periods > 0
    assert report["low_vol"].n_periods > 0
    assert report["high_vol"].annual_vol > report["low_vol"].annual_vol

    # Perturbing the final observation must not alter earlier regime labels/counts.
    mkt_mod = mkt.copy()
    mkt_mod.iloc[-1] = 0.50
    report_mod = volatility_regime_report(
        strat.iloc[:-1],
        mkt_mod.iloc[:-1],
        vol_window=10,
        high_vol_quantile=0.70,
        threshold_mode="expanding_lagged",
    )
    assert report_mod["n_classified_periods"] == report["n_classified_periods"] - 1

    with pytest.raises(ValueError, match="high_vol_quantile"):
        volatility_regime_report(strat, mkt, high_vol_quantile=1.0)
    with pytest.raises(ValueError, match="threshold_mode"):
        volatility_regime_report(strat, mkt, threshold_mode="invalid")


def test_survivorship_delta_numerical_and_failure_cases() -> None:
    dates = pd.bdate_range("2023-01-02", periods=60)
    pit = pd.Series(0.0005, index=dates)
    biased = pd.Series(0.0015, index=dates)

    delta = survivorship_delta(pit, biased, periods_per_year=252)
    assert delta.n_common_periods == 60
    assert np.isclose(delta.pit.annual_return, 1.0005**252 - 1.0, atol=1e-12)
    assert np.isclose(delta.biased.annual_return, 1.0015**252 - 1.0, atol=1e-12)
    assert np.isclose(
        delta.annual_return_bias,
        delta.biased.annual_return - delta.pit.annual_return,
        atol=1e-12,
    )
    assert delta.annual_return_bias > 0

    with pytest.raises(ValueError, match="overlapping"):
        survivorship_delta(pit.iloc[:10], biased.iloc[30:])
