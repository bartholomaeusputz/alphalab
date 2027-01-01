from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alphalab.analytics.walk_forward_ml import (
    ExpandingRidgeEstimator,
    WalkForwardConfig,
    combine_walk_forward_ensemble,
    verify_no_lookahead_leakage,
    walk_forward_predict,
)


def _synthetic_panel(n_dates: int = 36, n_assets: int = 8, seed: int = 7):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-31", periods=n_dates, freq="ME")
    symbols = [f"S{i}.DE" for i in range(n_assets)]
    index = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
    x1 = rng.normal(size=len(index))
    x2 = rng.normal(size=len(index))
    noise = rng.normal(scale=0.1, size=len(index))
    y = 0.02 * x1 - 0.01 * x2 + noise
    features = pd.DataFrame({"f1": x1, "f2": x2}, index=index)
    target = pd.Series(y, index=index, name="fwd_ret")
    return features, target


def test_expanding_ridge_matches_analytical_solution() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 3))
    y = X @ np.array([2.0, -1.0, 0.5]) + 1.5
    alpha = 5.0

    est = ExpandingRidgeEstimator(alpha=alpha, fit_intercept=True).fit(X, y)
    xc = X - X.mean(axis=0)
    yc = y - y.mean()
    expected_coef = np.linalg.solve(xc.T @ xc + alpha * np.eye(3), xc.T @ yc)
    expected_intercept = y.mean() - X.mean(axis=0) @ expected_coef

    assert np.allclose(est.coef_, expected_coef, atol=1e-12)
    assert np.isclose(est.intercept_, expected_intercept, atol=1e-12)
    assert np.allclose(est.predict(X), X @ expected_coef + expected_intercept, atol=1e-12)

    with pytest.raises(ValueError, match="alpha"):
        ExpandingRidgeEstimator(alpha=0.0)
    with pytest.raises(RuntimeError, match="fitted"):
        ExpandingRidgeEstimator(alpha=1.0).predict(X)


def test_walk_forward_respects_purge_lag_and_custom_estimator() -> None:
    features, target = _synthetic_panel(n_dates=20, n_assets=6)
    cfg = WalkForwardConfig(min_train_periods=10, purge_lag=2, standardization="zscore")
    res = walk_forward_predict(features, target, config=cfg)

    dates = pd.DatetimeIndex(features.index.get_level_values("date").unique()).sort_values()
    assert not res.period_diagnostics.empty
    for _, row in res.period_diagnostics.iterrows():
        pred_pos = dates.get_loc(row["date"])
        train_end_pos = dates.get_loc(row["train_end"])
        assert pred_pos - train_end_pos == 2
        assert row["n_train_periods"] >= 10

    # Custom estimator protocol plug-in (zero external deps).
    class MeanPredictor:
        def fit(self, X: np.ndarray, y: np.ndarray) -> None:
            self.mean_ = float(np.mean(y))

        def predict(self, X: np.ndarray) -> np.ndarray:
            return np.full(X.shape[0], self.mean_, dtype=float)

    custom_res = walk_forward_predict(
        features,
        target,
        estimator_factory=MeanPredictor,
        config=WalkForwardConfig(min_train_periods=10, purge_lag=1, standardization="rank"),
    )
    assert not custom_res.predictions.empty


def test_walk_forward_validation_errors() -> None:
    features, target = _synthetic_panel(n_dates=6, n_assets=4)
    with pytest.raises(ValueError, match="purge_lag"):
        WalkForwardConfig(min_train_periods=4, purge_lag=0)
    with pytest.raises(ValueError, match="min_train_periods"):
        WalkForwardConfig(min_train_periods=1)
    with pytest.raises(ValueError, match="Insufficient distinct dates"):
        walk_forward_predict(features, target, config=WalkForwardConfig(min_train_periods=10))
    dup = pd.concat([features.iloc[:1], features])
    with pytest.raises(ValueError, match="duplicate"):
        walk_forward_predict(dup, target, config=WalkForwardConfig(min_train_periods=3))


def test_verify_no_lookahead_leakage_passes_clean_and_catches_leaky() -> None:
    features, target = _synthetic_panel(n_dates=24, n_assets=6)
    dates = pd.DatetimeIndex(features.index.get_level_values("date").unique()).sort_values()
    cutoff = dates[18]
    cfg = WalkForwardConfig(min_train_periods=10, purge_lag=1, standardization="zscore")

    clean_check = verify_no_lookahead_leakage(
        lambda x, y: walk_forward_predict(x, y, config=cfg).predictions,
        features,
        target,
        cutoff_date=cutoff,
    )
    assert clean_check.passed is True
    assert clean_check.n_compared > 0
    assert clean_check.max_abs_diff <= 1e-12

    # Deliberately leaky pipeline: global full-sample z-scoring leaks future rows.
    def leaky_pipeline(x: pd.DataFrame, y: pd.Series) -> pd.Series:
        x_global = (x - x.mean()) / x.std()
        return walk_forward_predict(
            x_global,
            y,
            config=WalkForwardConfig(min_train_periods=10, purge_lag=1, standardization="none"),
        ).predictions

    leaky_check = verify_no_lookahead_leakage(
        leaky_pipeline,
        features,
        target,
        cutoff_date=cutoff,
    )
    assert leaky_check.passed is False
    assert leaky_check.max_abs_diff > 1e-6


def test_target_transform_rank_is_leak_free_and_validated() -> None:
    features, target = _synthetic_panel(n_dates=24, n_assets=8, seed=11)
    dates = pd.DatetimeIndex(features.index.get_level_values("date").unique()).sort_values()
    cutoff = dates[18]

    with pytest.raises(ValueError, match="target_transform"):
        WalkForwardConfig(min_train_periods=6, target_transform="zscore")

    cfg = WalkForwardConfig(
        min_train_periods=10,
        purge_lag=1,
        standardization="zscore",
        target_transform="rank",
    )
    res = walk_forward_predict(features, target, config=cfg)
    assert not res.predictions.empty
    # Centered percentile ranks are bounded in [-0.5, 0.5]; predictions stay well-scaled.
    assert np.isfinite(res.predictions.to_numpy(dtype=float)).all()

    check = verify_no_lookahead_leakage(
        lambda x, y: walk_forward_predict(x, y, config=cfg).predictions,
        features,
        target,
        cutoff_date=cutoff,
    )
    assert check.passed is True
    assert check.max_abs_diff <= 1e-12


def test_combine_walk_forward_ensemble_weighting_and_leakage() -> None:
    _, target = _synthetic_panel(n_dates=24, n_assets=10, seed=5)
    dates = pd.DatetimeIndex(target.index.get_level_values("date").unique()).sort_values()

    # Construct a perfect positive model and an inverted model.
    good_model = target * 2.0 + 1.0
    bad_model = -target * 3.0 - 0.5
    preds_df = pd.DataFrame({"good": good_model, "bad": bad_model})

    combined, weights = combine_walk_forward_ensemble(
        {"good": good_model, "bad": bad_model},
        target,
        lookback_periods=8,
        purge_lag=1,
        temperature=0.05,
        min_periods=4,
    )
    assert not combined.empty
    assert list(weights.columns) == ["good", "bad"]
    assert np.allclose(weights.sum(axis=1).to_numpy(dtype=float), 1.0, atol=1e-12)
    # Warm-up periods use equal weights.
    assert np.allclose(weights.iloc[:4].to_numpy(dtype=float), 0.5, atol=1e-12)
    # After warm-up, the positive-IC model strictly dominates.
    assert (weights.iloc[5:]["good"] > 0.99).all()
    assert (weights.iloc[5:]["bad"] < 0.01).all()

    # Leakage verification: perturbing features/targets after cutoff cannot affect <= cutoff.
    cutoff = dates[16]
    check = verify_no_lookahead_leakage(
        lambda x, y: combine_walk_forward_ensemble(
            {col: x[col] for col in x.columns},
            y,
            lookback_periods=8,
            purge_lag=1,
            temperature=0.05,
            min_periods=4,
        )[0],
        preds_df,
        target,
        cutoff_date=cutoff,
    )
    assert check.passed is True
    assert check.max_abs_diff <= 1e-12

    # Argument validation.
    with pytest.raises(ValueError, match="non-empty"):
        combine_walk_forward_ensemble({}, target)
    with pytest.raises(ValueError, match="purge_lag"):
        combine_walk_forward_ensemble({"good": good_model}, target, purge_lag=0)
    with pytest.raises(ValueError, match="lookback_periods"):
        combine_walk_forward_ensemble({"good": good_model}, target, lookback_periods=1)
    with pytest.raises(ValueError, match="min_periods"):
        combine_walk_forward_ensemble(
            {"good": good_model}, target, lookback_periods=6, min_periods=7
        )
    with pytest.raises(ValueError, match="temperature"):
        combine_walk_forward_ensemble({"good": good_model}, target, temperature=0.0)
