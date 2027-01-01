"""Expanding-window cross-sectional factor combiner and look-ahead leakage checks.

Implemented strictly with NumPy/pandas so AlphaLab core requires no external ML
dependencies. External estimators (e.g., scikit-learn GBDT or ElasticNet) can
be supplied via the ``CrossSectionalEstimator`` protocol.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Protocol, runtime_checkable

import numpy as np
import pandas as pd

_VALID_STANDARDIZATIONS = frozenset({"zscore", "rank", "none"})


@runtime_checkable
class CrossSectionalEstimator(Protocol):
    """Minimal scikit-learn-compatible estimator interface for panel models."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> Any: ...

    def predict(self, X: np.ndarray) -> np.ndarray: ...


class ExpandingRidgeEstimator:
    """Closed-form L2-regularized linear regression (zero external ML deps)."""

    def __init__(self, alpha: float = 10.0, *, fit_intercept: bool = True) -> None:
        if not np.isfinite(alpha) or alpha <= 0.0:
            raise ValueError("alpha must be positive and finite")
        self.alpha = float(alpha)
        self.fit_intercept = bool(fit_intercept)
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ExpandingRidgeEstimator":
        x_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float).reshape(-1)
        if x_arr.ndim != 2:
            raise ValueError("X must be a 2D array")
        if x_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("X and y must have the same number of rows")
        if x_arr.shape[0] == 0 or x_arr.shape[1] == 0:
            raise ValueError("X and y must be non-empty")
        if not np.isfinite(x_arr).all() or not np.isfinite(y_arr).all():
            raise ValueError("X and y must contain only finite values")

        if self.fit_intercept:
            x_mean = x_arr.mean(axis=0)
            y_mean = float(y_arr.mean())
            x_centered = x_arr - x_mean
            y_centered = y_arr - y_mean
        else:
            x_mean = np.zeros(x_arr.shape[1], dtype=float)
            y_mean = 0.0
            x_centered = x_arr
            y_centered = y_arr

        gram = x_centered.T @ x_centered + self.alpha * np.eye(x_arr.shape[1], dtype=float)
        rhs = x_centered.T @ y_centered
        self.coef_ = np.linalg.solve(gram, rhs)
        self.intercept_ = float(y_mean - x_mean @ self.coef_) if self.fit_intercept else 0.0
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("ExpandingRidgeEstimator must be fitted before predict()")
        x_arr = np.asarray(X, dtype=float)
        if x_arr.ndim != 2 or x_arr.shape[1] != self.coef_.shape[0]:
            raise ValueError("X feature dimension does not match fitted estimator")
        return x_arr @ self.coef_ + self.intercept_


@dataclass(frozen=True)
class WalkForwardConfig:
    """Timing and cross-sectional preprocessing rules for walk-forward runs."""

    min_train_periods: int = 24
    purge_lag: int = 1
    standardization: str = "zscore"
    clip_zscore: float = 3.0
    max_train_periods: int | None = None

    def __post_init__(self) -> None:
        if self.min_train_periods < 2:
            raise ValueError("min_train_periods must be >= 2")
        if self.purge_lag < 1:
            raise ValueError("purge_lag must be >= 1 to avoid same-period target leakage")
        if self.standardization not in _VALID_STANDARDIZATIONS:
            raise ValueError(
                f"standardization must be one of {sorted(_VALID_STANDARDIZATIONS)}"
            )
        if not np.isfinite(self.clip_zscore) or self.clip_zscore <= 0:
            raise ValueError("clip_zscore must be positive and finite")
        if self.max_train_periods is not None and self.max_train_periods < self.min_train_periods:
            raise ValueError("max_train_periods must be >= min_train_periods")


@dataclass(frozen=True)
class WalkForwardResult:
    """Out-of-sample predictions and per-period audit metadata."""

    predictions: pd.Series
    period_diagnostics: pd.DataFrame
    feature_weights: pd.DataFrame


@dataclass(frozen=True)
class LeakageCheckResult:
    """Outcome of a future-perturbation point-in-time leakage test."""

    passed: bool
    cutoff_date: pd.Timestamp
    max_abs_diff: float
    n_compared: int
    message: str


def _validate_panel(features: pd.DataFrame, target: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    if not isinstance(features.index, pd.MultiIndex) or features.index.nlevels != 2:
        raise ValueError("features must have a 2-level MultiIndex (date, symbol)")
    if not isinstance(target.index, pd.MultiIndex) or target.index.nlevels != 2:
        raise ValueError("target must have a 2-level MultiIndex (date, symbol)")
    if features.empty or features.shape[1] == 0:
        raise ValueError("features must be non-empty")
    if features.index.has_duplicates:
        raise ValueError("features contains duplicate (date, symbol) index entries")
    if target.index.has_duplicates:
        raise ValueError("target contains duplicate (date, symbol) index entries")

    feat = features.copy()
    tgt = target.copy()
    feat.index = pd.MultiIndex.from_arrays(
        [
            pd.to_datetime(feat.index.get_level_values(0)),
            feat.index.get_level_values(1).astype(str).str.upper(),
        ],
        names=["date", "symbol"],
    )
    tgt.index = pd.MultiIndex.from_arrays(
        [
            pd.to_datetime(tgt.index.get_level_values(0)),
            tgt.index.get_level_values(1).astype(str).str.upper(),
        ],
        names=["date", "symbol"],
    )
    return feat.sort_index(), tgt.sort_index()


def _standardize_cross_section(frame: pd.DataFrame, config: WalkForwardConfig) -> pd.DataFrame:
    """Standardize each decision date independently (never uses other dates)."""
    if config.standardization == "none":
        return frame.copy()

    parts: list[pd.DataFrame] = []
    for _, slice_df in frame.groupby(level="date", sort=True):
        numeric = slice_df.apply(pd.to_numeric, errors="coerce")
        if config.standardization == "zscore":
            mean = numeric.mean(axis=0, skipna=True)
            std = numeric.std(axis=0, ddof=0, skipna=True).replace(0.0, np.nan)
            norm = (numeric - mean) / std
            norm = norm.clip(lower=-config.clip_zscore, upper=config.clip_zscore)
        else:
            ranked = numeric.rank(axis=0, pct=True, na_option="keep")
            norm = ranked - 0.5
        parts.append(norm)
    return pd.concat(parts, axis=0).sort_index()


def walk_forward_predict(
    features: pd.DataFrame,
    target: pd.Series,
    *,
    estimator_factory: Callable[[], CrossSectionalEstimator] | None = None,
    config: WalkForwardConfig | None = None,
) -> WalkForwardResult:
    """Generate leak-free out-of-sample cross-sectional predictions.

    At decision date ``dates[i]``, the model fits strictly on periods ending at
    ``dates[i - config.purge_lag]`` (never reading ``dates[i]`` targets or any
    subsequent period) and predicts scores on ``dates[i]``.
    """
    cfg = config or WalkForwardConfig()
    factory = estimator_factory or (lambda: ExpandingRidgeEstimator(alpha=10.0))
    feat, tgt = _validate_panel(features, target)
    dates = pd.DatetimeIndex(feat.index.get_level_values("date").unique()).sort_values()
    if len(dates) < cfg.min_train_periods + cfg.purge_lag:
        raise ValueError(
            f"Insufficient distinct dates ({len(dates)}) for min_train_periods="
            f"{cfg.min_train_periods} and purge_lag={cfg.purge_lag}"
        )

    feat_std = _standardize_cross_section(feat, cfg)
    aligned_tgt = tgt.reindex(feat_std.index)
    feature_cols = list(feat_std.columns)

    pred_chunks: list[pd.Series] = []
    diag_rows: list[dict[str, Any]] = []
    weight_rows: list[dict[str, Any]] = []

    for i in range(cfg.min_train_periods + cfg.purge_lag - 1, len(dates)):
        pred_date = dates[i]
        train_end_idx = i - cfg.purge_lag
        if cfg.max_train_periods is not None:
            train_start_idx = max(0, train_end_idx - cfg.max_train_periods + 1)
        else:
            train_start_idx = 0
        train_dates = dates[train_start_idx : train_end_idx + 1]
        if len(train_dates) < cfg.min_train_periods:
            continue

        train_mask = feat_std.index.get_level_values("date").isin(train_dates)
        x_train_df = feat_std.loc[train_mask, feature_cols]
        y_train_s = pd.to_numeric(aligned_tgt.loc[train_mask], errors="coerce")
        valid_train = np.isfinite(x_train_df.to_numpy(dtype=float)).all(axis=1) & np.isfinite(
            y_train_s.to_numpy(dtype=float)
        )
        if int(valid_train.sum()) < max(2, len(feature_cols)):
            continue

        x_pred_df = feat_std.loc[feat_std.index.get_level_values("date") == pred_date, feature_cols]
        valid_pred = np.isfinite(x_pred_df.to_numpy(dtype=float)).all(axis=1)
        if not valid_pred.any():
            continue

        estimator = factory()
        if not isinstance(estimator, CrossSectionalEstimator):
            raise TypeError("estimator_factory must return an object implementing fit/predict")
        estimator.fit(
            x_train_df.to_numpy(dtype=float)[valid_train],
            y_train_s.to_numpy(dtype=float)[valid_train],
        )
        preds = np.asarray(
            estimator.predict(x_pred_df.to_numpy(dtype=float)[valid_pred]),
            dtype=float,
        ).reshape(-1)
        pred_index = x_pred_df.index[valid_pred]
        pred_chunks.append(pd.Series(preds, index=pred_index, name="prediction"))

        diag_rows.append(
            {
                "date": pred_date,
                "train_start": train_dates[0],
                "train_end": train_dates[-1],
                "n_train_periods": int(len(train_dates)),
                "n_train_rows": int(valid_train.sum()),
                "n_pred_rows": int(valid_pred.sum()),
            }
        )
        coef = getattr(estimator, "coef_", None)
        if coef is not None:
            coef_arr = np.asarray(coef, dtype=float).reshape(-1)
            if coef_arr.shape[0] == len(feature_cols):
                row = {"date": pred_date}
                for col, val in zip(feature_cols, coef_arr):
                    row[col] = float(val)
                weight_rows.append(row)

    if pred_chunks:
        predictions = pd.concat(pred_chunks).sort_index()
    else:
        predictions = pd.Series(
            dtype=float,
            index=pd.MultiIndex.from_arrays([pd.DatetimeIndex([]), []], names=["date", "symbol"]),
            name="prediction",
        )
    diagnostics = pd.DataFrame(diag_rows)
    weights = (
        pd.DataFrame(weight_rows).set_index("date").sort_index()
        if weight_rows
        else pd.DataFrame(columns=feature_cols)
    )
    return WalkForwardResult(
        predictions=predictions,
        period_diagnostics=diagnostics,
        feature_weights=weights,
    )


def verify_no_lookahead_leakage(
    pipeline_fn: Callable[[pd.DataFrame, pd.Series], pd.Series],
    features: pd.DataFrame,
    target: pd.Series,
    *,
    cutoff_date: str | pd.Timestamp,
    seed: int = 42,
    atol: float = 1e-12,
) -> LeakageCheckResult:
    """Assert predictions on or before ``cutoff_date`` are invariant to future noise.

    Perturbs all feature and target rows strictly after ``cutoff_date`` using
    deterministic noise and compares ``pipeline_fn`` outputs on ``date <= cutoff_date``.
    """
    feat, tgt = _validate_panel(features, target)
    cutoff = pd.Timestamp(cutoff_date)

    baseline = pipeline_fn(feat.copy(), tgt.copy()).sort_index()
    rng = np.random.default_rng(seed)

    pert_feat = feat.copy()
    future_feat_mask = pert_feat.index.get_level_values("date") > cutoff
    if not future_feat_mask.any():
        raise ValueError(f"No feature rows exist after cutoff_date={cutoff.date()}")
    noise_x = rng.normal(loc=0.0, scale=10.0, size=(int(future_feat_mask.sum()), pert_feat.shape[1]))
    pert_feat.loc[future_feat_mask] = pert_feat.loc[future_feat_mask].to_numpy(dtype=float) + noise_x

    pert_tgt = tgt.copy()
    future_tgt_mask = pert_tgt.index.get_level_values("date") > cutoff
    if future_tgt_mask.any():
        noise_y = rng.normal(loc=0.0, scale=1.0, size=int(future_tgt_mask.sum()))
        pert_tgt.loc[future_tgt_mask] = pert_tgt.loc[future_tgt_mask].to_numpy(dtype=float) + noise_y

    perturbed = pipeline_fn(pert_feat, pert_tgt).sort_index()
    base_past = baseline.loc[baseline.index.get_level_values("date") <= cutoff]
    pert_past = perturbed.loc[perturbed.index.get_level_values("date") <= cutoff]

    common = base_past.index.intersection(pert_past.index)
    if len(common) == 0:
        return LeakageCheckResult(
            passed=False,
            cutoff_date=cutoff,
            max_abs_diff=float("inf"),
            n_compared=0,
            message="No overlapping predictions on or before cutoff_date to compare.",
        )
    if len(base_past) != len(pert_past):
        return LeakageCheckResult(
            passed=False,
            cutoff_date=cutoff,
            max_abs_diff=float("inf"),
            n_compared=int(len(common)),
            message=(
                f"Prediction index changed before cutoff_date "
                f"(baseline={len(base_past)}, perturbed={len(pert_past)})."
            ),
        )

    diff = np.abs(
        base_past.reindex(common).to_numpy(dtype=float)
        - pert_past.reindex(common).to_numpy(dtype=float)
    )
    max_diff = float(np.nanmax(diff)) if len(diff) else 0.0
    passed = bool(np.isfinite(max_diff) and max_diff <= atol)
    message = (
        f"PASS: max_abs_diff={max_diff:.3e} <= {atol:.1e} across {len(common)} rows."
        if passed
        else f"FAIL: look-ahead leakage detected (max_abs_diff={max_diff:.3e} > {atol:.1e})."
    )
    return LeakageCheckResult(
        passed=passed,
        cutoff_date=cutoff,
        max_abs_diff=max_diff,
        n_compared=int(len(common)),
        message=message,
    )


__all__ = [
    "CrossSectionalEstimator",
    "ExpandingRidgeEstimator",
    "LeakageCheckResult",
    "WalkForwardConfig",
    "WalkForwardResult",
    "verify_no_lookahead_leakage",
    "walk_forward_predict",
]
