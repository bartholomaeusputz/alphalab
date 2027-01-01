from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alphalab.dataio.errors import MissingDataError
from alphalab.dataio.providers.parquet_bundle import (
    CN_A_SHARE,
    NO_LIMIT_EXECUTION_DATA_FILL_SOURCE,
    XETRA_EQUITY,
    MarketConvention,
    ParquetBundleProvider,
    create_parquet_bundle_engine,
    load_kenneth_french_factors,
    parse_kenneth_french_csv,
)
from alphalab.strategy.engine import run_strategy_backtest
from alphalab.strategy.repository import StrategyRepository
from alphalab.validation.builtins import DEFAULT_VALIDATION_SOURCE
from alphalab.validation.runtime import execute_validation

_KF_5F_SAMPLE = """This file was created by CMPT_ME_BEME_OP_INV_RETS using the 202610 CRSP database.
It contains a value-weighted return series.

,Mkt-RF,SMB,HML,RMW,CMA,RF
202401,  1.20, -0.35,  0.40,  0.15, -0.10,  0.40
202402,  2.10,  0.50, -0.25,  0.30,  0.05,  0.41
202403, -99.99, 0.20,  0.10, -0.05,  0.12,  0.42

Annual Factors: January-December
,Mkt-RF,SMB,HML,RMW,CMA,RF
2024, 10.0, 1.0, 2.0, 0.5, 0.2, 4.5
"""

_KF_MOM_SAMPLE = """Europe Momentum Factor (Mom)

,Mom
202401,  1.50
202402, -0.80
202403,  0.90

Annual Factors: January-December
,Mom
2024, 8.2
"""


def _write_synthetic_xetra_bundle(bundle_dir: Path, *, include_delisting: bool = True) -> None:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    dates = pd.bdate_range("2024-01-02", periods=90)
    specs = [
        ("SAP.DE", 140.0, 0.0012, None),
        ("SIE.DE", 160.0, 0.0008, None),
        ("ALV.DE", 240.0, 0.0005, None),
        ("OLD.DE", 50.0, -0.0020, dates[55] if include_delisting else None),
    ]
    bar_rows = []
    for symbol, start_price, drift, delist_date in specs:
        price = start_price
        for idx, dt in enumerate(dates):
            if delist_date is not None and dt >= delist_date:
                continue
            noise = 0.004 * np.sin(idx * 0.4 + len(symbol))
            ret = drift + noise
            open_p = price
            close_p = price * (1.0 + ret)
            bar_rows.append(
                {
                    "date": dt,
                    "symbol": symbol,
                    "open": open_p,
                    "high": max(open_p, close_p) * 1.005,
                    "low": min(open_p, close_p) * 0.995,
                    "close": close_p,
                    "volume": 200_000.0,
                }
            )
            price = close_p
    pd.DataFrame(bar_rows).to_parquet(bundle_dir / "bars.parquet", index=False)

    instruments = pd.DataFrame(
        [
            {
                "snapshot_date": dates[0],
                "symbol": symbol,
                "listed_date": dates[0],
                "de_listed_date": delist_date if delist_date is not None else pd.NaT,
                "asset_type": "CS",
            }
            for symbol, _, _, delist_date in specs
        ]
    )
    instruments.to_parquet(bundle_dir / "instruments.parquet", index=False)

    # Monthly Kenneth French-style factor CSV with 5 months covering the sample.
    kf_csv = """Synthetic Europe Factors

,Mkt-RF,SMB,HML,RMW,CMA,RF
202401,  1.20, -0.30,  0.40,  0.10, -0.10,  0.30
202402,  2.10,  0.20, -0.20,  0.25,  0.05,  0.30
202403,  0.80,  0.10,  0.30, -0.05,  0.15,  0.30
202404, -1.50, -0.40,  0.50,  0.20, -0.10,  0.30
202405,  1.70,  0.15,  0.10,  0.05,  0.00,  0.30
"""
    kf_path = bundle_dir / "factors.csv"
    kf_path.write_text(kf_csv, encoding="utf-8")
    factors = parse_kenneth_french_csv(kf_path)
    factors.to_parquet(bundle_dir / "factors.parquet")


def test_market_convention_presets_and_validation() -> None:
    assert XETRA_EQUITY.currency == "EUR"
    assert XETRA_EQUITY.lot_size == 1
    assert XETRA_EQUITY.settlement == "T+0"
    assert XETRA_EQUITY.has_price_limits is False
    assert CN_A_SHARE.settlement == "T+1"
    assert CN_A_SHARE.has_price_limits is True

    with pytest.raises(ValueError, match="lot_size"):
        MarketConvention(name="bad", currency="EUR", lot_size=0)
    with pytest.raises(ValueError, match="default_cost_bps"):
        MarketConvention(name="bad", currency="EUR", default_cost_bps=-1.0)
    with pytest.raises(ValueError, match="settlement"):
        MarketConvention(name="bad", currency="EUR", settlement="T+3")


def test_parse_and_join_kenneth_french_csv(tmp_path: Path) -> None:
    frame = parse_kenneth_french_csv(io.StringIO(_KF_5F_SAMPLE))
    assert list(frame.columns) == ["MKT", "SMB", "HML", "RMW", "CMA", "rf"]
    assert len(frame) == 3  # Stops cleanly before Annual Factors table.
    assert np.isclose(frame.loc[pd.Timestamp("2024-01-31"), "MKT"], 0.012)
    assert np.isnan(frame.loc[pd.Timestamp("2024-03-31"), "MKT"])
    assert np.isclose(frame.loc[pd.Timestamp("2024-03-31"), "rf"], 0.0042)

    p5 = tmp_path / "eu5.csv"
    pm = tmp_path / "eumom.csv"
    p5.write_text(_KF_5F_SAMPLE, encoding="utf-8")
    pm.write_text(_KF_MOM_SAMPLE, encoding="utf-8")
    joined = load_kenneth_french_factors(p5, pm)
    assert "MOM" in joined.columns
    assert np.isclose(joined.loc[pd.Timestamp("2024-02-29"), "MOM"], -0.008)

    with pytest.raises(ValueError, match="No monthly YYYYMM"):
        parse_kenneth_french_csv(io.StringIO("header,only\nno,dates\n"))


def test_parquet_bundle_provider_pit_and_failure_cases(tmp_path: Path) -> None:
    bundle = tmp_path / "xetra"
    _write_synthetic_xetra_bundle(bundle)
    provider = ParquetBundleProvider(bundle, convention=XETRA_EQUITY)

    # Point-in-time listing excludes OLD.DE after its delisting date.
    early = provider.get_instruments(asof_date="2024-02-15")
    assert "OLD.DE" in set(early["symbol"])
    late = provider.get_instruments(asof_date="2024-04-30")
    assert "OLD.DE" not in set(late["symbol"])

    # Supported bar read fills derived amount and raw_* columns.
    bars = provider.get_bars(["sap.de"], "2024-01-01", "2024-02-01")
    assert set(bars["symbol"]) == {"SAP.DE"}
    assert {"amount", "raw_open", "raw_close"}.issubset(bars.columns)

    # Market state intentionally omits limit_up / limit_down for no-limit markets.
    state = provider.get_market_state(["SAP.DE"], "2024-01-01", "2024-02-01")
    assert "limit_up" not in state.columns
    assert "limit_down" not in state.columns

    # Strict factor lookup fails loudly on missing columns.
    with pytest.raises(MissingDataError, match="MISSING"):
        provider.get_factors(["MKT", "MISSING"], "2024-01-01", "2024-05-31", strict=True)
    with pytest.raises(ValueError, match="Unsupported bar frequency"):
        provider.get_bars(["SAP.DE"], "2024-01-01", "2024-02-01", freq="5m")
    with pytest.raises(ValueError, match="Unknown universe"):
        provider.get_symbols(universe="sp500")

    # Duplicate (date, symbol) keys rejected.
    dup_dir = tmp_path / "dup"
    dup_dir.mkdir()
    dup_bars = pd.read_parquet(bundle / "bars.parquet").iloc[:2].copy()
    dup_bars = pd.concat([dup_bars, dup_bars.iloc[[0]]], ignore_index=True)
    dup_bars.to_parquet(dup_dir / "bars.parquet", index=False)
    with pytest.raises(ValueError, match="Duplicate"):
        ParquetBundleProvider(dup_dir).get_symbols()

    # Missing required bar column rejected.
    miss_dir = tmp_path / "miss"
    miss_dir.mkdir()
    bad_bars = pd.read_parquet(bundle / "bars.parquet").drop(columns=["volume"])
    bad_bars.to_parquet(miss_dir / "bars.parquet", index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        ParquetBundleProvider(miss_dir).get_symbols()


def test_end_to_end_xetra_bundle_backtest_and_default_validation(tmp_path: Path) -> None:
    bundle = tmp_path / "xetra_e2e"
    _write_synthetic_xetra_bundle(bundle, include_delisting=True)
    engine = create_parquet_bundle_engine(
        "test.xetra",
        bundle,
        convention=XETRA_EQUITY,
        cache_dir=tmp_path / "cache",
    )

    strategy_source = f'''"""Minimal Xetra no-limit Strategy SDK v1 backtest test."""
from alphalab.sdk.v1 import (
    ExecutionPolicy,
    Monthly,
    PortfolioDecision,
    SignalResult,
    UniverseResult,
    execution,
    execution_data_fill,
    factor,
    portfolio,
    signal,
    universe,
)

SDK_VERSION = 1
DATA_REQUIREMENTS = {{
    "bars": ["open", "high", "low", "close", "volume", "amount"],
    "instruments": ["asset_type"],
}}

@universe(id="xetra_universe", label="Xetra CS universe")
def xetra_universe(context):
    inst = context.instruments()
    syms = set(inst["symbol"].astype(str).str.upper()) if not inst.empty else set()
    return UniverseResult(symbols=[s for s in context.universe if s in syms])

@factor(id="mom_5d", label="5d momentum")
def mom_5d(context, *, window: int = 5):
    close = context.history("close", window=window + 1)
    if len(close.index) < window + 1:
        return close.mean(axis=0) * float("nan")
    return close.iloc[-1] / close.iloc[0] - 1.0

@signal(id="monthly_top", label="Top 2 monthly", schedule=Monthly.last_trading_day(at="close"))
def monthly_top(context, state, *, top_n: int = 2):
    scores = context.combine_factors(weights={{"mom_5d": 1.0}}, normalization="raw").dropna()
    return SignalResult(selected=list(scores.nlargest(top_n).index), scores=scores, state=state)

@portfolio(id="ew", label="Equal weight")
def ew(context, signal, state):
    selected = list(signal.selected)
    w = 1.0 / len(selected) if selected else 0.0
    return PortfolioDecision(target_weights={{s: w for s in selected}}, state=state)

{NO_LIMIT_EXECUTION_DATA_FILL_SOURCE}

@execution(id="xetra_exec", label="Xetra execution")
def xetra_exec(context, decision):
    return ExecutionPolicy(
        activation="next_session_open",
        commission_rate=0.001,
        slippage_rate=0.0,
        max_participation_rate=0.25,
    )
'''

    repo = StrategyRepository(tmp_path / "strategy.db")
    try:
        project = repo.create_project("xetra-smoke", name="Xetra Smoke", source=strategy_source)
        result = run_strategy_backtest(
            repo,
            project["id"],
            "2024-01-15",
            "2024-05-03",
            engine,
        )
    finally:
        repo.close()

    assert not result.returns.empty
    exec_summary = result.diagnostics.get("execution_summary") or {}
    assert exec_summary.get("successful_trade_count", 0) > 0
    assert exec_summary.get("limit_up_rejection_count", 0) == 0
    assert exec_summary.get("limit_down_rejection_count", 0) == 0

    factors = engine.get_factors(
        ["MKT", "SMB", "HML", "RMW", "CMA", "rf"],
        "2024-01-01",
        "2024-05-31",
        freq="1M",
        strict=False,
    )
    val_outputs = execute_validation(
        DEFAULT_VALIDATION_SOURCE,
        returns=result.returns,
        benchmark_returns=pd.Series(0.0, index=result.returns.index, dtype=float),
        weights=result.weights,
        factor_returns=factors,
        executions=list(result.executions),
        settings={"execution": {"cost_bps": 10.0}},
        diagnostics=result.diagnostics,
        timeout_seconds=20,
    )
    assert "alpha_beta" in val_outputs
    assert "performance" in val_outputs
