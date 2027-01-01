"""Point-in-time multi-market Parquet bundle and Kenneth French factor provider.

This adapter is intentionally vendor-neutral and conforms to AlphaLab's existing
``MarketDataProvider``, ``InstrumentProvider``, ``FactorProvider``, and
``ResearchDataProvider`` protocols without modifying the core event engine.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, TextIO

import numpy as np
import pandas as pd

from alphalab.dataio.errors import MissingDataError

_VALID_SETTLEMENTS = frozenset({"T+0", "T+1", "T+2"})
_REQUIRED_BAR_COLUMNS = ("date", "symbol", "open", "high", "low", "close", "volume")
_SUPPORTED_BAR_FREQS = frozenset({"1d", "D", "1w", "W", "1M", "M", "ME"})
_MONTH_ROW_RE = re.compile(r"^\s*(\d{6})\s*(?:,|;|\s)")
_KF_COLUMN_MAP = {
    "MKT-RF": "MKT",
    "MKTRF": "MKT",
    "MKT": "MKT",
    "SMB": "SMB",
    "HML": "HML",
    "RMW": "RMW",
    "CMA": "CMA",
    "MOM": "MOM",
    "WML": "MOM",
    "UMD": "MOM",
    "RF": "rf",
}
_KF_MISSING_SENTINELS = (-99.99, -999.0, -999.99)

# Canonical Strategy SDK v1 @execution_data_fill snippet for markets without
# exchange-enforced daily price limits (e.g., Xetra / European equities).
# AlphaLab's engine accepts paired limit_up == limit_down == 0 only when emitted
# by a validated @execution_data_fill function (provider-side zeros are treated
# as missing).
NO_LIMIT_EXECUTION_DATA_FILL_SOURCE = '''@execution_data_fill(
    id="fill_no_price_limits",
    label="Mark known no-price-limit sessions",
)
def fill_no_price_limits(context, rows):
    """Fill missing suspension and no-limit markers for Xetra-style markets."""
    filled = rows.copy()
    if filled.empty:
        return filled
    if "is_suspended" in filled:
        filled.loc[filled["is_suspended"].isna(), "is_suspended"] = False
    if "limit_up" in filled and "limit_down" in filled:
        both_missing = filled["limit_up"].isna() & filled["limit_down"].isna()
        filled.loc[both_missing, ["limit_up", "limit_down"]] = 0.0
    return filled
'''


@dataclass(frozen=True)
class MarketConvention:
    """Explicit market microstructure metadata for cross-market research."""

    name: str
    currency: str
    lot_size: int = 1
    settlement: str = "T+0"
    has_price_limits: bool = False
    default_cost_bps: float = 10.0

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("convention.name must not be empty")
        if not self.currency.strip():
            raise ValueError("convention.currency must not be empty")
        if self.lot_size < 1:
            raise ValueError("convention.lot_size must be >= 1")
        if self.settlement not in _VALID_SETTLEMENTS:
            raise ValueError(
                f"convention.settlement must be one of {sorted(_VALID_SETTLEMENTS)}"
            )
        if not np.isfinite(self.default_cost_bps) or self.default_cost_bps < 0:
            raise ValueError("convention.default_cost_bps must be non-negative and finite")


XETRA_EQUITY = MarketConvention(
    name="xetra_equity",
    currency="EUR",
    lot_size=1,
    settlement="T+0",
    has_price_limits=False,
    default_cost_bps=10.0,
)

CN_A_SHARE = MarketConvention(
    name="cn_a_share",
    currency="CNY",
    lot_size=100,
    settlement="T+1",
    has_price_limits=True,
    default_cost_bps=15.0,
)


def _normalize_symbols(symbols: Iterable[object]) -> list[str]:
    return [str(symbol).strip().upper() for symbol in symbols if str(symbol).strip()]


def _normalize_kf_column(raw: str) -> str:
    cleaned = re.sub(r"\s+", "", raw).upper()
    return _KF_COLUMN_MAP.get(cleaned, raw.strip())


def parse_kenneth_french_csv(
    source: str | Path | TextIO,
    *,
    scale_percent: bool = True,
) -> pd.DataFrame:
    """Parse the monthly table from a standard Kenneth French CSV file.

    Skips prose preamble lines, extracts the first contiguous block of
    ``YYYYMM`` monthly rows, stops cleanly before annual tables or footnotes,
    replaces ``-99.99`` / ``-999`` sentinels with ``NaN``, normalizes factor
    column names (``MKT``, ``SMB``, ``HML``, ``RMW``, ``CMA``, ``MOM``, ``rf``),
    and returns a sorted month-end ``DatetimeIndex`` DataFrame in decimals when
    ``scale_percent=True``.
    """
    if isinstance(source, (str, Path)):
        text = Path(source).read_text(encoding="utf-8-sig", errors="replace")
        lines = text.splitlines()
    elif isinstance(source, io.TextIOBase) or hasattr(source, "read"):
        lines = source.read().splitlines()
    else:
        raise TypeError("source must be a file path or text stream")

    if not lines:
        raise ValueError("Kenneth French CSV is empty")

    header_idx: int | None = None
    data_start: int | None = None
    for idx, line in enumerate(lines):
        if _MONTH_ROW_RE.match(line):
            data_start = idx
            # Nearest non-empty preceding line is the CSV column header.
            for probe in range(idx - 1, -1, -1):
                if lines[probe].strip():
                    header_idx = probe
                    break
            break

    if data_start is None or header_idx is None:
        raise ValueError("No monthly YYYYMM data section found in Kenneth French CSV")

    raw_header = [cell.strip() for cell in lines[header_idx].split(",")]
    if len(raw_header) < 2:
        raise ValueError("Kenneth French CSV header must contain at least one factor column")
    factor_headers = [_normalize_kf_column(name) for name in raw_header[1:]]
    if any(not name for name in factor_headers):
        raise ValueError("Kenneth French CSV contains an empty factor column name")

    rows: list[tuple[pd.Timestamp, list[float]]] = []
    expected_ncols = len(factor_headers)
    for line in lines[data_start:]:
        stripped = line.strip()
        if not stripped:
            if rows:
                break
            continue
        match = _MONTH_ROW_RE.match(stripped)
        if not match:
            break
        parts = [cell.strip() for cell in stripped.split(",")]
        ym_str = parts[0]
        if len(parts) - 1 != expected_ncols:
            raise ValueError(
                f"Malformed Kenneth French row for {ym_str}: expected {expected_ncols} values, "
                f"got {len(parts) - 1}"
            )
        month = int(ym_str[4:6])
        if not 1 <= month <= 12:
            raise ValueError(f"Invalid YYYYMM period in Kenneth French CSV: {ym_str}")
        try:
            values = [float(item) for item in parts[1:]]
        except ValueError as exc:
            raise ValueError(f"Non-numeric value in Kenneth French row {ym_str}") from exc
        ts = pd.Period(f"{ym_str[:4]}-{ym_str[4:6]}", freq="M").to_timestamp("M")
        rows.append((ts, values))

    if not rows:
        raise ValueError("No valid monthly rows parsed from Kenneth French CSV")

    index = pd.DatetimeIndex([item[0] for item in rows], name="date")
    if index.has_duplicates:
        dupes = sorted(index[index.duplicated()].strftime("%Y-%m-%d").unique().tolist())
        raise ValueError(f"Duplicate monthly dates in Kenneth French CSV: {dupes}")

    frame = pd.DataFrame([item[1] for item in rows], index=index, columns=factor_headers)
    for sentinel in _KF_MISSING_SENTINELS:
        frame = frame.where(~np.isclose(frame, sentinel, atol=1e-9), np.nan)
    if scale_percent:
        frame = frame / 100.0
    return frame.sort_index()


def load_kenneth_french_factors(
    *csv_paths: str | Path,
    scale_percent: bool = True,
) -> pd.DataFrame:
    """Parse and outer-join one or more Kenneth French monthly factor CSV files."""
    if not csv_paths:
        raise ValueError("At least one Kenneth French CSV path is required")
    merged: pd.DataFrame | None = None
    for path in csv_paths:
        part = parse_kenneth_french_csv(path, scale_percent=scale_percent)
        if merged is None:
            merged = part
            continue
        new_cols = [col for col in part.columns if col not in merged.columns]
        if new_cols:
            merged = merged.join(part[new_cols], how="outer")
    assert merged is not None
    return merged.sort_index()


class ParquetBundleProvider:
    """Vendor-neutral point-in-time provider backed by a local bundle directory.

    Expected optional files under ``bundle_dir``:
    - ``bars.parquet`` (required for market reads): ``date, symbol, open, high, low, close, volume``
      (plus optional ``amount, raw_open, raw_high, raw_low, raw_close``).
    - ``instruments.parquet``: ``symbol`` plus optional ``snapshot_date, listed_date, de_listed_date, asset_type``.
    - ``factors.parquet`` (or ``.csv`` Kenneth French table): DatetimeIndex x factor columns.
    - ``market_state.parquet``: ``date, symbol, paused, is_suspended, is_st``.
    - ``daily_factors.parquet``: ``date, symbol, field, value``.
    - ``index_components.parquet``: ``date, index_symbol, symbol``.
    """

    def __init__(
        self,
        bundle_dir: str | Path,
        *,
        convention: MarketConvention = XETRA_EQUITY,
        bars_file: str = "bars.parquet",
        instruments_file: str = "instruments.parquet",
        factors_file: str = "factors.parquet",
        market_state_file: str = "market_state.parquet",
        daily_factors_file: str = "daily_factors.parquet",
        index_components_file: str = "index_components.parquet",
    ) -> None:
        self.bundle_dir = Path(bundle_dir)
        self.convention = convention
        self.bars_path = self.bundle_dir / bars_file
        self.instruments_path = self.bundle_dir / instruments_file
        self.factors_path = self.bundle_dir / factors_file
        self.market_state_path = self.bundle_dir / market_state_file
        self.daily_factors_path = self.bundle_dir / daily_factors_file
        self.index_components_path = self.bundle_dir / index_components_file
        self._bars_cache: pd.DataFrame | None = None
        self._instruments_cache: pd.DataFrame | None = None
        self._factors_cache: pd.DataFrame | None = None
        self._state_cache: pd.DataFrame | None = None
        self._daily_factors_cache: pd.DataFrame | None = None
        self._index_components_cache: pd.DataFrame | None = None

    def _load_bars(self) -> pd.DataFrame:
        if self._bars_cache is not None:
            return self._bars_cache
        if not self.bars_path.exists():
            raise MissingDataError(f"Bars file not found: {self.bars_path}")
        frame = pd.read_parquet(self.bars_path).copy()
        missing = sorted(set(_REQUIRED_BAR_COLUMNS) - set(frame.columns))
        if missing:
            raise ValueError(f"Bars file {self.bars_path} is missing required columns: {missing}")
        frame["date"] = pd.to_datetime(frame["date"])
        frame["symbol"] = frame["symbol"].astype(str).str.strip().str.upper()
        if frame.duplicated(["date", "symbol"]).any():
            raise ValueError(f"Duplicate (date, symbol) rows found in {self.bars_path}")
        if "amount" not in frame:
            frame["amount"] = pd.to_numeric(frame["close"], errors="coerce") * pd.to_numeric(
                frame["volume"], errors="coerce"
            )
        for col in ("open", "high", "low", "close"):
            raw_col = f"raw_{col}"
            if raw_col not in frame:
                frame[raw_col] = frame[col]
        self._bars_cache = frame.sort_values(["date", "symbol"]).reset_index(drop=True)
        return self._bars_cache

    def _load_instruments(self) -> pd.DataFrame:
        if self._instruments_cache is not None:
            return self._instruments_cache
        if not self.instruments_path.exists():
            raise MissingDataError(f"Instruments file not found: {self.instruments_path}")
        frame = pd.read_parquet(self.instruments_path).copy()
        if "symbol" not in frame:
            raise ValueError(f"Instruments file {self.instruments_path} must include 'symbol'")
        frame["symbol"] = frame["symbol"].astype(str).str.strip().str.upper()
        for col in ("snapshot_date", "listed_date", "de_listed_date"):
            if col in frame:
                frame[col] = pd.to_datetime(frame[col], errors="coerce")
        if "asset_type" not in frame:
            frame["asset_type"] = "CS"
        else:
            asset = frame["asset_type"].astype("string").str.strip().str.upper()
            frame["asset_type"] = asset.where(asset.notna() & asset.ne(""), "CS")
        self._instruments_cache = frame.dropna(subset=["symbol"]).reset_index(drop=True)
        return self._instruments_cache

    def _load_factors(self) -> pd.DataFrame:
        if self._factors_cache is not None:
            return self._factors_cache
        if not self.factors_path.exists():
            self._factors_cache = pd.DataFrame()
            return self._factors_cache
        if self.factors_path.suffix.lower() == ".csv":
            frame = parse_kenneth_french_csv(self.factors_path)
        else:
            frame = pd.read_parquet(self.factors_path).copy()
            if "date" in frame.columns:
                frame["date"] = pd.to_datetime(frame["date"])
                frame = frame.set_index("date")
            else:
                frame.index = pd.to_datetime(frame.index)
            frame.index.name = "date"
            frame = frame.sort_index()
        if frame.index.has_duplicates:
            raise ValueError(f"Duplicate dates found in factors file: {self.factors_path}")
        self._factors_cache = frame
        return self._factors_cache

    def _load_market_state(self) -> pd.DataFrame:
        if self._state_cache is not None:
            return self._state_cache
        if self.market_state_path.exists():
            frame = pd.read_parquet(self.market_state_path).copy()
            if not {"date", "symbol"}.issubset(frame.columns):
                raise ValueError(
                    f"Market state file {self.market_state_path} must include date and symbol"
                )
            frame["date"] = pd.to_datetime(frame["date"])
            frame["symbol"] = frame["symbol"].astype(str).str.strip().str.upper()
            if frame.duplicated(["date", "symbol"]).any():
                raise ValueError(
                    f"Duplicate (date, symbol) rows found in {self.market_state_path}"
                )
            self._state_cache = frame.sort_values(["date", "symbol"]).reset_index(drop=True)
            return self._state_cache

        bars = self._load_bars()[["date", "symbol"]].copy()
        bars["paused"] = False
        bars["is_suspended"] = False
        bars["is_st"] = False
        # Intentionally omit limit_up / limit_down when has_price_limits=False:
        # AlphaLab's engine treats provider-side zeros as missing and accepts
        # paired (0, 0) no-limit markers only from @execution_data_fill.
        self._state_cache = bars
        return self._state_cache

    def _load_optional_table(
        self,
        path: Path,
        cache_attr: str,
        empty_columns: list[str],
    ) -> pd.DataFrame:
        cached = getattr(self, cache_attr)
        if cached is not None:
            return cached
        if not path.exists():
            empty = pd.DataFrame(columns=empty_columns)
            setattr(self, cache_attr, empty)
            return empty
        frame = pd.read_parquet(path).copy()
        if "date" in frame.columns:
            frame["date"] = pd.to_datetime(frame["date"])
        if "symbol" in frame.columns:
            frame["symbol"] = frame["symbol"].astype(str).str.strip().str.upper()
        setattr(self, cache_attr, frame)
        return frame

    @staticmethod
    def _resample_bars(frame: pd.DataFrame, rule: str | pd.DateOffset) -> pd.DataFrame:
        agg = {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
            "amount": "sum",
            "raw_open": "first",
            "raw_high": "max",
            "raw_low": "min",
            "raw_close": "last",
        }
        existing = {col: how for col, how in agg.items() if col in frame.columns}
        return (
            frame.set_index("date")
            .groupby("symbol")
            .resample(rule)
            .agg(existing)
            .reset_index()
        )

    def get_bars(
        self,
        symbols: list[str],
        start: str,
        end: str,
        freq: str = "1d",
        fields: Optional[list[str]] = None,
    ) -> pd.DataFrame:
        if freq not in _SUPPORTED_BAR_FREQS:
            raise ValueError(
                f"Unsupported bar frequency {freq!r}; expected one of {sorted(_SUPPORTED_BAR_FREQS)}"
            )
        df = self._load_bars()
        requested = set(_normalize_symbols(symbols))
        mask = (
            df["symbol"].isin(requested)
            & df["date"].ge(pd.Timestamp(start))
            & df["date"].le(pd.Timestamp(end))
        )
        out = df.loc[mask].copy()
        if fields:
            keep = list(dict.fromkeys(["date", "symbol"] + [f for f in fields if f in out.columns]))
            out = out[keep]
        if not out.empty:
            if freq in {"1w", "W"}:
                out = self._resample_bars(out, "W")
            elif freq in {"1M", "M", "ME"}:
                out = self._resample_bars(out, pd.offsets.MonthEnd())
        return out.sort_values(["date", "symbol"]).reset_index(drop=True)

    def get_symbols(self, universe: str = "all") -> list[str]:
        if universe != "all":
            raise ValueError(f"Unknown universe: {universe!r}")
        df = self._load_bars()
        return sorted(df["symbol"].dropna().astype(str).str.upper().unique().tolist())

    def get_instruments(self, asof_date: Optional[str] = None) -> pd.DataFrame:
        frame = self._load_instruments()
        if frame.empty:
            return frame.copy()
        selected = frame.copy()
        if asof_date is not None:
            cutoff = pd.Timestamp(asof_date)
            if "snapshot_date" in selected and selected["snapshot_date"].notna().any():
                snapshots = selected["snapshot_date"].dropna()
                eligible = snapshots.loc[snapshots.le(cutoff)]
                if not eligible.empty:
                    selected = selected.loc[selected["snapshot_date"].eq(eligible.max())].copy()
                else:
                    selected = selected.iloc[0:0].copy()
            if "listed_date" in selected:
                selected = selected.loc[
                    selected["listed_date"].isna() | selected["listed_date"].le(cutoff)
                ]
            if "de_listed_date" in selected:
                selected = selected.loc[
                    selected["de_listed_date"].isna() | selected["de_listed_date"].gt(cutoff)
                ]
        return selected.drop_duplicates("symbol", keep="last").reset_index(drop=True)

    def get_instrument_master(self) -> pd.DataFrame:
        return self._load_instruments().copy()

    def get_factors(
        self,
        names: list[str],
        start: str,
        end: str,
        freq: str = "1M",
        strict: bool = True,
    ) -> pd.DataFrame:
        if freq not in {"1M", "M", "ME", "1d", "D"}:
            raise ValueError(f"Unsupported factor frequency: {freq!r}")
        df = self._load_factors()
        if df.empty:
            if strict:
                raise MissingDataError(f"Factors file not found or empty: {self.factors_path}")
            return pd.DataFrame(columns=list(names))
        window = df.loc[
            (df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))
        ]
        missing = [name for name in names if name not in window.columns]
        if missing and strict:
            raise MissingDataError(f"Missing factor columns in {self.factors_path}: {missing}")
        present = [name for name in names if name in window.columns]
        return window[present].copy()

    def get_risk_free_rate(self, start: str, end: str, freq: str = "1M") -> pd.Series:
        df = self._load_factors()
        if df.empty or "rf" not in df.columns:
            return pd.Series(dtype=float, name="rf")
        window = df.loc[
            (df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end)),
            "rf",
        ]
        return window.copy()

    def get_market_state(
        self,
        symbols: list[str],
        start: str,
        end: str,
        fields: Optional[list[str]] = None,
    ) -> pd.DataFrame:
        state = self._load_market_state()
        requested = set(_normalize_symbols(symbols))
        mask = (
            state["symbol"].isin(requested)
            & state["date"].ge(pd.Timestamp(start))
            & state["date"].le(pd.Timestamp(end))
        )
        out = state.loc[mask].copy()
        if fields:
            keep = list(dict.fromkeys(["date", "symbol"] + [f for f in fields if f in out.columns]))
            out = out[keep]
        return out.sort_values(["date", "symbol"]).reset_index(drop=True)

    def get_daily_factors(
        self,
        symbols: list[str],
        fields: list[str],
        start: str,
        end: str,
    ) -> pd.DataFrame:
        frame = self._load_optional_table(
            self.daily_factors_path,
            "_daily_factors_cache",
            ["date", "symbol", "field", "value"],
        )
        if frame.empty:
            return frame.copy()
        requested = set(_normalize_symbols(symbols))
        field_set = set(fields)
        mask = (
            frame["symbol"].isin(requested)
            & frame["field"].isin(field_set)
            & frame["date"].ge(pd.Timestamp(start))
            & frame["date"].le(pd.Timestamp(end))
        )
        return frame.loc[mask].sort_values(["date", "symbol", "field"]).reset_index(drop=True)

    def get_index_components(
        self,
        index_symbols: list[str],
        start: str,
        end: str,
    ) -> pd.DataFrame:
        frame = self._load_optional_table(
            self.index_components_path,
            "_index_components_cache",
            ["date", "index_symbol", "symbol"],
        )
        if frame.empty:
            return frame.copy()
        idx_set = set(_normalize_symbols(index_symbols))
        mask = (
            frame["index_symbol"].astype(str).str.upper().isin(idx_set)
            & frame["date"].ge(pd.Timestamp(start))
            & frame["date"].le(pd.Timestamp(end))
        )
        return frame.loc[mask].sort_values(["date", "index_symbol", "symbol"]).reset_index(drop=True)


def create_parquet_bundle_engine(
    source_id: str,
    bundle_dir: str | Path,
    *,
    convention: MarketConvention = XETRA_EQUITY,
    cache_dir: str | Path | None = None,
    **provider_kwargs,
):
    """Register a ``ParquetBundleProvider`` through ``alphalab.data_sdk.v1``."""
    from alphalab.data_sdk.v1 import DataCache, data_source

    provider = ParquetBundleProvider(bundle_dir, convention=convention, **provider_kwargs)
    source = data_source(
        source_id,
        market=provider,
        instruments=provider,
        factors=provider,
        research=provider,
    )
    cache = DataCache(Path(cache_dir)) if cache_dir is not None else None
    return source.create_engine(cache=cache)


__all__ = [
    "CN_A_SHARE",
    "MarketConvention",
    "NO_LIMIT_EXECUTION_DATA_FILL_SOURCE",
    "ParquetBundleProvider",
    "XETRA_EQUITY",
    "create_parquet_bundle_engine",
    "load_kenneth_french_factors",
    "parse_kenneth_french_csv",
]
