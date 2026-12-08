"""Daily OHLCV & Sector Sub-Index Ingestor for NEPSE."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from config.nepse_constants import NepseSector
from config.nepse_rules import (
    vectorized_is_trading_weekday,
    vectorized_stock_circuit_limit_pct,
)
from data_pipeline.ingestors.base import BaseIngestor, IngestionResult

INDEX_SYMBOLS: frozenset[str] = frozenset(sector.value for sector in NepseSector)


class OHLCVIngestor(BaseIngestor):
    """Ingests and validates NEPSE daily OHLCV and sector sub-index CSV files.

    Expected CSV schema (matches standard NEPSE exports):
        ``Date, Symbol, Sector, Open, High, Low, Close, Volume, Turnover, Diff_Pct``
    """

    stage_name = "ohlcv"
    REQUIRED_COLUMNS: tuple[str, ...] = (
        "Date",
        "Symbol",
        "Sector",
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
        "Turnover",
        "Diff_Pct",
    )

    def __init__(self, strict_trading_days: bool = True) -> None:
        self.strict_trading_days = strict_trading_days

    def load_raw(self, source_path: Path) -> pd.DataFrame:
        """Load one CSV file or concatenate all CSVs inside ``data/raw/ohlcv/``."""
        if not source_path.exists():
            raise FileNotFoundError(f"OHLCV source path not found: {source_path}")

        csv_files = (
            sorted(source_path.glob("*.csv"))
            if source_path.is_dir()
            else [source_path]
        )
        if not csv_files:
            raise FileNotFoundError(f"No OHLCV CSV files found in {source_path}")

        frames = [pd.read_csv(path) for path in csv_files]
        return pd.concat(frames, ignore_index=True)

    def validate_and_clean(self, raw_df: pd.DataFrame) -> IngestionResult:
        """Validate OHLC envelopes, NEPSE ±10% circuit bands, and Sunday–Thursday calendar."""
        missing = [c for c in self.REQUIRED_COLUMNS if c not in raw_df.columns]
        if missing:
            raise ValueError(f"OHLCV dataset missing required columns: {missing}")

        df = raw_df[list(self.REQUIRED_COLUMNS)].copy()
        initial_rows = len(df)
        warnings: list[str] = []

        df["Date"] = pd.to_datetime(df["Date"], errors="coerce").dt.normalize()
        df["Symbol"] = df["Symbol"].astype(str).str.strip().str.upper()
        df["Sector"] = df["Sector"].astype(str).str.strip().str.upper()

        numeric_cols = ("Open", "High", "Low", "Close", "Volume", "Turnover", "Diff_Pct")
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        limit_pct = vectorized_stock_circuit_limit_pct(df["Date"])
        tol = 1e-4

        valid_mask = (
            df["Date"].notna()
            & (df["Symbol"] != "")
            & (df["Sector"] != "")
            & df[list(numeric_cols)].notna().all(axis=1)
            & (df["Open"] > 0.0)
            & (df["High"] > 0.0)
            & (df["Low"] > 0.0)
            & (df["Close"] > 0.0)
            & (df["Volume"] >= 0.0)
            & (df["Turnover"] >= 0.0)
            & (df["High"] >= np.maximum(df["Open"], df["Close"]) - tol)
            & (df["Low"] <= np.minimum(df["Open"], df["Close"]) + tol)
            & (df["High"] >= df["Low"] - tol)
            & (df["Diff_Pct"].to_numpy(dtype=np.float64) >= -limit_pct - tol)
            & (df["Diff_Pct"].to_numpy(dtype=np.float64) <= limit_pct + tol)
        )

        if self.strict_trading_days:
            weekday_ok = vectorized_is_trading_weekday(df["Date"])
            weekend_count = int((~weekday_ok & df["Date"].notna()).sum())
            if weekend_count > 0:
                warnings.append(
                    f"Rejected {weekend_count} rows falling on NEPSE non-trading weekends."
                )
            valid_mask &= weekday_ok

        clean_df = df.loc[valid_mask].copy()

        # Clamp floating-point boundary jitter to active regime circuit limit (±10% or ±15%)
        clean_limits = vectorized_stock_circuit_limit_pct(clean_df["Date"])
        clean_df["Diff_Pct"] = np.clip(
            clean_df["Diff_Pct"].to_numpy(dtype=np.float64),
            -clean_limits,
            clean_limits,
        )

        # Deduplicate by (Date, Symbol) keeping latest record
        before_dedup = len(clean_df)
        clean_df = (
            clean_df.drop_duplicates(subset=["Date", "Symbol"], keep="last")
            .sort_values(["Symbol", "Date"])
            .reset_index(drop=True)
        )
        dedup_dropped = before_dedup - len(clean_df)
        if dedup_dropped > 0:
            warnings.append(f"Deduplicated {dedup_dropped} duplicate (Date, Symbol) rows.")

        clean_df["Is_Index"] = clean_df["Symbol"].isin(INDEX_SYMBOLS)

        return IngestionResult(
            stage=self.stage_name,
            data=clean_df,
            rows_ingested=len(clean_df),
            rows_rejected=initial_rows - len(clean_df),
            warnings=warnings,
        )

    @staticmethod
    def split_equities_and_indices(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Separate equity scrips from NEPSE / Sector Sub-Index series."""
        is_index = df["Symbol"].isin(INDEX_SYMBOLS)
        equities = df.loc[~is_index].drop(columns=["Is_Index"], errors="ignore").reset_index(drop=True)
        indices = df.loc[is_index].drop(columns=["Is_Index"], errors="ignore").reset_index(drop=True)
        return equities, indices
