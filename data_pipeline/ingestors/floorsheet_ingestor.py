"""Daily Floorsheet Ingestor & Broker Flow Pre-Aggregator for NEPSE."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from config.nepse_rules import vectorized_is_trading_weekday
from data_pipeline.ingestors.base import BaseIngestor, IngestionResult


class FloorsheetIngestor(BaseIngestor):
    """Ingests NEPSE contract-level floorsheet CSVs and computes daily broker ledgers.

    Expected CSV schema:
        ``Contract_No, Date, Symbol, Buyer_Broker, Seller_Broker, Quantity, Rate, Amount``
    """

    stage_name = "floorsheet"
    REQUIRED_COLUMNS: tuple[str, ...] = (
        "Contract_No",
        "Date",
        "Symbol",
        "Buyer_Broker",
        "Seller_Broker",
        "Quantity",
        "Rate",
        "Amount",
    )

    def __init__(
        self,
        min_broker_id: int = 1,
        max_broker_id: int = 120,
        strict_trading_days: bool = True,
    ) -> None:
        self.min_broker_id = min_broker_id
        self.max_broker_id = max_broker_id
        self.strict_trading_days = strict_trading_days

    def load_raw(self, source_path: Path) -> pd.DataFrame:
        """Load one CSV file or concatenate all CSVs inside ``data/raw/floorsheet/``."""
        if not source_path.exists():
            raise FileNotFoundError(f"Floorsheet source path not found: {source_path}")

        csv_files = (
            sorted(source_path.glob("*.csv"))
            if source_path.is_dir()
            else [source_path]
        )
        if not csv_files:
            raise FileNotFoundError(f"No floorsheet CSV files found in {source_path}")

        frames = [pd.read_csv(path, dtype={"Contract_No": str}) for path in csv_files]
        return pd.concat(frames, ignore_index=True)

    def validate_and_clean(self, raw_df: pd.DataFrame) -> IngestionResult:
        """Validate NEPSE broker IDs (1–90), contract amounts, and unique Contract_No."""
        missing = [c for c in self.REQUIRED_COLUMNS if c not in raw_df.columns]
        if missing:
            raise ValueError(f"Floorsheet dataset missing required columns: {missing}")

        df = raw_df[list(self.REQUIRED_COLUMNS)].copy()
        initial_rows = len(df)
        warnings: list[str] = []

        df["Contract_No"] = df["Contract_No"].astype(str).str.strip()
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce").dt.normalize()
        df["Symbol"] = df["Symbol"].astype(str).str.strip().str.upper()

        for col in ("Buyer_Broker", "Seller_Broker", "Quantity"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        for col in ("Rate", "Amount"):
            df[col] = pd.to_numeric(df[col], errors="coerce")

        expected_amount = df["Quantity"] * df["Rate"]
        amount_tol = np.maximum(1.0, expected_amount * 0.005)

        valid_mask = (
            (df["Contract_No"] != "")
            & df["Date"].notna()
            & (df["Symbol"] != "")
            & df["Buyer_Broker"].between(self.min_broker_id, self.max_broker_id)
            & df["Seller_Broker"].between(self.min_broker_id, self.max_broker_id)
            & (df["Quantity"] > 0)
            & (df["Rate"] > 0.0)
            & (df["Amount"] > 0.0)
            & ((df["Amount"] - expected_amount).abs() <= amount_tol)
        )

        if self.strict_trading_days:
            weekday_ok = vectorized_is_trading_weekday(df["Date"])
            valid_mask &= weekday_ok

        clean_df = df.loc[valid_mask].copy()
        clean_df["Buyer_Broker"] = clean_df["Buyer_Broker"].astype(np.int32)
        clean_df["Seller_Broker"] = clean_df["Seller_Broker"].astype(np.int32)
        clean_df["Quantity"] = clean_df["Quantity"].astype(np.int64)
        clean_df["Rate"] = clean_df["Rate"].astype(np.float64)
        clean_df["Amount"] = clean_df["Amount"].astype(np.float64)

        before_dedup = len(clean_df)
        clean_df = (
            clean_df.drop_duplicates(subset=["Contract_No"], keep="last")
            .sort_values(["Date", "Symbol", "Contract_No"])
            .reset_index(drop=True)
        )
        if before_dedup != len(clean_df):
            warnings.append(
                f"Deduplicated {before_dedup - len(clean_df)} duplicate Contract_No rows."
            )

        return IngestionResult(
            stage=self.stage_name,
            data=clean_df,
            rows_ingested=len(clean_df),
            rows_rejected=initial_rows - len(clean_df),
            warnings=warnings,
        )

    @staticmethod
    def aggregate_daily_broker_flows(floorsheet_df: pd.DataFrame) -> pd.DataFrame:
        """Aggregate contract-level floorsheet trades into daily per-broker net flows.

        Produces one row per ``(Date, Symbol, Broker_ID)`` containing:
        ``Buy_Qty``, ``Buy_Amount``, ``Sell_Qty``, ``Sell_Amount``,
        ``Net_Qty``, ``Net_Amount``, ``Buy_Trades``, ``Sell_Trades``.
        """
        buys = (
            floorsheet_df.groupby(["Date", "Symbol", "Buyer_Broker"], as_index=False)
            .agg(
                Buy_Qty=("Quantity", "sum"),
                Buy_Amount=("Amount", "sum"),
                Buy_Trades=("Contract_No", "count"),
            )
            .rename(columns={"Buyer_Broker": "Broker_ID"})
        )
        sells = (
            floorsheet_df.groupby(["Date", "Symbol", "Seller_Broker"], as_index=False)
            .agg(
                Sell_Qty=("Quantity", "sum"),
                Sell_Amount=("Amount", "sum"),
                Sell_Trades=("Contract_No", "count"),
            )
            .rename(columns={"Seller_Broker": "Broker_ID"})
        )

        merged = pd.merge(
            buys,
            sells,
            on=["Date", "Symbol", "Broker_ID"],
            how="outer",
        )
        fill_zero_cols = [
            "Buy_Qty",
            "Buy_Amount",
            "Buy_Trades",
            "Sell_Qty",
            "Sell_Amount",
            "Sell_Trades",
        ]
        for col in fill_zero_cols:
            merged[col] = merged[col].fillna(0.0)

        merged["Broker_ID"] = merged["Broker_ID"].astype(np.int32)
        merged["Buy_Qty"] = merged["Buy_Qty"].astype(np.int64)
        merged["Sell_Qty"] = merged["Sell_Qty"].astype(np.int64)
        merged["Buy_Trades"] = merged["Buy_Trades"].astype(np.int32)
        merged["Sell_Trades"] = merged["Sell_Trades"].astype(np.int32)
        merged["Net_Qty"] = merged["Buy_Qty"] - merged["Sell_Qty"]
        merged["Net_Amount"] = np.round(merged["Buy_Amount"] - merged["Sell_Amount"], 2)

        return merged.sort_values(["Date", "Symbol", "Broker_ID"]).reset_index(drop=True)
