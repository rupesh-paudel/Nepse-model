"""Corporate Actions & Quarterly Fundamentals Ingestors for NEPSE."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from data_pipeline.corporate_actions import parse_right_ratio
from data_pipeline.ingestors.base import BaseIngestor, IngestionResult


class CorporateActionIngestor(BaseIngestor):
    """Ingests ``data/raw/corporate_actions.csv`` containing book-closure events.

    Expected CSV schema:
        ``Symbol, Book_Closure_Date, Bonus_Pct, Right_Pct, Right_Ratio,
          Cash_Dividend_Pct, EPS, PE_Ratio, Book_Value``
    """

    stage_name = "corporate_actions"
    REQUIRED_COLUMNS: tuple[str, ...] = (
        "Symbol",
        "Book_Closure_Date",
        "Bonus_Pct",
        "Right_Pct",
        "Right_Ratio",
        "Cash_Dividend_Pct",
        "EPS",
        "PE_Ratio",
        "Book_Value",
    )

    def load_raw(self, source_path: Path) -> pd.DataFrame:
        if not source_path.exists():
            raise FileNotFoundError(f"Corporate actions CSV not found: {source_path}")
        return pd.read_csv(source_path)

    def validate_and_clean(self, raw_df: pd.DataFrame) -> IngestionResult:
        missing = [c for c in self.REQUIRED_COLUMNS if c not in raw_df.columns]
        if missing:
            raise ValueError(f"Corporate actions CSV missing required columns: {missing}")

        df = raw_df[list(self.REQUIRED_COLUMNS)].copy()
        initial_rows = len(df)
        warnings: list[str] = []

        df["Symbol"] = df["Symbol"].astype(str).str.strip().str.upper()
        df["Book_Closure_Date"] = pd.to_datetime(
            df["Book_Closure_Date"], errors="coerce"
        ).dt.normalize()
        df["Right_Ratio"] = df["Right_Ratio"].fillna("0:0").astype(str).str.strip()

        for col in ("Bonus_Pct", "Right_Pct", "Cash_Dividend_Pct"):
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        for col in ("EPS", "PE_Ratio", "Book_Value"):
            df[col] = pd.to_numeric(df[col], errors="coerce")

        # Backfill Right_Pct from Right_Ratio when Right_Pct is 0
        for idx, row in df.iterrows():
            if row["Right_Pct"] == 0.0 and row["Right_Ratio"] not in {"", "0:0", "-"}:
                try:
                    inferred = parse_right_ratio(row["Right_Ratio"]) * 100.0
                    df.at[idx, "Right_Pct"] = inferred
                except ValueError as exc:
                    warnings.append(f"Row {idx}: {exc}")

        valid_mask = (
            (df["Symbol"] != "")
            & df["Book_Closure_Date"].notna()
            & (df["Bonus_Pct"] >= 0.0)
            & (df["Right_Pct"] >= 0.0)
            & (df["Cash_Dividend_Pct"] >= 0.0)
        )

        clean_df = (
            df.loc[valid_mask]
            .drop_duplicates(subset=["Symbol", "Book_Closure_Date"], keep="last")
            .sort_values(["Symbol", "Book_Closure_Date"])
            .reset_index(drop=True)
        )

        return IngestionResult(
            stage=self.stage_name,
            data=clean_df,
            rows_ingested=len(clean_df),
            rows_rejected=initial_rows - len(clean_df),
            warnings=warnings,
        )


class FundamentalIngestor(BaseIngestor):
    """Ingests quarterly NEPSE company fundamentals including BFI NPL%."""

    stage_name = "fundamentals"
    REQUIRED_COLUMNS: tuple[str, ...] = (
        "Date",
        "Symbol",
        "Sector",
        "EPS",
        "PE_Ratio",
        "Book_Value",
        "Paid_Up_Capital",
        "NPL_Pct",
    )

    def load_raw(self, source_path: Path) -> pd.DataFrame:
        if not source_path.exists():
            raise FileNotFoundError(f"Fundamentals CSV not found: {source_path}")
        return pd.read_csv(source_path)

    def validate_and_clean(self, raw_df: pd.DataFrame) -> IngestionResult:
        missing = [c for c in self.REQUIRED_COLUMNS if c not in raw_df.columns]
        if missing:
            raise ValueError(f"Fundamentals CSV missing required columns: {missing}")

        df = raw_df[list(self.REQUIRED_COLUMNS)].copy()
        initial_rows = len(df)

        df["Date"] = pd.to_datetime(df["Date"], errors="coerce").dt.normalize()
        df["Symbol"] = df["Symbol"].astype(str).str.strip().str.upper()
        df["Sector"] = df["Sector"].astype(str).str.strip().str.upper()

        for col in ("EPS", "PE_Ratio", "Book_Value", "Paid_Up_Capital", "NPL_Pct"):
            df[col] = pd.to_numeric(df[col], errors="coerce")

        valid_mask = (
            df["Date"].notna()
            & (df["Symbol"] != "")
            & df[["EPS", "PE_Ratio", "Book_Value", "Paid_Up_Capital"]].notna().all(axis=1)
            & (df["Paid_Up_Capital"] > 0.0)
            & (df["NPL_Pct"].isna() | df["NPL_Pct"].between(0.0, 100.0))
        )

        clean_df = (
            df.loc[valid_mask]
            .drop_duplicates(subset=["Symbol", "Date"], keep="last")
            .sort_values(["Symbol", "Date"])
            .reset_index(drop=True)
        )

        return IngestionResult(
            stage=self.stage_name,
            data=clean_df,
            rows_ingested=len(clean_df),
            rows_rejected=initial_rows - len(clean_df),
        )
