"""Nepal Rastra Bank (NRB) Monetary Policy & Banking Liquidity Ingestor."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from data_pipeline.ingestors.base import BaseIngestor, IngestionResult


class NRBMacroIngestor(BaseIngestor):
    """Ingests NRB monetary policy metrics impacting NEPSE BFI & Hydro valuations.

    Expected CSV schema:
        ``Date, Interbank_Rate, CD_Ratio, Base_Rate, WA_Deposit_Rate, WA_Lending_Rate``
    """

    stage_name = "nrb_macro"
    REQUIRED_COLUMNS: tuple[str, ...] = (
        "Date",
        "Interbank_Rate",
        "CD_Ratio",
        "Base_Rate",
        "WA_Deposit_Rate",
        "WA_Lending_Rate",
    )

    def load_raw(self, source_path: Path) -> pd.DataFrame:
        if not source_path.exists():
            raise FileNotFoundError(f"NRB macro CSV not found: {source_path}")
        return pd.read_csv(source_path)

    def validate_and_clean(self, raw_df: pd.DataFrame) -> IngestionResult:
        missing = [c for c in self.REQUIRED_COLUMNS if c not in raw_df.columns]
        if missing:
            raise ValueError(f"NRB macro CSV missing required columns: {missing}")

        df = raw_df[list(self.REQUIRED_COLUMNS)].copy()
        initial_rows = len(df)

        df["Date"] = pd.to_datetime(df["Date"], errors="coerce").dt.normalize()
        numeric_cols = (
            "Interbank_Rate",
            "CD_Ratio",
            "Base_Rate",
            "WA_Deposit_Rate",
            "WA_Lending_Rate",
        )
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        valid_mask = (
            df["Date"].notna()
            & df[list(numeric_cols)].notna().all(axis=1)
            & df["Interbank_Rate"].between(0.0, 30.0)
            & df["CD_Ratio"].between(40.0, 110.0)
            & df["Base_Rate"].between(1.0, 25.0)
            & df["WA_Deposit_Rate"].between(0.5, 20.0)
            & df["WA_Lending_Rate"].between(2.0, 25.0)
        )

        clean_df = (
            df.loc[valid_mask]
            .drop_duplicates(subset=["Date"], keep="last")
            .sort_values("Date")
            .reset_index(drop=True)
        )

        return IngestionResult(
            stage=self.stage_name,
            data=clean_df,
            rows_ingested=len(clean_df),
            rows_rejected=initial_rows - len(clean_df),
        )
