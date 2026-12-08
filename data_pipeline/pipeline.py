"""End-to-end Phase 1 NEPSE Ingestion, Adjustment & Storage Orchestrator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from config.nepse_constants import BFI_SECTORS, STANDARD_PAR_VALUE_NPR
from config.settings import Settings, get_settings
from data_pipeline.corporate_actions import AdjustmentAuditEvent, CorporateActionAdjuster
from data_pipeline.database import DatabaseManager, ParquetStore
from data_pipeline.ingestors.floorsheet_ingestor import FloorsheetIngestor
from data_pipeline.ingestors.fundamental_ingestor import (
    CorporateActionIngestor,
    FundamentalIngestor,
)
from data_pipeline.ingestors.nrb_macro_ingestor import NRBMacroIngestor
from data_pipeline.ingestors.ohlcv_ingestor import INDEX_SYMBOLS, OHLCVIngestor
from data_pipeline.liquidity import NepseLiquidityEngine


@dataclass(frozen=True)
class Phase1RunSummary:
    """Summary metrics produced after a complete Phase 1 pipeline run."""

    equity_ohlcv_rows: int
    sector_index_rows: int
    floorsheet_contracts: int
    daily_broker_rows: int
    corporate_actions_count: int
    adjustments_applied: int
    fundamentals_rows: int
    nrb_macro_rows: int
    liquid_scrips_count: int
    total_scrips_count: int
    audit_events: list[AdjustmentAuditEvent]


class Phase1Pipeline:
    """Coordinates raw CSV ingestion, validation, corporate-action normalization,
    liquidity screening, and persistence to SQLite + Parquet.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        db_manager: DatabaseManager | None = None,
        parquet_store: ParquetStore | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.db = db_manager or DatabaseManager(self.settings.database_url)
        self.parquet = parquet_store or ParquetStore(self.settings.processed_data_dir)

        self.ohlcv_ingestor = OHLCVIngestor(strict_trading_days=True)
        self.floorsheet_ingestor = FloorsheetIngestor(strict_trading_days=True)
        self.corp_action_ingestor = CorporateActionIngestor()
        self.fundamental_ingestor = FundamentalIngestor()
        self.nrb_ingestor = NRBMacroIngestor()
        self.adjuster = CorporateActionAdjuster(
            par_value=STANDARD_PAR_VALUE_NPR,
            adjust_cash_dividend=True,
        )
        self.liquidity_engine = NepseLiquidityEngine(
            min_avg_20d_turnover_npr=self.settings.min_avg_20d_turnover_npr,
        )

    def run(self) -> Phase1RunSummary:
        """Execute all Phase 1 ingestion and preprocessing steps."""
        self.db.init_db()
        mode = self.settings.nepse_data_mode

        # 1. OHLCV & Sector Sub-Indices
        ohlcv_res = self.ohlcv_ingestor.ingest(self.settings.raw_ohlcv_dir)
        equities_raw, indices_raw = self.ohlcv_ingestor.split_equities_and_indices(
            ohlcv_res.data
        )
        indices_evaluated = self.liquidity_engine.evaluate_index_circuit_breakers(indices_raw)

        self.parquet.write(
            equities_raw,
            ParquetStore.OHLCV_RAW,
            sort_by=["Symbol", "Date"],
            dedup_subset=["Symbol", "Date"],
        )
        self.parquet.write(
            indices_evaluated,
            ParquetStore.SECTOR_INDICES,
            sort_by=["Symbol", "Date"],
            dedup_subset=["Symbol", "Date"],
        )
        self.db.log_ingestion_run(
            pipeline_stage="ohlcv",
            source_mode=mode,
            rows_ingested=ohlcv_res.rows_ingested,
            rows_rejected=ohlcv_res.rows_rejected,
            details="; ".join(ohlcv_res.warnings),
        )

        # 2. Corporate Actions + Historical Price Normalization
        ca_res = self.corp_action_ingestor.ingest(self.settings.corporate_actions_csv)
        ca_df = ca_res.data

        equities_adjusted = self.adjuster.adjust(equities_raw, ca_df)
        equities_with_liq = self.liquidity_engine.evaluate_equity_liquidity(equities_adjusted)

        self.parquet.write(
            equities_with_liq,
            ParquetStore.OHLCV_ADJUSTED,
            sort_by=["Symbol", "Date"],
            dedup_subset=["Symbol", "Date"],
        )
        self.parquet.write(
            equities_with_liq[
                [
                    "Date",
                    "Symbol",
                    "Sector",
                    "Turnover",
                    "Volume",
                    "Is_Upper_Circuit",
                    "Is_Lower_Circuit",
                    "Is_Circuit_Locked",
                    "Avg_20D_Turnover",
                    "Avg_20D_Volume",
                    "Circuit_Lock_Days_20D",
                    "Liquidity_Score",
                    "Passes_Liquidity_Filter",
                ]
            ],
            ParquetStore.LIQUIDITY_DAILY,
            sort_by=["Symbol", "Date"],
            dedup_subset=["Symbol", "Date"],
        )

        ca_records = [
            {
                "symbol": str(r.Symbol),
                "book_closure_date": pd.Timestamp(r.Book_Closure_Date).date(),
                "bonus_pct": float(r.Bonus_Pct),
                "right_pct": float(r.Right_Pct),
                "right_ratio": str(r.Right_Ratio),
                "cash_dividend_pct": float(r.Cash_Dividend_Pct),
                "eps": float(r.EPS) if pd.notna(r.EPS) else None,
                "pe_ratio": float(r.PE_Ratio) if pd.notna(r.PE_Ratio) else None,
                "book_value": float(r.Book_Value) if pd.notna(r.Book_Value) else None,
            }
            for r in ca_df.itertuples(index=False)
        ]
        self.db.replace_corporate_actions(ca_records)
        self.db.log_ingestion_run(
            pipeline_stage="corporate_actions",
            source_mode=mode,
            rows_ingested=ca_res.rows_ingested,
            rows_rejected=ca_res.rows_rejected,
            details=f"Applied {len(self.adjuster.audit_events)} backward price adjustments",
        )

        # 3. Liquidity snapshots in SQLite
        liq_snapshots = self.liquidity_engine.build_latest_snapshots(equities_with_liq)
        self.db.replace_liquidity_snapshots(liq_snapshots)

        # 4. Daily Floorsheet & Aggregated Broker Flows
        fs_res = self.floorsheet_ingestor.ingest(self.settings.raw_floorsheet_dir)
        daily_broker_df = self.floorsheet_ingestor.aggregate_daily_broker_flows(fs_res.data)
        self.parquet.write(
            fs_res.data,
            ParquetStore.FLOORSHEET,
            sort_by=["Date", "Symbol", "Contract_No"],
            dedup_subset=["Contract_No"],
        )
        self.parquet.write(
            daily_broker_df,
            ParquetStore.FLOORSHEET_DAILY_BROKER,
            sort_by=["Date", "Symbol", "Broker_ID"],
            dedup_subset=["Date", "Symbol", "Broker_ID"],
        )
        self.db.log_ingestion_run(
            pipeline_stage="floorsheet",
            source_mode=mode,
            rows_ingested=fs_res.rows_ingested,
            rows_rejected=fs_res.rows_rejected,
            details=f"Aggregated {len(daily_broker_df)} daily broker-flow rows",
        )

        # 5. Quarterly Fundamentals
        fund_rows = 0
        latest_paid_up: dict[str, float] = {}
        if self.settings.fundamentals_csv.exists():
            fund_res = self.fundamental_ingestor.ingest(self.settings.fundamentals_csv)
            fund_df = fund_res.data
            fund_rows = len(fund_df)
            self.parquet.write(
                fund_df,
                ParquetStore.FUNDAMENTALS,
                sort_by=["Symbol", "Date"],
                dedup_subset=["Symbol", "Date"],
            )
            fund_records = [
                {
                    "symbol": str(r.Symbol),
                    "sector": str(r.Sector),
                    "as_of_date": pd.Timestamp(r.Date).date(),
                    "eps": float(r.EPS),
                    "pe_ratio": float(r.PE_Ratio),
                    "book_value": float(r.Book_Value),
                    "paid_up_capital_npr": float(r.Paid_Up_Capital),
                    "npl_pct": float(r.NPL_Pct) if pd.notna(r.NPL_Pct) else None,
                }
                for r in fund_df.itertuples(index=False)
            ]
            self.db.replace_fundamentals(fund_records)
            latest_fund = fund_df.sort_values("Date").groupby("Symbol").tail(1)
            latest_paid_up = {
                str(r.Symbol): float(r.Paid_Up_Capital)
                for r in latest_fund.itertuples(index=False)
            }
            self.db.log_ingestion_run(
                pipeline_stage="fundamentals",
                source_mode=mode,
                rows_ingested=fund_res.rows_ingested,
                rows_rejected=fund_res.rows_rejected,
            )

        # 6. NRB Macro Monetary Policy
        nrb_rows = 0
        if self.settings.nrb_macro_csv.exists():
            nrb_res = self.nrb_ingestor.ingest(self.settings.nrb_macro_csv)
            nrb_df = nrb_res.data
            nrb_rows = len(nrb_df)
            self.parquet.write(
                nrb_df,
                ParquetStore.NRB_MACRO,
                sort_by=["Date"],
                dedup_subset=["Date"],
            )
            nrb_records = [
                {
                    "as_of_date": pd.Timestamp(r.Date).date(),
                    "interbank_rate": float(r.Interbank_Rate),
                    "cd_ratio": float(r.CD_Ratio),
                    "base_rate": float(r.Base_Rate),
                    "wa_deposit_rate": float(r.WA_Deposit_Rate),
                    "wa_lending_rate": float(r.WA_Lending_Rate),
                }
                for r in nrb_df.itertuples(index=False)
            ]
            self.db.replace_nrb_macro(nrb_records)
            self.db.log_ingestion_run(
                pipeline_stage="nrb_macro",
                source_mode=mode,
                rows_ingested=nrb_res.rows_ingested,
                rows_rejected=nrb_res.rows_rejected,
            )

        # 7. Populate master scrip metadata table
        bfi_sector_values = {s.value for s in BFI_SECTORS}
        all_symbols = (
            ohlcv_res.data[["Symbol", "Sector"]]
            .drop_duplicates(subset=["Symbol"])
            .sort_values("Symbol")
        )
        metadata_records = [
            {
                "symbol": str(r.Symbol),
                "name": str(r.Symbol),
                "sector": str(r.Sector),
                "is_index": str(r.Symbol) in INDEX_SYMBOLS,
                "is_bfi": str(r.Sector) in bfi_sector_values,
                "par_value": STANDARD_PAR_VALUE_NPR,
                "paid_up_capital_npr": latest_paid_up.get(str(r.Symbol)),
            }
            for r in all_symbols.itertuples(index=False)
        ]
        self.db.upsert_scrip_metadata(metadata_records)

        liquid_count = sum(1 for s in liq_snapshots if bool(s["passes_liquidity_filter"]))

        return Phase1RunSummary(
            equity_ohlcv_rows=len(equities_raw),
            sector_index_rows=len(indices_evaluated),
            floorsheet_contracts=len(fs_res.data),
            daily_broker_rows=len(daily_broker_df),
            corporate_actions_count=len(ca_df),
            adjustments_applied=len(self.adjuster.audit_events),
            fundamentals_rows=fund_rows,
            nrb_macro_rows=nrb_rows,
            liquid_scrips_count=liquid_count,
            total_scrips_count=len(liq_snapshots),
            audit_events=list(self.adjuster.audit_events),
        )


def run_phase1(raw_dir: Path | None = None) -> Phase1RunSummary:
    """Convenience entry point to run the full Phase 1 pipeline."""
    settings = get_settings()
    if raw_dir is not None:
        settings = settings.model_copy(update={"raw_data_dir": raw_dir})
    return Phase1Pipeline(settings=settings).run()
