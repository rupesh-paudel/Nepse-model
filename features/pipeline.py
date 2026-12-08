"""Phase 2 Unified NEPSE Feature Engineering Pipeline Orchestrator.

Combines all causal NEPSE feature families into a single point-in-time feature
matrix saved at ``data/processed/features_matrix.parquet``:
- Technical, volatility & volume shock indicators
- Sector Sub-Index & NEPSE Composite relative strength
- Smart Money floorsheet whale accumulation & broker concentration
- Bikram Sambat seasonality (Ashadh squeeze, quarterly filings, Dashain/Tihar)
- Strict backward-only point-in-time Fundamentals (incl. BFI NPL%) & NRB Macro
- Liquidity-masked 5-day forward directional targets & volatility range
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from config.settings import Settings, get_settings
from data_pipeline.database import ParquetStore
from features.broker_flow import (
    BROKER_FLOW_FEATURE_COLUMNS,
    compute_broker_flow_features,
)
from features.macro_calendar import (
    CALENDAR_FEATURE_COLUMNS,
    FUNDAMENTAL_FEATURE_COLUMNS,
    MACRO_FEATURE_COLUMNS,
    add_bikram_sambat_calendar_features,
    join_point_in_time_fundamentals,
    join_point_in_time_nrb_macro,
)
from features.relative_strength import (
    RELATIVE_STRENGTH_COLUMNS,
    compute_relative_strength_features,
)
from features.technical import TECHNICAL_FEATURE_COLUMNS, compute_technical_features
from features.targets import TARGET_COLUMNS, generate_forward_targets

LIQUIDITY_FEATURE_COLUMNS: tuple[str, ...] = (
    "Liquidity_Score",
    "Circuit_Lock_Days_20D",
    "Daily_Circuit_Limit_Pct",
)

ALL_FEATURE_COLUMNS: tuple[str, ...] = (
    TECHNICAL_FEATURE_COLUMNS
    + RELATIVE_STRENGTH_COLUMNS
    + BROKER_FLOW_FEATURE_COLUMNS
    + CALENDAR_FEATURE_COLUMNS
    + FUNDAMENTAL_FEATURE_COLUMNS
    + MACRO_FEATURE_COLUMNS
    + LIQUIDITY_FEATURE_COLUMNS
)


@dataclass(frozen=True)
class Phase2RunSummary:
    """Audit metrics emitted after building ``features_matrix.parquet``."""

    output_path: Path
    total_rows: int
    trainable_rows: int
    masked_rows: int
    feature_count: int
    bullish_count: int
    neutral_count: int
    bearish_count: int
    date_min: str
    date_max: str


class FeaturePipeline:
    """End-to-end strictly causal NEPSE feature engineering orchestrator."""

    def __init__(
        self,
        settings: Settings | None = None,
        parquet_store: ParquetStore | None = None,
        min_liquidity_score: float = 40.0,
    ) -> None:
        self.settings = settings or get_settings()
        self.parquet = parquet_store or ParquetStore(self.settings.processed_data_dir)
        self.min_liquidity_score = min_liquidity_score

    def build_features_from_frames(
        self,
        ohlcv_adjusted_df: pd.DataFrame,
        sector_indices_df: pd.DataFrame,
        daily_broker_df: pd.DataFrame,
        fundamentals_df: pd.DataFrame,
        nrb_macro_df: pd.DataFrame,
        include_targets: bool = True,
    ) -> pd.DataFrame:
        """Assemble the complete NEPSE feature matrix from in-memory DataFrames.

        Every feature transformation is strictly causal (backward-only), so
        perturbing any market, broker, fundamental, or macro record at ``t > t0``
        cannot change any feature column at ``t <= t0``.
        """
        # 1. Technical, volatility & volume shock indicators
        df = compute_technical_features(ohlcv_adjusted_df)

        # 2. Relative strength vs. Sector Sub-Index & NEPSE Composite
        df = compute_relative_strength_features(df, sector_indices_df)

        # 3. Smart Money floorsheet broker flow & concentration
        df = compute_broker_flow_features(df, daily_broker_df)

        # 4. Bikram Sambat seasonality & 2026 regime indicator
        df = add_bikram_sambat_calendar_features(df)

        # 5. Strict backward-only point-in-time Fundamentals & NRB Macro
        df = join_point_in_time_fundamentals(df, fundamentals_df)
        df = join_point_in_time_nrb_macro(df, nrb_macro_df)

        # 6. Optional forward target generation (strictly separated in Target_* columns)
        if include_targets:
            df = generate_forward_targets(
                df,
                horizon_days=self.settings.signal_horizon_trading_days,
                bullish_threshold=self.settings.bullish_return_threshold,
                bearish_threshold=self.settings.bearish_return_threshold,
                min_liquidity_score=self.min_liquidity_score,
            )

        return df.sort_values(["Symbol", "Date"]).reset_index(drop=True)

    def run(self) -> Phase2RunSummary:
        """Load Phase 1 Parquet datasets, build features, and persist ``features_matrix.parquet``."""
        ohlcv_adj = self.parquet.read(ParquetStore.OHLCV_ADJUSTED)
        sector_idx = self.parquet.read(ParquetStore.SECTOR_INDICES)
        daily_broker = self.parquet.read(ParquetStore.FLOORSHEET_DAILY_BROKER)
        fundamentals = self.parquet.read(ParquetStore.FUNDAMENTALS)
        nrb_macro = self.parquet.read(ParquetStore.NRB_MACRO)

        features_df = self.build_features_from_frames(
            ohlcv_adjusted_df=ohlcv_adj,
            sector_indices_df=sector_idx,
            daily_broker_df=daily_broker,
            fundamentals_df=fundamentals,
            nrb_macro_df=nrb_macro,
            include_targets=True,
        )

        out_path = self.parquet.write(
            features_df,
            ParquetStore.FEATURES_MATRIX,
            sort_by=["Symbol", "Date"],
            dedup_subset=["Symbol", "Date"],
        )

        trainable = features_df["Is_Trainable_Row"].astype(bool)
        bull_count = int((features_df["Target_Class"] == 2.0).sum())
        neut_count = int((features_df["Target_Class"] == 1.0).sum())
        bear_count = int((features_df["Target_Class"] == 0.0).sum())

        return Phase2RunSummary(
            output_path=out_path,
            total_rows=len(features_df),
            trainable_rows=int(trainable.sum()),
            masked_rows=int((~trainable).sum()),
            feature_count=len(ALL_FEATURE_COLUMNS),
            bullish_count=bull_count,
            neutral_count=neut_count,
            bearish_count=bear_count,
            date_min=pd.Timestamp(features_df["Date"].min()).date().isoformat(),
            date_max=pd.Timestamp(features_df["Date"].max()).date().isoformat(),
        )


def run_phase2() -> Phase2RunSummary:
    """Convenience entry point to execute Phase 2 feature engineering."""
    return FeaturePipeline().run()


__all__ = [
    "ALL_FEATURE_COLUMNS",
    "TARGET_COLUMNS",
    "FeaturePipeline",
    "Phase2RunSummary",
    "run_phase2",
]
