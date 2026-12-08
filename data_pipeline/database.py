"""Relational (SQLAlchemy) and columnar (Parquet) storage abstractions.

Time-series tables (OHLCV, sector indices, floorsheet contracts, aggregated
broker flows) are stored as compressed Parquet files in ``data/processed/`` for
fast vectorized feature engineering. Metadata, corporate actions, fundamentals,
NRB macro indicators, liquidity snapshots, and prediction signals are stored in
SQLite (``data/nepse.db``) via SQLAlchemy so migrating to PostgreSQL /
TimescaleDB is a one-line ``DATABASE_URL`` change.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import create_engine, delete
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from config.settings import get_settings
from data_pipeline.schemas import (
    Base,
    CorporateActionRecord,
    FundamentalRecord,
    IngestionRunLog,
    LiquiditySnapshot,
    NRBMacroRecord,
    ScripMetadata,
)


class DatabaseManager:
    """Dialect-agnostic SQLAlchemy database manager (SQLite / PostgreSQL)."""

    def __init__(self, database_url: str | None = None) -> None:
        self.database_url: str = database_url or get_settings().database_url
        if self.database_url.startswith("sqlite:///"):
            db_path_str = self.database_url.replace("sqlite:///", "", 1)
            if db_path_str != ":memory:":
                Path(db_path_str).parent.mkdir(parents=True, exist_ok=True)

        connect_args: dict[str, Any] = {}
        if self.database_url.startswith("sqlite"):
            connect_args["check_same_thread"] = False

        self.engine: Engine = create_engine(
            self.database_url,
            future=True,
            pool_pre_ping=True,
            connect_args=connect_args,
        )
        self._session_factory = sessionmaker(
            bind=self.engine,
            autoflush=False,
            autocommit=False,
            expire_on_commit=False,
        )

    def init_db(self) -> None:
        """Create all relational tables if they do not already exist."""
        Base.metadata.create_all(self.engine)

    @contextmanager
    def session(self) -> Iterator[Session]:
        """Provide a transactional SQLAlchemy session scope."""
        db_session = self._session_factory()
        try:
            yield db_session
            db_session.commit()
        except Exception:
            db_session.rollback()
            raise
        finally:
            db_session.close()

    def upsert_scrip_metadata(self, records: list[dict[str, Any]]) -> int:
        """Idempotently upsert scrip metadata entries by symbol."""
        if not records:
            return 0
        with self.session() as sess:
            for item in records:
                existing = sess.get(ScripMetadata, item["symbol"])
                if existing is None:
                    sess.add(ScripMetadata(**item))
                else:
                    for key, value in item.items():
                        setattr(existing, key, value)
        return len(records)

    def replace_corporate_actions(self, records: list[dict[str, Any]]) -> int:
        """Replace corporate action records cleanly (idempotent full reload)."""
        with self.session() as sess:
            sess.execute(delete(CorporateActionRecord))
            sess.bulk_insert_mappings(CorporateActionRecord, records)
        return len(records)

    def replace_fundamentals(self, records: list[dict[str, Any]]) -> int:
        """Replace quarterly fundamental snapshots cleanly."""
        with self.session() as sess:
            sess.execute(delete(FundamentalRecord))
            sess.bulk_insert_mappings(FundamentalRecord, records)
        return len(records)

    def replace_nrb_macro(self, records: list[dict[str, Any]]) -> int:
        """Replace NRB monetary policy indicator records cleanly."""
        with self.session() as sess:
            sess.execute(delete(NRBMacroRecord))
            sess.bulk_insert_mappings(NRBMacroRecord, records)
        return len(records)

    def replace_liquidity_snapshots(self, records: list[dict[str, Any]]) -> int:
        """Replace latest liquidity screening snapshots."""
        with self.session() as sess:
            sess.execute(delete(LiquiditySnapshot))
            sess.bulk_insert_mappings(LiquiditySnapshot, records)
        return len(records)

    def log_ingestion_run(
        self,
        pipeline_stage: str,
        source_mode: str,
        rows_ingested: int,
        rows_rejected: int = 0,
        status: str = "SUCCESS",
        details: str = "",
    ) -> None:
        """Append an audit log record for an ingestion stage."""
        with self.session() as sess:
            sess.add(
                IngestionRunLog(
                    pipeline_stage=pipeline_stage,
                    source_mode=source_mode,
                    rows_ingested=rows_ingested,
                    rows_rejected=rows_rejected,
                    status=status,
                    details=details[:512],
                )
            )


class ParquetStore:
    """Columnar Parquet persistence layer for NEPSE time-series datasets."""

    OHLCV_RAW = "ohlcv_raw.parquet"
    OHLCV_ADJUSTED = "ohlcv_adjusted.parquet"
    SECTOR_INDICES = "sector_indices.parquet"
    FLOORSHEET = "floorsheet.parquet"
    FLOORSHEET_DAILY_BROKER = "floorsheet_daily_broker.parquet"
    FUNDAMENTALS = "fundamentals.parquet"
    NRB_MACRO = "nrb_macro.parquet"
    LIQUIDITY_DAILY = "liquidity_daily.parquet"
    FEATURES_MATRIX = "features_matrix.parquet"
    OOF_PREDICTIONS = "oof_predictions.parquet"
    BACKTEST_EQUITY = "backtest_equity.parquet"
    BACKTEST_TRADES = "backtest_trades.parquet"

    def __init__(self, base_dir: Path | str | None = None) -> None:
        self.base_dir = Path(base_dir) if base_dir is not None else get_settings().processed_data_dir
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def path_for(self, filename: str) -> Path:
        """Resolve full path for a named Parquet dataset."""
        return self.base_dir / filename

    def write(
        self,
        df: pd.DataFrame,
        filename: str,
        sort_by: list[str] | None = None,
        dedup_subset: list[str] | None = None,
    ) -> Path:
        """Sort, deduplicate, and write a DataFrame to snappy-compressed Parquet."""
        out_df = df.copy()
        if dedup_subset:
            out_df = out_df.drop_duplicates(subset=dedup_subset, keep="last")
        if sort_by:
            out_df = out_df.sort_values(by=sort_by, ascending=True).reset_index(drop=True)

        target = self.path_for(filename)
        out_df.to_parquet(target, engine="pyarrow", compression="snappy", index=False)
        return target

    def read(self, filename: str, columns: list[str] | None = None) -> pd.DataFrame:
        """Read a Parquet dataset from ``data/processed/``."""
        target = self.path_for(filename)
        if not target.exists():
            raise FileNotFoundError(f"Parquet dataset not found: {target}")
        return pd.read_parquet(target, engine="pyarrow", columns=columns)

    def exists(self, filename: str) -> bool:
        """Return True if the Parquet dataset exists on disk."""
        return self.path_for(filename).exists()
