"""SQLAlchemy 2.0 ORM models and Pydantic v2 validation schemas for NEPSE data.

The relational schema is dialect-agnostic so the platform runs locally on SQLite
(``data/nepse.db``) and migrates to PostgreSQL / TimescaleDB by changing only
``DATABASE_URL``.
"""

from __future__ import annotations

import datetime as dt
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from sqlalchemy import (
    Boolean,
    Date,
    DateTime,
    Float,
    Index,
    Integer,
    String,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from config.nepse_rules import get_stock_circuit_limit


# ==============================================================================
# SQLAlchemy 2.0 ORM Models (Metadata, Corporate Actions, Fundamentals, Macro)
# ==============================================================================
class Base(DeclarativeBase):
    """Declarative base for all NEPSE platform relational tables."""


class ScripMetadata(Base):
    """Master table of NEPSE-listed scrips and sector sub-indices."""

    __tablename__ = "scrip_metadata"

    symbol: Mapped[str] = mapped_column(String(24), primary_key=True)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    sector: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    is_index: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    is_bfi: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    par_value: Mapped[float] = mapped_column(Float, nullable=False, default=100.0)
    paid_up_capital_npr: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    updated_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=False),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )


class CorporateActionRecord(Base):
    """NEPSE corporate actions anchored to Book Closure Dates."""

    __tablename__ = "corporate_actions"
    __table_args__ = (
        UniqueConstraint("symbol", "book_closure_date", name="uq_corp_action_symbol_bcdate"),
        Index("ix_corp_action_symbol_date", "symbol", "book_closure_date"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    symbol: Mapped[str] = mapped_column(String(24), nullable=False)
    book_closure_date: Mapped[dt.date] = mapped_column(Date, nullable=False)
    bonus_pct: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    right_pct: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    right_ratio: Mapped[str] = mapped_column(String(16), nullable=False, default="0:0")
    cash_dividend_pct: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    eps: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    pe_ratio: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    book_value: Mapped[Optional[float]] = mapped_column(Float, nullable=True)


class FundamentalRecord(Base):
    """Quarterly fundamental snapshots (including BFI Non-Performing Loan %)."""

    __tablename__ = "fundamentals"
    __table_args__ = (
        UniqueConstraint("symbol", "as_of_date", name="uq_fundamental_symbol_date"),
        Index("ix_fundamental_symbol_date", "symbol", "as_of_date"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    symbol: Mapped[str] = mapped_column(String(24), nullable=False)
    sector: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    as_of_date: Mapped[dt.date] = mapped_column(Date, nullable=False)
    eps: Mapped[float] = mapped_column(Float, nullable=False)
    pe_ratio: Mapped[float] = mapped_column(Float, nullable=False)
    book_value: Mapped[float] = mapped_column(Float, nullable=False)
    paid_up_capital_npr: Mapped[float] = mapped_column(Float, nullable=False)
    npl_pct: Mapped[Optional[float]] = mapped_column(Float, nullable=True)


class NRBMacroRecord(Base):
    """Nepal Rastra Bank (NRB) monetary policy & banking liquidity indicators."""

    __tablename__ = "nrb_macro_policy"
    __table_args__ = (UniqueConstraint("as_of_date", name="uq_nrb_macro_date"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    as_of_date: Mapped[dt.date] = mapped_column(Date, nullable=False, index=True)
    interbank_rate: Mapped[float] = mapped_column(Float, nullable=False)
    cd_ratio: Mapped[float] = mapped_column(Float, nullable=False)
    base_rate: Mapped[float] = mapped_column(Float, nullable=False)
    wa_deposit_rate: Mapped[float] = mapped_column(Float, nullable=False)
    wa_lending_rate: Mapped[float] = mapped_column(Float, nullable=False)


class LiquiditySnapshot(Base):
    """Latest liquidity & circuit-lock screening status per NEPSE scrip."""

    __tablename__ = "liquidity_snapshots"
    __table_args__ = (
        UniqueConstraint("symbol", "as_of_date", name="uq_liquidity_symbol_date"),
        Index("ix_liquidity_date_pass", "as_of_date", "passes_liquidity_filter"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    symbol: Mapped[str] = mapped_column(String(24), nullable=False)
    sector: Mapped[str] = mapped_column(String(32), nullable=False)
    as_of_date: Mapped[dt.date] = mapped_column(Date, nullable=False)
    avg_20d_turnover_npr: Mapped[float] = mapped_column(Float, nullable=False)
    avg_20d_volume: Mapped[float] = mapped_column(Float, nullable=False)
    circuit_lock_days_20d: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    is_circuit_locked: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    liquidity_score: Mapped[float] = mapped_column(Float, nullable=False)
    passes_liquidity_filter: Mapped[bool] = mapped_column(Boolean, nullable=False)


class SignalRecord(Base):
    """Model predictions & signals persisted for dashboard serving and auditing."""

    __tablename__ = "prediction_signals"
    __table_args__ = (
        UniqueConstraint("symbol", "as_of_date", "model_version", name="uq_signal_sym_date_ver"),
        Index("ix_signal_date_conf", "as_of_date", "confidence_score"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    symbol: Mapped[str] = mapped_column(String(24), nullable=False)
    sector: Mapped[str] = mapped_column(String(32), nullable=False)
    as_of_date: Mapped[dt.date] = mapped_column(Date, nullable=False)
    model_version: Mapped[str] = mapped_column(String(32), nullable=False)
    current_ltp: Mapped[float] = mapped_column(Float, nullable=False)
    predicted_direction: Mapped[str] = mapped_column(String(16), nullable=False)
    prob_bullish: Mapped[float] = mapped_column(Float, nullable=False)
    prob_neutral: Mapped[float] = mapped_column(Float, nullable=False)
    prob_bearish: Mapped[float] = mapped_column(Float, nullable=False)
    confidence_score: Mapped[float] = mapped_column(Float, nullable=False)
    expected_return_low: Mapped[float] = mapped_column(Float, nullable=False)
    expected_return_high: Mapped[float] = mapped_column(Float, nullable=False)
    broker_flow_status: Mapped[str] = mapped_column(String(32), nullable=False)
    liquidity_score: Mapped[float] = mapped_column(Float, nullable=False)


class IngestionRunLog(Base):
    """Audit trail of every data ingestion pipeline execution."""

    __tablename__ = "ingestion_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    pipeline_stage: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    source_mode: Mapped[str] = mapped_column(String(32), nullable=False)
    rows_ingested: Mapped[int] = mapped_column(Integer, nullable=False)
    rows_rejected: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    status: Mapped[str] = mapped_column(String(24), nullable=False)
    details: Mapped[str] = mapped_column(String(512), nullable=False, default="")
    executed_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=False),
        nullable=False,
        server_default=func.now(),
    )


# ==============================================================================
# Pydantic v2 Schemas (Strict Domain Validation for Ingestion)
# ==============================================================================
class OHLCVRow(BaseModel):
    """Validated daily NEPSE OHLCV or sector sub-index record."""

    model_config = ConfigDict(populate_by_name=True)

    date: dt.date = Field(alias="Date")
    symbol: str = Field(alias="Symbol", min_length=1, max_length=24)
    sector: str = Field(alias="Sector", min_length=1, max_length=32)
    open: float = Field(alias="Open", gt=0.0)
    high: float = Field(alias="High", gt=0.0)
    low: float = Field(alias="Low", gt=0.0)
    close: float = Field(alias="Close", gt=0.0)
    volume: float = Field(alias="Volume", ge=0.0)
    turnover: float = Field(alias="Turnover", ge=0.0)
    diff_pct: float = Field(alias="Diff_Pct")

    @field_validator("symbol", "sector", mode="before")
    @classmethod
    def _normalize_upper(cls, value: str) -> str:
        return str(value).strip().upper()

    @model_validator(mode="after")
    def _validate_ohlc_and_circuit(self) -> OHLCVRow:
        limit_pct = get_stock_circuit_limit(self.date) * 100.0
        if not (-limit_pct - 1e-6 <= self.diff_pct <= limit_pct + 1e-6):
            raise ValueError(
                f"Diff_Pct={self.diff_pct:.4f}% breaches active NEPSE +/-{limit_pct:.1f}% "
                f"circuit band for {self.date.isoformat()}"
            )
        self.diff_pct = max(-limit_pct, min(limit_pct, self.diff_pct))
        if self.high < max(self.open, self.close) - 1e-6:
            raise ValueError("High must be >= max(Open, Close)")
        if self.low > min(self.open, self.close) + 1e-6:
            raise ValueError("Low must be <= min(Open, Close)")
        if self.high < self.low:
            raise ValueError("High must be >= Low")
        return self


class FloorsheetRow(BaseModel):
    """Validated NEPSE contract-level floorsheet trade."""

    model_config = ConfigDict(populate_by_name=True)

    contract_no: str = Field(alias="Contract_No", min_length=4, max_length=48)
    date: dt.date = Field(alias="Date")
    symbol: str = Field(alias="Symbol", min_length=1, max_length=24)
    buyer_broker: int = Field(alias="Buyer_Broker", ge=1, le=90)
    seller_broker: int = Field(alias="Seller_Broker", ge=1, le=90)
    quantity: int = Field(alias="Quantity", gt=0)
    rate: float = Field(alias="Rate", gt=0.0)
    amount: float = Field(alias="Amount", gt=0.0)

    @field_validator("symbol", mode="before")
    @classmethod
    def _normalize_symbol(cls, value: str) -> str:
        return str(value).strip().upper()

    @model_validator(mode="after")
    def _validate_amount(self) -> FloorsheetRow:
        expected = self.quantity * self.rate
        if abs(self.amount - expected) > max(1.0, expected * 0.005):
            raise ValueError(
                f"Amount {self.amount} inconsistent with Quantity*Rate ({expected:.2f})"
            )
        return self


class CorporateActionRow(BaseModel):
    """Validated NEPSE corporate action row from corporate_actions.csv."""

    model_config = ConfigDict(populate_by_name=True)

    symbol: str = Field(alias="Symbol", min_length=1, max_length=24)
    book_closure_date: dt.date = Field(alias="Book_Closure_Date")
    bonus_pct: float = Field(alias="Bonus_Pct", ge=0.0, le=500.0)
    right_pct: float = Field(alias="Right_Pct", ge=0.0, le=500.0)
    right_ratio: str = Field(alias="Right_Ratio", default="0:0")
    cash_dividend_pct: float = Field(alias="Cash_Dividend_Pct", ge=0.0, le=1000.0)
    eps: Optional[float] = Field(alias="EPS", default=None)
    pe_ratio: Optional[float] = Field(alias="PE_Ratio", default=None)
    book_value: Optional[float] = Field(alias="Book_Value", default=None)

    @field_validator("symbol", mode="before")
    @classmethod
    def _normalize_symbol(cls, value: str) -> str:
        return str(value).strip().upper()


class FundamentalRow(BaseModel):
    """Validated quarterly fundamental report row."""

    model_config = ConfigDict(populate_by_name=True)

    date: dt.date = Field(alias="Date")
    symbol: str = Field(alias="Symbol", min_length=1, max_length=24)
    sector: str = Field(alias="Sector", min_length=1, max_length=32)
    eps: float = Field(alias="EPS")
    pe_ratio: float = Field(alias="PE_Ratio")
    book_value: float = Field(alias="Book_Value")
    paid_up_capital: float = Field(alias="Paid_Up_Capital", gt=0.0)
    npl_pct: Optional[float] = Field(alias="NPL_Pct", default=None, ge=0.0, le=100.0)


class NRBMacroRow(BaseModel):
    """Validated Nepal Rastra Bank monetary policy & liquidity indicator row."""

    model_config = ConfigDict(populate_by_name=True)

    date: dt.date = Field(alias="Date")
    interbank_rate: float = Field(alias="Interbank_Rate", ge=0.0, le=30.0)
    cd_ratio: float = Field(alias="CD_Ratio", ge=40.0, le=110.0)
    base_rate: float = Field(alias="Base_Rate", ge=1.0, le=25.0)
    wa_deposit_rate: float = Field(alias="WA_Deposit_Rate", ge=0.5, le=20.0)
    wa_lending_rate: float = Field(alias="WA_Lending_Rate", ge=2.0, le=25.0)
