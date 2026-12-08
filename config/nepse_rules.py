"""Date-aware NEPSE Regulatory Regime Rules (Pre-2026 & 2026 Live Reforms).

Encodes Nepal Stock Exchange (NEPSE) and SEBON regime transitions cleanly so
historical pre-April 2026 bars and live post-April/Sept 2026 bars are evaluated
under the exact rules active on each trading date:

1. Trading Week Transition (effective April 6, 2026):
   - Pre-April 6, 2026: Sunday–Thursday (closed Friday & Saturday).
   - From April 6, 2026 onward: Monday–Friday (closed Saturday & Sunday).

2. Daily Price Band & Index Circuit Breaker Transition (effective April 20, 2026):
   - Pre-April 20, 2026:
       * Stock daily price limit: ±10.0% (pre-open ±2.0%).
       * NEPSE Index circuits: 4% (20-min halt), 5% (40-min halt), 6% (day halt).
   - From April 20, 2026 onward:
       * Stock daily price limit: ±15.0% (pre-open ±5.0%).
       * NEPSE Index circuits: 5% (15-min halt), 8% (day halt).

3. Capital Gains Tax & Statutory Fees (effective September 22, 2026):
   - Pre-Sept 22, 2026:
       * Individual CGT: 5.0% (>365 days) / 7.5% (<=365 days); Institutional: 10.0%.
   - From Sept 22, 2026 onward:
       * Individual CGT: 3.75% (>365 days) / 5.0% (<=365 days); Institutional: 10.0%.
   - Statutory Fees: SEBON fee 0.015%, DP fee Rs. 25 flat per scrip per side.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from config.nepse_constants import (
    BROKERAGE_MIN_FEE_NPR,
    BROKERAGE_SLABS,
    DP_FEE_FLAT_NPR,
    SEBON_FEE_RATE,
    IndexCircuitTier,
)

# ------------------------------------------------------------------------------
# Regulatory Transition Effective Dates (AD)
# ------------------------------------------------------------------------------
TRADING_WEEK_REFORM_DATE: date = date(2026, 4, 6)       # Switch to Mon–Fri
CIRCUIT_BAND_REFORM_DATE: date = date(2026, 4, 20)      # Switch to ±15% / 5%-8%
CGT_REFORM_DATE: date = date(2026, 9, 22)               # Switch to 3.75% / 5% CGT

# Python weekday(): Mon=0, Tue=1, Wed=2, Thu=3, Fri=4, Sat=5, Sun=6
LEGACY_TRADING_WEEKDAYS: frozenset[int] = frozenset({6, 0, 1, 2, 3})   # Sun–Thu
REFORM_TRADING_WEEKDAYS: frozenset[int] = frozenset({0, 1, 2, 3, 4})   # Mon–Fri

# Individual stock daily & pre-open price bands
LEGACY_STOCK_CIRCUIT_LIMIT: float = 0.10
LEGACY_PREOPEN_LIMIT: float = 0.02
REFORM_STOCK_CIRCUIT_LIMIT: float = 0.15
REFORM_PREOPEN_LIMIT: float = 0.05

# NEPSE index circuit breaker schedules
LEGACY_INDEX_CIRCUITS: tuple[IndexCircuitTier, ...] = (
    IndexCircuitTier(0.04, 20, "4% index move: 20-minute trading halt"),
    IndexCircuitTier(0.05, 40, "5% index move: 40-minute trading halt"),
    IndexCircuitTier(0.06, None, "6% index move: trading halted for the day"),
)

REFORM_INDEX_CIRCUITS: tuple[IndexCircuitTier, ...] = (
    IndexCircuitTier(0.05, 15, "5% index move: 15-minute trading halt"),
    IndexCircuitTier(0.08, None, "8% index move: trading halted for the day"),
)


@dataclass(frozen=True)
class CGTRule:
    """Capital Gains Tax & statutory transaction fee regime on a given date."""

    individual_long_term_rate: float    # Holding > 365 days
    individual_short_term_rate: float   # Holding <= 365 days
    institutional_rate: float           # Institutional investor CGT
    long_term_holding_days: int = 365
    sebon_fee_rate: float = SEBON_FEE_RATE
    dp_fee_npr: float = DP_FEE_FLAT_NPR
    brokerage_min_npr: float = BROKERAGE_MIN_FEE_NPR


LEGACY_CGT_RULE = CGTRule(
    individual_long_term_rate=0.05,
    individual_short_term_rate=0.075,
    institutional_rate=0.10,
)

REFORM_CGT_RULE = CGTRule(
    individual_long_term_rate=0.0375,
    individual_short_term_rate=0.05,
    institutional_rate=0.10,
)


@dataclass(frozen=True)
class NepseRegimeSnapshot:
    """Full regulatory regime snapshot effective on a specific date."""

    as_of_date: date
    trading_weekdays: frozenset[int]
    stock_daily_limit: float
    stock_preopen_limit: float
    index_circuit_breakers: tuple[IndexCircuitTier, ...]
    cgt_rule: CGTRule
    is_post_2026_circuit_regime: bool


def _coerce_date(value: date | pd.Timestamp) -> date:
    if isinstance(value, pd.Timestamp):
        return value.date()
    return value


def get_trading_weekdays(as_of: date | pd.Timestamp) -> frozenset[int]:
    """Return active NEPSE trading weekdays for ``as_of``."""
    d = _coerce_date(as_of)
    return REFORM_TRADING_WEEKDAYS if d >= TRADING_WEEK_REFORM_DATE else LEGACY_TRADING_WEEKDAYS


def is_nepse_trading_weekday(as_of: date | pd.Timestamp) -> bool:
    """Return True if ``as_of`` falls on an active NEPSE trading weekday."""
    d = _coerce_date(as_of)
    return d.weekday() in get_trading_weekdays(d)


def get_stock_circuit_limit(as_of: date | pd.Timestamp) -> float:
    """Return individual stock daily circuit limit as a decimal (0.10 or 0.15)."""
    d = _coerce_date(as_of)
    return REFORM_STOCK_CIRCUIT_LIMIT if d >= CIRCUIT_BAND_REFORM_DATE else LEGACY_STOCK_CIRCUIT_LIMIT


def get_preopen_limit(as_of: date | pd.Timestamp) -> float:
    """Return pre-open session price band as a decimal (0.02 or 0.05)."""
    d = _coerce_date(as_of)
    return REFORM_PREOPEN_LIMIT if d >= CIRCUIT_BAND_REFORM_DATE else LEGACY_PREOPEN_LIMIT


def get_index_circuit_breakers(as_of: date | pd.Timestamp) -> tuple[IndexCircuitTier, ...]:
    """Return active NEPSE Index circuit breaker schedule for ``as_of``."""
    d = _coerce_date(as_of)
    return REFORM_INDEX_CIRCUITS if d >= CIRCUIT_BAND_REFORM_DATE else LEGACY_INDEX_CIRCUITS


def get_cgt_rule(as_of: date | pd.Timestamp) -> CGTRule:
    """Return active CGT and statutory fee rates for ``as_of``."""
    d = _coerce_date(as_of)
    return REFORM_CGT_RULE if d >= CGT_REFORM_DATE else LEGACY_CGT_RULE


def get_regime_snapshot(as_of: date | pd.Timestamp) -> NepseRegimeSnapshot:
    """Return the complete NEPSE regulatory snapshot for ``as_of``."""
    d = _coerce_date(as_of)
    return NepseRegimeSnapshot(
        as_of_date=d,
        trading_weekdays=get_trading_weekdays(d),
        stock_daily_limit=get_stock_circuit_limit(d),
        stock_preopen_limit=get_preopen_limit(d),
        index_circuit_breakers=get_index_circuit_breakers(d),
        cgt_rule=get_cgt_rule(d),
        is_post_2026_circuit_regime=d >= CIRCUIT_BAND_REFORM_DATE,
    )


def vectorized_is_trading_weekday(dates: pd.Series) -> pd.Series:
    """Vectorized regime-aware trading weekday validation for a datetime Series."""
    dt_series = pd.to_datetime(dates).dt.normalize()
    dow = dt_series.dt.day_of_week
    is_reform = dt_series >= pd.Timestamp(TRADING_WEEK_REFORM_DATE)
    legacy_ok = dow.isin(LEGACY_TRADING_WEEKDAYS)
    reform_ok = dow.isin(REFORM_TRADING_WEEKDAYS)
    return pd.Series(np.where(is_reform, reform_ok, legacy_ok), index=dates.index, dtype=bool)


def vectorized_stock_circuit_limit_pct(dates: pd.Series) -> np.ndarray:
    """Vectorized daily stock circuit limit in percentage points (10.0 or 15.0)."""
    dt_series = pd.to_datetime(dates).dt.normalize()
    is_reform = dt_series >= pd.Timestamp(CIRCUIT_BAND_REFORM_DATE)
    return np.where(
        is_reform.to_numpy(),
        REFORM_STOCK_CIRCUIT_LIMIT * 100.0,
        LEGACY_STOCK_CIRCUIT_LIMIT * 100.0,
    ).astype(np.float64)


__all__ = [
    "BROKERAGE_MIN_FEE_NPR",
    "BROKERAGE_SLABS",
    "CGT_REFORM_DATE",
    "CIRCUIT_BAND_REFORM_DATE",
    "CGTRule",
    "DP_FEE_FLAT_NPR",
    "LEGACY_CGT_RULE",
    "LEGACY_INDEX_CIRCUITS",
    "LEGACY_PREOPEN_LIMIT",
    "LEGACY_STOCK_CIRCUIT_LIMIT",
    "LEGACY_TRADING_WEEKDAYS",
    "NepseRegimeSnapshot",
    "REFORM_CGT_RULE",
    "REFORM_INDEX_CIRCUITS",
    "REFORM_PREOPEN_LIMIT",
    "REFORM_STOCK_CIRCUIT_LIMIT",
    "REFORM_TRADING_WEEKDAYS",
    "SEBON_FEE_RATE",
    "TRADING_WEEK_REFORM_DATE",
    "get_cgt_rule",
    "get_index_circuit_breakers",
    "get_preopen_limit",
    "get_regime_snapshot",
    "get_stock_circuit_limit",
    "get_trading_weekdays",
    "is_nepse_trading_weekday",
    "vectorized_is_trading_weekday",
    "vectorized_stock_circuit_limit_pct",
]
