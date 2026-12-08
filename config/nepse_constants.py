"""NEPSE regulatory, microstructure, fee, and calendar constants.

All domain rules in this module reflect Nepal Stock Exchange (NEPSE),
Securities Board of Nepal (SEBON), CDSC/Meroshare, and Nepal Rastra Bank (NRB)
market conventions.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class NepseSector(StrEnum):
    """Canonical NEPSE sector / sub-index identifiers."""

    NEPSE_INDEX = "NEPSE"
    COMMERCIAL_BANKS = "BANKING"
    DEVELOPMENT_BANKS = "DEVBANK"
    FINANCE = "FINANCE"
    MICROFINANCE = "MICROFINANCE"
    HYDROPOWER = "HYDROPOWER"
    LIFE_INSURANCE = "LIFEINSU"
    NON_LIFE_INSURANCE = "NONLIFEINSU"
    MANUFACTURING = "MANUFAC"
    HOTELS = "HOTELS"
    INVESTMENT = "INVESTMENT"
    TRADING = "TRADING"
    OTHERS = "OTHERS"


class MarketRegime(StrEnum):
    """Macro NEPSE market regime states."""

    BULL = "BULL"
    BEAR = "BEAR"
    SIDEWAYS = "SIDEWAYS"


class SignalDirection(StrEnum):
    """5-day forward directional target classes."""

    BEARISH = "BEARISH"   # 5-day return < -3.0%
    NEUTRAL = "NEUTRAL"   # -3.0% <= 5-day return <= +3.0%
    BULLISH = "BULLISH"   # 5-day return > +3.0%


@dataclass(frozen=True)
class IndexCircuitTier:
    """NEPSE index-level circuit breaker threshold and halt duration."""

    threshold_pct: float
    halt_minutes: int | None  # None indicates full-day halt
    description: str


@dataclass(frozen=True)
class BrokerageSlab:
    """Tiered SEBON equity brokerage commission slab (in NPR)."""

    upper_bound_npr: float | None  # None represents unbounded top slab
    rate: float


# ------------------------------------------------------------------------------
# 1. Price Bands & Circuit Breakers
# ------------------------------------------------------------------------------
STOCK_DAILY_CIRCUIT_LIMIT: float = 0.10  # Strict +/- 10% daily price band
CIRCUIT_LOCK_TOLERANCE: float = 0.0025   # Within 0.25% of +/-10% band edge

NEPSE_INDEX_CIRCUIT_BREAKERS: tuple[IndexCircuitTier, ...] = (
    IndexCircuitTier(0.04, 20, "4% index move: 20-minute trading halt"),
    IndexCircuitTier(0.05, 40, "5% index move: 40-minute trading halt"),
    IndexCircuitTier(0.06, None, "6% index move: trading halted for the day"),
)

# ------------------------------------------------------------------------------
# 2. Microstructure, Liquidity & Settlement (CDSC / Meroshare)
# ------------------------------------------------------------------------------
DEFAULT_MIN_20D_AVG_TURNOVER_NPR: float = 5_000_000.0  # NPR 50 Lakh minimum
SETTLEMENT_DAYS_T_PLUS: int = 2                        # T+2 CDSC settlement
ALLOW_SHORT_SELLING: bool = False                      # Long-only market
STANDARD_PAR_VALUE_NPR: float = 100.0                  # Standard equity face value

# NEPSE trading week: Sunday (6) through Thursday (3) in Python weekday()
# Monday=0, Tuesday=1, Wednesday=2, Thursday=3, Friday=4, Saturday=5, Sunday=6
NEPSE_TRADING_WEEKDAYS: frozenset[int] = frozenset({6, 0, 1, 2, 3})

# ------------------------------------------------------------------------------
# 3. NEPSE Transaction Friction (Brokerage, SEBON, DP, CGT)
# ------------------------------------------------------------------------------
BROKERAGE_MIN_FEE_NPR: float = 10.0

BROKERAGE_SLABS: tuple[BrokerageSlab, ...] = (
    BrokerageSlab(upper_bound_npr=50_000.0, rate=0.0036),       # 0.36% up to 50K
    BrokerageSlab(upper_bound_npr=500_000.0, rate=0.0033),      # 0.33% 50K - 5L
    BrokerageSlab(upper_bound_npr=2_000_000.0, rate=0.0031),    # 0.31% 5L - 20L
    BrokerageSlab(upper_bound_npr=10_000_000.0, rate=0.0027),   # 0.27% 20L - 1Cr
    BrokerageSlab(upper_bound_npr=None, rate=0.0024),           # 0.24% above 1Cr
)

SEBON_FEE_RATE: float = 0.00015         # 0.015% regulatory fee
DP_FEE_FLAT_NPR: float = 25.0           # Rs. 25 per scrip per transaction
CGT_SHORT_TERM_RATE: float = 0.075      # 7.5% for holding <= 365 days
CGT_LONG_TERM_RATE: float = 0.05        # 5.0% for holding > 365 days
CGT_LONG_TERM_HOLDING_DAYS: int = 365

# ------------------------------------------------------------------------------
# 4. Prediction Target & Seasonality Constants
# ------------------------------------------------------------------------------
FORWARD_RETURN_HORIZON_DAYS: int = 5
BULLISH_THRESHOLD: float = 0.03         # > +3% over 5 trading days
BEARISH_THRESHOLD: float = -0.03        # < -3% over 5 trading days

# Bikram Sambat (BS) fiscal & reporting calendar anchors (month, approx day)
# BS Months: 1=Baisakh, 2=Jestha, 3=Ashadh, 4=Shrawan, 5=Bhadra, 6=Ashwin,
#            7=Kartik, 8=Mangsir, 9=Poush, 10=Magh, 11=Falgun, 12=Chaitra
BS_FISCAL_YEAR_END_MONTH: int = 3       # Ashadh End
BS_QUARTERLY_REPORT_DEADLINES: tuple[tuple[int, int], ...] = (
    (7, 15),   # Q1 report deadline: mid-Kartik
    (10, 15),  # Q2 report deadline: mid-Magh
    (1, 15),   # Q3 report deadline: mid-Baisakh
    (4, 15),   # Q4 report deadline: mid-Shrawan
)
BS_FESTIVAL_LIQUIDITY_MONTHS: frozenset[int] = frozenset({6, 7})  # Ashwin/Kartik (Dashain/Tihar)

# Sectors most sensitive to NRB monetary policy (CD ratio, interbank, base rates)
BFI_SECTORS: frozenset[NepseSector] = frozenset(
    {
        NepseSector.COMMERCIAL_BANKS,
        NepseSector.DEVELOPMENT_BANKS,
        NepseSector.FINANCE,
        NepseSector.MICROFINANCE,
    }
)
