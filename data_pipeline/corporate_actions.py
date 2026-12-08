"""NEPSE Corporate Action Price & Volume Normalization Engine.

Adjusts historical OHLCV time series backward prior to Book Closure Dates for:
- Bonus Shares (stock dividends)
- Right Shares (issued at par value, standard Rs. 100 in NEPSE)
- Cash Dividends (quoted in NEPSE as a percentage of par value Rs. 100)

Without backward adjustment, NEPSE book-closure dates introduce artificial
single-day price drops (often 10%–40% beyond the normal ±10% daily circuit
limit) that severely corrupt momentum indicators, volatility estimates, and
forward return labels in ML training.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from config.nepse_constants import STANDARD_PAR_VALUE_NPR
from config.nepse_rules import vectorized_stock_circuit_limit_pct


@dataclass(frozen=True)
class AdjustmentAuditEvent:
    """Audit record describing a single applied corporate action adjustment."""

    symbol: str
    book_closure_date: date
    cum_date: date
    p_cum: float
    p_ex_theoretical: float
    price_multiplier: float
    share_dilution_factor: float
    bonus_pct: float
    right_pct: float
    cash_dividend_pct: float


def parse_right_ratio(ratio_str: str | float | None) -> float:
    """Parse NEPSE right-share ratio strings into decimal entitlement ``r``.

    In NEPSE convention, right ratios are written as ``existing:new``:
    - ``"1:1"`` -> 1.0 (100% right share)
    - ``"1:0.5"`` or ``"2:1"`` -> 0.5 (50% right share)
    - ``"10:3"`` -> 0.3 (30% right share)
    - ``"0:0"``, ``""``, ``"-"``, or ``None`` -> 0.0

    Args:
        ratio_str: Raw right ratio string from NEPSE/corporate actions table.

    Returns:
        Right share ratio as a non-negative decimal (e.g., ``0.5`` for 50%).

    Raises:
        ValueError: If a non-empty ratio string is malformed or has zero base.
    """
    if ratio_str is None or (isinstance(ratio_str, float) and np.isnan(ratio_str)):
        return 0.0
    cleaned = str(ratio_str).strip()
    if cleaned in {"", "-", "0", "0:0", "N/A", "NONE", "None"}:
        return 0.0
    if ":" not in cleaned:
        raise ValueError(f"Invalid NEPSE right ratio format: {ratio_str!r}")

    existing_str, new_str = cleaned.split(":", maxsplit=1)
    existing = float(existing_str.strip())
    new_shares = float(new_str.strip())
    if existing < 0.0 or new_shares < 0.0:
        raise ValueError(f"Right ratio components must be non-negative: {ratio_str!r}")
    if new_shares == 0.0:
        return 0.0
    if existing == 0.0:
        raise ValueError(f"Right ratio existing share denominator cannot be 0: {ratio_str!r}")
    return new_shares / existing


class CorporateActionAdjuster:
    """Backward-adjusts NEPSE OHLCV history across Book Closure Dates.

    Mathematical formulation (no-arbitrage wealth conservation across book closure):
    Let ``P_cum`` be the last closing price strictly before ``Book_Closure_Date``,
    ``b = Bonus_Pct / 100``, ``r = Right_Pct / 100``, ``c = (Cash_Dividend_Pct / 100) * V_par``,
    and ``V_par`` be the share par value (default Rs. 100).

    Before book closure, 1 share is worth ``P_cum``. On the ex-date, the holder
    owns ``(1 + b + r)`` shares worth ``P_ex``, receives cash dividend ``c`` on
    the original share, and subscribes ``r * V_par`` for the right shares:

        (1 + b + r) * P_ex + c - r * V_par = P_cum
        => P_ex = (P_cum - c + r * V_par) / (1 + b + r)

    The single-event backward price multiplier applied to all trading dates
    strictly earlier than ``Book_Closure_Date`` is:

        k_price = P_ex / P_cum

    Volume on pre-book-closure dates is scaled by ``(1 + b + r)`` so historical
    share counts are expressed in post-dilution share units. Multiple events
    compound multiplicatively backward through time.
    """

    REQUIRED_OHLCV_COLS: tuple[str, ...] = (
        "Date",
        "Symbol",
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
    )
    REQUIRED_ACTION_COLS: tuple[str, ...] = (
        "Symbol",
        "Book_Closure_Date",
        "Bonus_Pct",
        "Right_Pct",
        "Right_Ratio",
        "Cash_Dividend_Pct",
    )

    def __init__(
        self,
        par_value: float = STANDARD_PAR_VALUE_NPR,
        adjust_cash_dividend: bool = True,
        cash_dividend_min_pct_of_price: float = 0.0,
    ) -> None:
        """Initialize the adjuster with NEPSE valuation conventions.

        Args:
            par_value: Face value per share in NPR (standard Rs. 100 in NEPSE).
            adjust_cash_dividend: If True, include cash dividends in total-return
                backward price adjustment.
            cash_dividend_min_pct_of_price: Optional exchange-style materiality
                floor (e.g., ``0.10`` to adjust cash dividends only when cash
                dividend >= 10% of ``P_cum``; default ``0.0`` adjusts all cash
                dividends for clean ML total-return continuity).
        """
        if par_value <= 0.0:
            raise ValueError("par_value must be strictly positive")
        if not (0.0 <= cash_dividend_min_pct_of_price <= 1.0):
            raise ValueError("cash_dividend_min_pct_of_price must be in [0.0, 1.0]")

        self.par_value = par_value
        self.adjust_cash_dividend = adjust_cash_dividend
        self.cash_dividend_min_pct_of_price = cash_dividend_min_pct_of_price
        self.audit_events: list[AdjustmentAuditEvent] = []

    def compute_event_factors(
        self,
        p_cum: float,
        bonus_pct: float = 0.0,
        right_pct: float = 0.0,
        right_ratio: str | None = None,
        cash_dividend_pct: float = 0.0,
    ) -> tuple[float, float, float]:
        """Compute theoretical ex-price, price multiplier, and volume dilution factor.

        Args:
            p_cum: Closing price on the last cum-entitlement trading day.
            bonus_pct: Bonus share percentage (e.g., ``15.0`` for 15% bonus).
            right_pct: Right share percentage (e.g., ``50.0`` for 50% right).
            right_ratio: Optional ratio string used as fallback when ``right_pct == 0``.
            cash_dividend_pct: Cash dividend percentage of par value (e.g., ``10.0`` = Rs. 10).

        Returns:
            Tuple of ``(p_ex_theoretical, price_multiplier, share_dilution_factor)``.
        """
        if p_cum <= 0.0:
            raise ValueError(f"p_cum must be positive, got {p_cum}")

        b = max(0.0, float(bonus_pct)) / 100.0
        r = max(0.0, float(right_pct)) / 100.0
        if r == 0.0 and right_ratio:
            r = parse_right_ratio(right_ratio)

        raw_cash_npr = (max(0.0, float(cash_dividend_pct)) / 100.0) * self.par_value
        if not self.adjust_cash_dividend:
            cash_npr = 0.0
        elif (
            self.cash_dividend_min_pct_of_price > 0.0
            and (raw_cash_npr / p_cum) < self.cash_dividend_min_pct_of_price
        ):
            cash_npr = 0.0
        else:
            cash_npr = raw_cash_npr

        # Guard against pathological cash dividend exceeding cum price
        if cash_npr >= p_cum + r * self.par_value:
            raise ValueError(
                f"Cash dividend Rs. {cash_npr:.2f} exceeds effective cum value "
                f"Rs. {p_cum + r * self.par_value:.2f}"
            )

        share_dilution = 1.0 + b + r
        p_ex = (p_cum - cash_npr + r * self.par_value) / share_dilution
        price_multiplier = p_ex / p_cum
        return float(p_ex), float(price_multiplier), float(share_dilution)

    def adjust(
        self,
        ohlcv_df: pd.DataFrame,
        corporate_actions_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Apply backward corporate-action adjustments across all symbols.

        Args:
            ohlcv_df: Raw daily OHLCV DataFrame containing at least
                ``Date, Symbol, Open, High, Low, Close, Volume``.
            corporate_actions_df: Corporate actions DataFrame containing
                ``Symbol, Book_Closure_Date, Bonus_Pct, Right_Pct, Right_Ratio,
                Cash_Dividend_Pct``.

        Returns:
            New DataFrame preserving raw columns and appending ``Adj_Open``,
            ``Adj_High``, ``Adj_Low``, ``Adj_Close``, ``Adj_Volume``,
            ``Adj_Factor``, ``Share_Dilution_Factor``, and ``Adj_Diff_Pct``.
        """
        self._validate_columns(ohlcv_df, self.REQUIRED_OHLCV_COLS, "ohlcv_df")
        self._validate_columns(
            corporate_actions_df, self.REQUIRED_ACTION_COLS, "corporate_actions_df"
        )

        self.audit_events = []

        df = ohlcv_df.copy()
        df["Date"] = pd.to_datetime(df["Date"]).dt.normalize()
        df["Symbol"] = df["Symbol"].astype(str).str.strip().str.upper()
        df = df.sort_values(["Symbol", "Date"]).reset_index(drop=True)

        actions = corporate_actions_df.copy()
        if not actions.empty:
            actions["Book_Closure_Date"] = pd.to_datetime(
                actions["Book_Closure_Date"]
            ).dt.normalize()
            actions["Symbol"] = actions["Symbol"].astype(str).str.strip().str.upper()

        adj_factors = np.ones(len(df), dtype=np.float64)
        vol_factors = np.ones(len(df), dtype=np.float64)

        actions_by_symbol = (
            {sym: grp for sym, grp in actions.groupby("Symbol")}
            if not actions.empty
            else {}
        )

        for symbol, sym_idx in df.groupby("Symbol", sort=False).groups.items():
            sym_actions = actions_by_symbol.get(symbol)
            if sym_actions is None or sym_actions.empty:
                continue

            idx_array = np.asarray(sym_idx, dtype=np.int64)
            sym_dates = df.loc[idx_array, "Date"].to_numpy()
            sym_closes = df.loc[idx_array, "Close"].to_numpy(dtype=np.float64)

            # Apply in reverse chronological order so each event uses the raw P_cum
            # immediately preceding its Book_Closure_Date and multiplies all prior dates.
            ordered_actions = sym_actions.sort_values("Book_Closure_Date", ascending=False)

            for row in ordered_actions.itertuples(index=False):
                bc_ts = pd.Timestamp(row.Book_Closure_Date)
                pre_mask = sym_dates < np.datetime64(bc_ts)
                if not np.any(pre_mask):
                    # Event happened on or before the first available bar
                    continue

                # Last trading session strictly prior to Book_Closure_Date
                cum_pos = int(np.flatnonzero(pre_mask)[-1])
                p_cum = float(sym_closes[cum_pos])

                bonus_pct = float(row.Bonus_Pct) if pd.notna(row.Bonus_Pct) else 0.0
                right_pct = float(row.Right_Pct) if pd.notna(row.Right_Pct) else 0.0
                right_ratio = str(row.Right_Ratio) if pd.notna(row.Right_Ratio) else "0:0"
                cash_pct = (
                    float(row.Cash_Dividend_Pct) if pd.notna(row.Cash_Dividend_Pct) else 0.0
                )

                if bonus_pct == 0.0 and right_pct == 0.0 and parse_right_ratio(right_ratio) == 0.0 and cash_pct == 0.0:
                    continue

                p_ex, k_price, k_vol = self.compute_event_factors(
                    p_cum=p_cum,
                    bonus_pct=bonus_pct,
                    right_pct=right_pct,
                    right_ratio=right_ratio,
                    cash_dividend_pct=cash_pct,
                )

                affected_global_idx = idx_array[pre_mask]
                adj_factors[affected_global_idx] *= k_price
                vol_factors[affected_global_idx] *= k_vol

                self.audit_events.append(
                    AdjustmentAuditEvent(
                        symbol=str(symbol),
                        book_closure_date=bc_ts.date(),
                        cum_date=pd.Timestamp(sym_dates[cum_pos]).date(),
                        p_cum=p_cum,
                        p_ex_theoretical=p_ex,
                        price_multiplier=k_price,
                        share_dilution_factor=k_vol,
                        bonus_pct=bonus_pct,
                        right_pct=right_pct if right_pct > 0 else parse_right_ratio(right_ratio) * 100.0,
                        cash_dividend_pct=cash_pct,
                    )
                )

        df["Adj_Factor"] = adj_factors
        df["Share_Dilution_Factor"] = vol_factors
        df["Adj_Open"] = np.round(df["Open"].to_numpy(dtype=np.float64) * adj_factors, 4)
        df["Adj_High"] = np.round(df["High"].to_numpy(dtype=np.float64) * adj_factors, 4)
        df["Adj_Low"] = np.round(df["Low"].to_numpy(dtype=np.float64) * adj_factors, 4)
        df["Adj_Close"] = np.round(df["Close"].to_numpy(dtype=np.float64) * adj_factors, 4)
        df["Adj_Volume"] = np.round(df["Volume"].to_numpy(dtype=np.float64) * vol_factors, 2)

        # Recompute daily percentage return from corporate-action-adjusted close
        # and clamp to active NEPSE regime daily circuit band (±10% pre-Apr 20, 2026; ±15% after).
        limit_pct = vectorized_stock_circuit_limit_pct(df["Date"])
        adj_pct = df.groupby("Symbol", sort=False)["Adj_Close"].pct_change() * 100.0
        df["Adj_Diff_Pct"] = np.round(
            np.clip(adj_pct.fillna(0.0).to_numpy(dtype=np.float64), -limit_pct, limit_pct),
            4,
        )

        # Preserve chronological audit order
        self.audit_events.sort(key=lambda e: (e.symbol, e.book_closure_date))
        return df

    @staticmethod
    def _validate_columns(
        df: pd.DataFrame,
        required: tuple[str, ...],
        name: str,
    ) -> None:
        missing = [col for col in required if col not in df.columns]
        if missing:
            raise ValueError(f"{name} is missing required columns: {missing}")
