"""NEPSE Circuit-Lock Illiquidity Detector & Liquidity Filter Engine.

Implements two critical NEPSE microstructure safeguards:
1. Circuit-Locked Illiquidity Detection:
   Flags scrips pinned at the ±10% daily price band with zero volume (or
   flat-bar extreme illiquidity) where retail orders queue unfilled.
2. Minimum 20-Day Average Turnover Filter:
   Screens out thinly traded hydropower/microfinance scrips prone to high
   slippage before signal generation or portfolio allocation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config.nepse_constants import (
    CIRCUIT_LOCK_TOLERANCE,
    DEFAULT_MIN_20D_AVG_TURNOVER_NPR,
)
from config.nepse_rules import (
    CIRCUIT_BAND_REFORM_DATE,
    LEGACY_INDEX_CIRCUITS,
    REFORM_INDEX_CIRCUITS,
    vectorized_stock_circuit_limit_pct,
)


class NepseLiquidityEngine:
    """Evaluates per-scrip liquidity, circuit-lock regimes, and index halts."""

    def __init__(
        self,
        min_avg_20d_turnover_npr: float = DEFAULT_MIN_20D_AVG_TURNOVER_NPR,
        rolling_window: int = 20,
        circuit_limit_pct: float | None = None,
        circuit_tolerance_pct: float = CIRCUIT_LOCK_TOLERANCE * 100.0,
    ) -> None:
        if min_avg_20d_turnover_npr < 0.0:
            raise ValueError("min_avg_20d_turnover_npr must be non-negative")
        if rolling_window < 5:
            raise ValueError("rolling_window must be >= 5 trading days")

        self.min_avg_20d_turnover_npr = min_avg_20d_turnover_npr
        self.rolling_window = rolling_window
        # When None, resolve date-aware NEPSE regime limits (±10% pre-Apr 20, 2026; ±15% after)
        self.circuit_limit_pct = circuit_limit_pct
        self.circuit_tolerance_pct = circuit_tolerance_pct

    def evaluate_equity_liquidity(self, ohlcv_df: pd.DataFrame) -> pd.DataFrame:
        """Compute rolling liquidity metrics and circuit-lock flags per scrip-day.

        Args:
            ohlcv_df: Daily equity OHLCV DataFrame (adjusted or raw) containing
                ``Date, Symbol, Sector, Open, High, Low, Close, Volume, Turnover,
                Diff_Pct`` (uses ``Adj_Diff_Pct`` if present).

        Returns:
            DataFrame with daily liquidity & circuit-lock diagnostics appended:
            ``Is_Upper_Circuit``, ``Is_Lower_Circuit``, ``Is_Circuit_Locked``,
            ``Avg_20D_Turnover``, ``Avg_20D_Volume``, ``Circuit_Lock_Days_20D``,
            ``Liquidity_Score``, and ``Passes_Liquidity_Filter``.
        """
        df = ohlcv_df.copy()
        df["Date"] = pd.to_datetime(df["Date"]).dt.normalize()
        df = df.sort_values(["Symbol", "Date"]).reset_index(drop=True)

        diff_col = "Adj_Diff_Pct" if "Adj_Diff_Pct" in df.columns else "Diff_Pct"
        if self.circuit_limit_pct is not None:
            active_limits = np.full(len(df), self.circuit_limit_pct, dtype=np.float64)
        else:
            active_limits = vectorized_stock_circuit_limit_pct(df["Date"])
        edge_pct = active_limits - self.circuit_tolerance_pct

        diff_vals = df[diff_col].to_numpy(dtype=np.float64)
        is_upper = diff_vals >= edge_pct
        is_lower = diff_vals <= -edge_pct
        at_circuit = is_upper | is_lower
        df["Daily_Circuit_Limit_Pct"] = active_limits

        # Rolling 20-day baseline metrics (point-in-time, no look-ahead)
        grouped = df.groupby("Symbol", sort=False)
        avg_20d_turnover = grouped["Turnover"].transform(
            lambda s: s.rolling(self.rolling_window, min_periods=1).mean()
        )
        avg_20d_volume = grouped["Volume"].transform(
            lambda s: s.rolling(self.rolling_window, min_periods=1).mean()
        )

        # Flat-bar check (Open == High == Low == Close) combined with ultra-thin volume
        is_flat_bar = (
            np.isclose(df["Open"], df["Close"], rtol=1e-4)
            & np.isclose(df["High"], df["Low"], rtol=1e-4)
        )
        zero_volume = df["Volume"] <= 0.0
        thin_circuit_volume = df["Volume"] <= np.maximum(100.0, 0.10 * avg_20d_volume)

        # Circuit-locked illiquidity: zero volume at ±10%, OR flat bar at ±10% with <=10% avg volume
        is_circuit_locked = at_circuit & (zero_volume | (is_flat_bar & thin_circuit_volume))

        df["Is_Upper_Circuit"] = is_upper.astype(bool)
        df["Is_Lower_Circuit"] = is_lower.astype(bool)
        df["Is_Circuit_Locked"] = is_circuit_locked.astype(bool)
        df["Avg_20D_Turnover"] = np.round(avg_20d_turnover.to_numpy(dtype=np.float64), 2)
        df["Avg_20D_Volume"] = np.round(avg_20d_volume.to_numpy(dtype=np.float64), 2)

        lock_days_20d = df.groupby("Symbol", sort=False)["Is_Circuit_Locked"].transform(
            lambda s: s.astype(int).rolling(self.rolling_window, min_periods=1).sum()
        )
        zero_vol_days_20d = df.groupby("Symbol", sort=False)["Volume"].transform(
            lambda s: (s <= 0.0).astype(int).rolling(self.rolling_window, min_periods=1).sum()
        )
        df["Circuit_Lock_Days_20D"] = lock_days_20d.astype(int)

        # Liquidity score in [0, 100]:
        # - Log-scaled 20D turnover anchored at NPR 1 Lakh (score ~0) to NPR 25 Crore (score ~100)
        # - Penalized by circuit-lock days (-6 pts each) and zero-volume days (-8 pts each)
        log_min = np.log10(100_000.0)        # NPR 1 Lakh
        log_max = np.log10(250_000_000.0)    # NPR 25 Crore
        safe_turnover = np.maximum(df["Avg_20D_Turnover"].to_numpy(dtype=np.float64), 1.0)
        base_score = 100.0 * (np.log10(safe_turnover) - log_min) / (log_max - log_min)
        base_score = np.clip(base_score, 0.0, 100.0)

        penalty = (
            6.0 * df["Circuit_Lock_Days_20D"].to_numpy(dtype=np.float64)
            + 8.0 * zero_vol_days_20d.to_numpy(dtype=np.float64)
        )
        df["Liquidity_Score"] = np.round(np.clip(base_score - penalty, 0.0, 100.0), 2)

        # Hard tradeability filter for signal generation
        df["Passes_Liquidity_Filter"] = (
            (df["Avg_20D_Turnover"] >= self.min_avg_20d_turnover_npr)
            & (~df["Is_Circuit_Locked"])
        ).astype(bool)

        return df

    def build_latest_snapshots(self, evaluated_df: pd.DataFrame) -> list[dict[str, object]]:
        """Extract the latest liquidity snapshot per scrip for relational DB storage."""
        latest = (
            evaluated_df.sort_values(["Symbol", "Date"])
            .groupby("Symbol", as_index=False)
            .tail(1)
        )
        snapshots: list[dict[str, object]] = []
        for row in latest.itertuples(index=False):
            snapshots.append(
                {
                    "symbol": str(row.Symbol),
                    "sector": str(row.Sector),
                    "as_of_date": pd.Timestamp(row.Date).date(),
                    "avg_20d_turnover_npr": float(row.Avg_20D_Turnover),
                    "avg_20d_volume": float(row.Avg_20D_Volume),
                    "circuit_lock_days_20d": int(row.Circuit_Lock_Days_20D),
                    "is_circuit_locked": bool(row.Is_Circuit_Locked),
                    "liquidity_score": float(row.Liquidity_Score),
                    "passes_liquidity_filter": bool(row.Passes_Liquidity_Filter),
                }
            )
        return snapshots

    @staticmethod
    def evaluate_index_circuit_breakers(index_df: pd.DataFrame) -> pd.DataFrame:
        """Flag date-aware NEPSE Index circuit triggers.

        - Pre-April 20, 2026: 4% (HALT_20M), 5% (HALT_40M), 6% (HALT_DAY).
        - From April 20, 2026 onward: 5% (HALT_15M), 8% (HALT_DAY).
        """
        df = index_df.copy()
        dates = pd.to_datetime(df["Date"]).dt.normalize()
        is_reform = (dates >= pd.Timestamp(CIRCUIT_BAND_REFORM_DATE)).to_numpy()
        abs_move = (df["Diff_Pct"].abs() / 100.0).to_numpy(dtype=np.float64)

        halt_status = np.full(len(df), "NONE", dtype=object)

        for tier in sorted(LEGACY_INDEX_CIRCUITS, key=lambda t: t.threshold_pct):
            label = f"HALT_{tier.halt_minutes}M" if tier.halt_minutes is not None else "HALT_DAY"
            halt_status = np.where((~is_reform) & (abs_move >= tier.threshold_pct), label, halt_status)

        for tier in sorted(REFORM_INDEX_CIRCUITS, key=lambda t: t.threshold_pct):
            label = f"HALT_{tier.halt_minutes}M" if tier.halt_minutes is not None else "HALT_DAY"
            halt_status = np.where(is_reform & (abs_move >= tier.threshold_pct), label, halt_status)

        df["Index_Circuit_Status"] = halt_status
        return df
