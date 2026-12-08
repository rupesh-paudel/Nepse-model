"""Relative Strength Features: Scrip vs. NEPSE Sector Sub-Index & NEPSE Composite.

Captures stock-level alpha and multi-week NEPSE sector rotation dynamics by
computing strictly causal 5D, 10D, and 20D excess returns against both the
scrip's own Sector Sub-Index (e.g., NABIL vs. BANKING) and the NEPSE Composite
Index.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config.nepse_constants import NepseSector

RELATIVE_STRENGTH_COLUMNS: tuple[str, ...] = (
    "RS_Sector_5D",
    "RS_Sector_10D",
    "RS_Sector_20D",
    "RS_NEPSE_5D",
    "RS_NEPSE_10D",
    "RS_NEPSE_20D",
    "Sector_RS_NEPSE_5D",
    "Sector_RS_NEPSE_20D",
)

HORIZONS: tuple[int, ...] = (5, 10, 20)


def compute_relative_strength_features(
    equity_df: pd.DataFrame,
    sector_indices_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute causal 5D, 10D, and 20D excess returns vs. Sector and NEPSE indices.

    Args:
        equity_df: Equity DataFrame containing ``Date, Symbol, Sector, Adj_Close``.
        sector_indices_df: Index OHLCV DataFrame containing ``Date, Symbol, Close``
            for ``NEPSE`` and all sector sub-indices.

    Returns:
        DataFrame aligned to ``equity_df`` with ``RELATIVE_STRENGTH_COLUMNS`` added.
    """
    eq = equity_df.copy()
    eq["Date"] = pd.to_datetime(eq["Date"]).dt.normalize()
    eq["Sector"] = eq["Sector"].astype(str).str.strip().str.upper()
    eq = eq.sort_values(["Symbol", "Date"]).reset_index(drop=True)

    idx_df = sector_indices_df.copy()
    idx_df["Date"] = pd.to_datetime(idx_df["Date"]).dt.normalize()
    idx_df["Symbol"] = idx_df["Symbol"].astype(str).str.strip().str.upper()
    idx_df = idx_df.sort_values(["Symbol", "Date"]).reset_index(drop=True)

    # Compute backward k-day returns for every index (Sector Sub-Indices + NEPSE Composite)
    for k in HORIZONS:
        idx_df[f"_idx_ret_{k}d"] = idx_df.groupby("Symbol", sort=False)["Close"].pct_change(k)

    # 1. NEPSE Composite Index returns by Date
    nepse_sym = NepseSector.NEPSE_INDEX.value
    nepse_cols = ["Date"] + [f"_idx_ret_{k}d" for k in HORIZONS]
    nepse_rets = (
        idx_df.loc[idx_df["Symbol"] == nepse_sym, nepse_cols]
        .rename(columns={f"_idx_ret_{k}d": f"_nepse_ret_{k}d" for k in HORIZONS})
        .drop_duplicates(subset=["Date"], keep="last")
    )

    # 2. Sector Sub-Index returns by (Date, Sector)
    sec_cols = ["Date", "Symbol"] + [f"_idx_ret_{k}d" for k in HORIZONS]
    sector_rets = (
        idx_df.loc[idx_df["Symbol"] != nepse_sym, sec_cols]
        .rename(
            columns={
                "Symbol": "Sector",
                **{f"_idx_ret_{k}d": f"_sector_ret_{k}d" for k in HORIZONS},
            }
        )
        .drop_duplicates(subset=["Date", "Sector"], keep="last")
    )

    # Compute scrip k-day returns directly from Adj_Close (or reuse existing Ret_kD)
    for k in HORIZONS:
        eq[f"_scrip_ret_{k}d"] = eq.groupby("Symbol", sort=False)["Adj_Close"].pct_change(k)

    # Exact date joins (never look forward!)
    eq = eq.merge(sector_rets, on=["Date", "Sector"], how="left")
    eq = eq.merge(nepse_rets, on="Date", how="left")

    for k in HORIZONS:
        eq[f"RS_Sector_{k}D"] = (
            eq[f"_scrip_ret_{k}d"] - eq[f"_sector_ret_{k}d"]
        ).astype(np.float64)
        eq[f"RS_NEPSE_{k}D"] = (
            eq[f"_scrip_ret_{k}d"] - eq[f"_nepse_ret_{k}d"]
        ).astype(np.float64)

    eq["Sector_RS_NEPSE_5D"] = (eq["_sector_ret_5d"] - eq["_nepse_ret_5d"]).astype(np.float64)
    eq["Sector_RS_NEPSE_20D"] = (eq["_sector_ret_20d"] - eq["_nepse_ret_20d"]).astype(np.float64)

    temp_cols = [c for c in eq.columns if c.startswith("_")]
    return eq.drop(columns=temp_cols)
