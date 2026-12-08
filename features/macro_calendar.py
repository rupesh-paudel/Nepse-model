"""Bikram Sambat Seasonality & Strict Point-in-Time Macro/Fundamental Features.

Implements:
1. Exact Bikram Sambat (BS) Calendar Features via ``nepali_datetime``:
   - Days remaining until Ashadh-end (Nepali fiscal year-end liquidity squeeze).
   - Quarterly financial report publication windows (Baisakh, Shrawan, Kartik, Magh).
   - Dashain / Tihar festival retail cash-withdrawal windows (Ashwin / Kartik).
   - Post-April 2026 NEPSE regulatory regime indicator (±15% / Mon–Fri).
2. Strict Point-in-Time (``merge_asof(..., direction="backward")``) Joins:
   - Quarterly company fundamentals (EPS, PE_Ratio, Book_Value, NPL_Pct + live ratios).
   - Monthly/Quarterly NRB monetary policy metrics (Interbank Rate, CD Ratio, Base Rate,
     Deposit/Lending Rates, MoM deltas, and BFI sensitivity interaction terms).
   Never backfills from future dates, guaranteeing zero look-ahead bias.
"""

from __future__ import annotations

from datetime import date, timedelta

import nepali_datetime
import numpy as np
import pandas as pd

from config.nepse_constants import BFI_SECTORS
from config.nepse_rules import CIRCUIT_BAND_REFORM_DATE

CALENDAR_FEATURE_COLUMNS: tuple[str, ...] = (
    "BS_Month",
    "BS_Month_Sin",
    "BS_Month_Cos",
    "Days_To_Ashadh_End",
    "Is_Ashadh_Squeeze",
    "Is_Quarterly_Report_Window",
    "Days_To_Quarterly_Deadline",
    "Is_Dashain_Tihar_Window",
    "Is_Post_2026_Regime",
)

FUNDAMENTAL_FEATURE_COLUMNS: tuple[str, ...] = (
    "Is_BFI",
    "Fund_EPS",
    "Fund_PE_Ratio",
    "Fund_Book_Value",
    "Fund_Paid_Up_Capital_Cr",
    "Fund_NPL_Pct",
    "Live_PE_Ratio",
    "Live_PB_Ratio",
    "Earnings_Yield",
)

MACRO_FEATURE_COLUMNS: tuple[str, ...] = (
    "NRB_Interbank_Rate",
    "NRB_CD_Ratio",
    "NRB_Base_Rate",
    "NRB_WA_Deposit_Rate",
    "NRB_WA_Lending_Rate",
    "NRB_Interest_Spread",
    "NRB_CD_Ratio_Delta",
    "NRB_Interbank_Delta",
    "NRB_Base_Rate_Delta",
    "BFI_x_CD_Ratio",
    "BFI_x_Interbank_Delta",
)

QUARTERLY_BS_MONTHS: tuple[int, ...] = (1, 4, 7, 10)  # Baisakh, Shrawan, Kartik, Magh


def _bs_calendar_features_for_date(ad_date: date) -> dict[str, float]:
    """Compute exact Bikram Sambat seasonality features for one Gregorian date."""
    bs = nepali_datetime.date.from_datetime_date(ad_date)
    bs_year = bs.year
    bs_month = bs.month
    bs_day = bs.day

    # 1. Exact calendar days to upcoming Ashadh-end (last day of BS month 3)
    ashadh_year = bs_year if bs_month <= 3 else bs_year + 1
    shrawan_1_ad = nepali_datetime.date(ashadh_year, 4, 1).to_datetime_date()
    ashadh_end_ad = shrawan_1_ad - timedelta(days=1)
    days_to_ashadh_end = max(0, (ashadh_end_ad - ad_date).days)
    is_ashadh_squeeze = 1.0 if days_to_ashadh_end <= 25 else 0.0

    # 2. Quarterly reporting windows (Baisakh=1, Shrawan=4, Kartik=7, Magh=10)
    is_q_window = 1.0 if (bs_month in QUARTERLY_BS_MONTHS and 1 <= bs_day <= 25) else 0.0

    # Exact calendar days until next statutory mid-month filing anchor (day 15 of Q months)
    candidates: list[date] = []
    for y_offset in (0, 1):
        for qm in QUARTERLY_BS_MONTHS:
            q_ad = nepali_datetime.date(bs_year + y_offset, qm, 15).to_datetime_date()
            if q_ad >= ad_date:
                candidates.append(q_ad)
    days_to_q_deadline = (min(candidates) - ad_date).days if candidates else 0

    # 3. Dashain / Tihar retail liquidity crunch window (Ashwin 10 through Kartik 22)
    is_festival = (
        1.0
        if ((bs_month == 6 and bs_day >= 10) or (bs_month == 7 and bs_day <= 22))
        else 0.0
    )

    # 4. Cyclical month encoding + 2026 NEPSE regulatory regime indicator
    angle = 2.0 * np.pi * (bs_month - 1) / 12.0
    is_post_2026 = 1.0 if ad_date >= CIRCUIT_BAND_REFORM_DATE else 0.0

    return {
        "BS_Month": float(bs_month),
        "BS_Month_Sin": float(np.sin(angle)),
        "BS_Month_Cos": float(np.cos(angle)),
        "Days_To_Ashadh_End": float(days_to_ashadh_end),
        "Is_Ashadh_Squeeze": is_ashadh_squeeze,
        "Is_Quarterly_Report_Window": is_q_window,
        "Days_To_Quarterly_Deadline": float(days_to_q_deadline),
        "Is_Dashain_Tihar_Window": is_festival,
        "Is_Post_2026_Regime": is_post_2026,
    }


def add_bikram_sambat_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Attach exact Bikram Sambat seasonality features using ``nepali_datetime``."""
    out = df.copy()
    out["Date"] = pd.to_datetime(out["Date"]).dt.normalize()
    unique_dates = sorted(out["Date"].dropna().unique())

    records: list[dict[str, object]] = []
    for ts in unique_dates:
        ad_d = pd.Timestamp(ts).date()
        feats = _bs_calendar_features_for_date(ad_d)
        records.append({"Date": pd.Timestamp(ts), **feats})

    cal_df = pd.DataFrame(records)
    return out.merge(cal_df, on="Date", how="left")


def join_point_in_time_fundamentals(
    equity_df: pd.DataFrame,
    fundamentals_df: pd.DataFrame,
) -> pd.DataFrame:
    """Perform strict backward-only ``merge_asof`` of quarterly fundamentals per scrip.

    Guarantees that on trading date ``t``, only fundamental filings with
    ``filing_date <= t`` are visible (zero future leakage).
    """
    eq = equity_df.copy()
    eq["Date"] = pd.to_datetime(eq["Date"]).dt.normalize()
    eq["Symbol"] = eq["Symbol"].astype(str).str.strip().str.upper()
    eq["Sector"] = eq["Sector"].astype(str).str.strip().str.upper()

    fund = fundamentals_df.copy()
    fund["Date"] = pd.to_datetime(fund["Date"]).dt.normalize()
    fund["Symbol"] = fund["Symbol"].astype(str).str.strip().str.upper()
    fund = (
        fund[["Date", "Symbol", "EPS", "PE_Ratio", "Book_Value", "Paid_Up_Capital", "NPL_Pct"]]
        .drop_duplicates(subset=["Date", "Symbol"], keep="last")
        .rename(
            columns={
                "EPS": "Fund_EPS",
                "PE_Ratio": "Fund_PE_Ratio",
                "Book_Value": "Fund_Book_Value",
                "Paid_Up_Capital": "_paid_up_npr",
                "NPL_Pct": "Fund_NPL_Pct",
            }
        )
    )

    # merge_asof requires global ascending sort on the 'on' key
    eq_sorted = eq.sort_values(["Date", "Symbol"]).reset_index(drop=True)
    fund_sorted = fund.sort_values(["Date", "Symbol"]).reset_index(drop=True)

    merged = pd.merge_asof(
        eq_sorted,
        fund_sorted,
        on="Date",
        by="Symbol",
        direction="backward",
        allow_exact_matches=True,
    )

    bfi_values = {s.value for s in BFI_SECTORS}
    merged["Is_BFI"] = merged["Sector"].isin(bfi_values).astype(np.float64)
    merged["Fund_Paid_Up_Capital_Cr"] = merged["_paid_up_npr"] / 1e7  # NPR Crores
    merged["Fund_NPL_Pct"] = np.where(
        merged["Is_BFI"] > 0.5,
        merged["Fund_NPL_Pct"],
        0.0,
    )

    # Live valuation ratios computed using point-in-time Close & latest known EPS/BV
    price_col = "Close" if "Close" in merged.columns else "Adj_Close"
    price = merged[price_col].astype(np.float64)
    eps_safe = merged["Fund_EPS"].where(merged["Fund_EPS"].abs() > 1e-6, np.nan)
    bv_safe = merged["Fund_Book_Value"].where(merged["Fund_Book_Value"] > 1e-6, np.nan)

    merged["Live_PE_Ratio"] = (price / eps_safe).clip(-200.0, 200.0)
    merged["Live_PB_Ratio"] = (price / bv_safe).clip(0.0, 50.0)
    merged["Earnings_Yield"] = (merged["Fund_EPS"] / (price + 1e-6)).clip(-1.0, 1.0)

    return (
        merged.drop(columns=["_paid_up_npr"])
        .sort_values(["Symbol", "Date"])
        .reset_index(drop=True)
    )


def join_point_in_time_nrb_macro(
    equity_df: pd.DataFrame,
    nrb_macro_df: pd.DataFrame,
) -> pd.DataFrame:
    """Perform strict backward-only ``merge_asof`` of NRB monetary policy metrics.

    Computes period-over-period macro deltas strictly on the sorted NRB series
    prior to joining so future policy announcements never leak backward.
    """
    eq = equity_df.copy()
    eq["Date"] = pd.to_datetime(eq["Date"]).dt.normalize()

    macro = nrb_macro_df.copy()
    macro["Date"] = pd.to_datetime(macro["Date"]).dt.normalize()
    macro = macro.drop_duplicates(subset=["Date"], keep="last").sort_values("Date").reset_index(drop=True)

    macro_clean = pd.DataFrame(
        {
            "Date": macro["Date"],
            "NRB_Interbank_Rate": macro["Interbank_Rate"].astype(np.float64),
            "NRB_CD_Ratio": macro["CD_Ratio"].astype(np.float64),
            "NRB_Base_Rate": macro["Base_Rate"].astype(np.float64),
            "NRB_WA_Deposit_Rate": macro["WA_Deposit_Rate"].astype(np.float64),
            "NRB_WA_Lending_Rate": macro["WA_Lending_Rate"].astype(np.float64),
        }
    )
    macro_clean["NRB_Interest_Spread"] = (
        macro_clean["NRB_WA_Lending_Rate"] - macro_clean["NRB_WA_Deposit_Rate"]
    )
    macro_clean["NRB_CD_Ratio_Delta"] = macro_clean["NRB_CD_Ratio"].diff(1).fillna(0.0)
    macro_clean["NRB_Interbank_Delta"] = macro_clean["NRB_Interbank_Rate"].diff(1).fillna(0.0)
    macro_clean["NRB_Base_Rate_Delta"] = macro_clean["NRB_Base_Rate"].diff(1).fillna(0.0)

    eq_sorted = eq.sort_values(["Date", "Symbol"]).reset_index(drop=True)
    merged = pd.merge_asof(
        eq_sorted,
        macro_clean,
        on="Date",
        direction="backward",
        allow_exact_matches=True,
    )

    # Sector-policy sensitivity interactions (BFIs react sharply to CD ratio & interbank shifts)
    is_bfi = (
        merged["Is_BFI"].to_numpy(dtype=np.float64)
        if "Is_BFI" in merged.columns
        else merged["Sector"].isin({s.value for s in BFI_SECTORS}).astype(np.float64).to_numpy()
    )
    merged["BFI_x_CD_Ratio"] = is_bfi * (merged["NRB_CD_Ratio"] - 80.0)
    merged["BFI_x_Interbank_Delta"] = is_bfi * merged["NRB_Interbank_Delta"]

    return merged.sort_values(["Symbol", "Date"]).reset_index(drop=True)
