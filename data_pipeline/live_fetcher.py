"""Live Official NEPSE Market Data Fetcher (powered by ``nepse-data-api``).

Fetches real Nepal Stock Exchange (NEPSE) market data directly from NEPSE's
official endpoints and writes standard-schema CSVs into ``data/raw/`` so
Phases 1–5 (pipeline, features, ensemble, backtest, advisor UI) run seamlessly
on real, up-to-date NEPSE prices, indices, financials, and floorsheets.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config.nepse_constants import NepseSector
from config.nepse_rules import get_stock_circuit_limit
from config.settings import Settings, get_settings


# Canonical mapping from NEPSE index IDs -> NepseSector symbol codes
NEPSE_INDEX_ID_MAP: dict[int, str] = {
    58: NepseSector.NEPSE_INDEX.value,
    51: NepseSector.COMMERCIAL_BANKS.value,
    55: NepseSector.DEVELOPMENT_BANKS.value,
    60: NepseSector.FINANCE.value,
    64: NepseSector.MICROFINANCE.value,
    54: NepseSector.HYDROPOWER.value,
    65: NepseSector.LIFE_INSURANCE.value,
    59: NepseSector.NON_LIFE_INSURANCE.value,
    56: NepseSector.MANUFACTURING.value,
    52: NepseSector.HOTELS.value,
    67: NepseSector.INVESTMENT.value,
    61: NepseSector.TRADING.value,
    53: NepseSector.OTHERS.value,
}

# Mapping from NEPSE API sectorDescription -> canonical NepseSector code
SECTOR_DESC_TO_CODE: dict[str, str] = {
    "commercial banks": NepseSector.COMMERCIAL_BANKS.value,
    "development banks": NepseSector.DEVELOPMENT_BANKS.value,
    "finance": NepseSector.FINANCE.value,
    "microfinance": NepseSector.MICROFINANCE.value,
    "hydro power": NepseSector.HYDROPOWER.value,
    "hydropower": NepseSector.HYDROPOWER.value,
    "life insurance": NepseSector.LIFE_INSURANCE.value,
    "non life insurance": NepseSector.NON_LIFE_INSURANCE.value,
    "non-life insurance": NepseSector.NON_LIFE_INSURANCE.value,
    "manufacturing and processing": NepseSector.MANUFACTURING.value,
    "hotels and tourism": NepseSector.HOTELS.value,
    "hotels": NepseSector.HOTELS.value,
    "investment": NepseSector.INVESTMENT.value,
    "tradings": NepseSector.TRADING.value,
    "trading": NepseSector.TRADING.value,
    "others": NepseSector.OTHERS.value,
}

# Curated liquid + widely followed real NEPSE stocks across all major sectors
DEFAULT_LIVE_UNIVERSE: tuple[str, ...] = (
    # Commercial Banks
    "NABIL",
    "GBIME",
    "SCB",
    "NICA",
    "EBL",
    "SANIMA",
    # Hydropower
    "UPPER",
    "SHPC",
    "CHCL",
    "API",
    "NHPC",
    "AKPL",
    # Life & Non-Life Insurance
    "NLIC",
    "LICN",
    "NRIC",
    "SICL",
    "HRL",
    # Microfinance
    "CBBL",
    "DDBL",
    # Manufacturing & Hotels
    "SHIVM",
    "HDL",
    "SHL",
    "TRH",
    # Investment, Dev Bank & Others
    "HIDCL",
    "CIT",
    "NIFRA",
    "MNBBL",
    "NTC",
)


@dataclass(frozen=True)
class LiveSyncSummary:
    """Metadata returned after syncing real NEPSE data to ``data/raw/``."""

    source: str
    provider: str
    synced_at: str
    latest_trading_date: str
    nepse_index_latest: float
    symbols_requested: int
    symbols_fetched: int
    equity_ohlcv_rows: int
    index_ohlcv_rows: int
    floorsheet_rows: int
    fundamentals_rows: int
    failed_symbols: list[str]


def _normalize_sector(desc: str | None) -> str:
    if not desc:
        return NepseSector.OTHERS.value
    key = desc.strip().lower()
    return SECTOR_DESC_TO_CODE.get(key, NepseSector.OTHERS.value)


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        if val is None or val == "":
            return default
        f = float(val)
        return f if np.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        if val is None or val == "":
            return default
        return int(float(val))
    except (TypeError, ValueError):
        return default


class NepseLiveDataFetcher:
    """Fetches real NEPSE OHLCV, Indices, Financials, and Floorsheets into ``data/raw/``."""

    META_FILENAME = "data_source_meta.json"

    def __init__(
        self,
        settings: Settings | None = None,
        symbols: tuple[str, ...] = DEFAULT_LIVE_UNIVERSE,
        max_workers: int = 6,
    ) -> None:
        self.settings = settings or get_settings()
        self.symbols = tuple(s.strip().upper() for s in symbols)
        self.max_workers = max_workers

    def meta_path(self) -> Path:
        return self.settings.raw_data_dir / self.META_FILENAME

    @classmethod
    def read_source_meta(cls, raw_data_dir: Path) -> dict[str, Any]:
        """Read ``data_source_meta.json`` or return default demo metadata."""
        path = Path(raw_data_dir) / cls.META_FILENAME
        if not path.exists():
            return {
                "source": "DEMO_MOCK",
                "provider": "Synthetic NEPSE Demo Generator",
                "synced_at": None,
                "latest_trading_date": None,
                "nepse_index_latest": None,
            }
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {
                "source": "DEMO_MOCK",
                "provider": "Unknown",
                "synced_at": None,
                "latest_trading_date": None,
                "nepse_index_latest": None,
            }

    def sync_all(self, include_floorsheet: bool = True) -> LiveSyncSummary:
        """Download real NEPSE data and write clean raw CSVs ready for Phase 1."""
        from nepse_data_api import Nepse

        client = Nepse()
        # Pre-warm auth token & security ID map on main thread before parallel calls
        client.get_nepse_index(use_cache=False)
        company_list = client.get_company_list(use_cache=False) or []
        company_sector_map: dict[str, str] = {
            str(c.get("symbol", "")).strip().upper(): _normalize_sector(c.get("sectorName"))
            for c in company_list
            if c.get("symbol")
        }
        # Warm internal security ID map once so worker threads share it cleanly
        client.get_stock_ohlcv(self.symbols[0], page=1, size=5, use_cache=False)

        # 1. Fetch NEPSE Index + Sector Sub-Indices (1-year history)
        index_rows: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            idx_futures = {
                pool.submit(client.get_index_history, idx_id, None, None, 500, None, False): (
                    idx_id,
                    sym_code,
                )
                for idx_id, sym_code in NEPSE_INDEX_ID_MAP.items()
            }
            for fut in as_completed(idx_futures):
                idx_id, sym_code = idx_futures[fut]
                try:
                    rows = fut.result() or []
                except Exception:
                    rows = []
                for r in rows:
                    bdate = str(r.get("businessDate", "")).strip()
                    close = _safe_float(r.get("closingIndex"))
                    if not bdate or close <= 0.0:
                        continue
                    op = _safe_float(r.get("openIndex"), close)
                    hi = _safe_float(r.get("highIndex"), max(op, close))
                    lo = _safe_float(r.get("lowIndex"), min(op, close))
                    if op <= 0.0:
                        op = close
                    hi = max(hi, op, close)
                    lo = min(lo, op, close) if lo > 0.0 else min(op, close)
                    diff_pct = _safe_float(r.get("percentageChange"), 0.0)
                    dt_obj = pd.Timestamp(bdate).date()
                    lim = get_stock_circuit_limit(dt_obj) * 100.0
                    diff_pct = float(np.clip(diff_pct, -lim, lim))
                    index_rows.append(
                        {
                            "Date": bdate,
                            "Symbol": sym_code,
                            "Sector": sym_code,
                            "Open": round(op, 2),
                            "High": round(hi, 2),
                            "Low": round(lo, 2),
                            "Close": round(close, 2),
                            "Volume": _safe_int(r.get("turnoverVolume"), 0),
                            "Turnover": round(_safe_float(r.get("turnoverValue"), 0.0), 2),
                            "Diff_Pct": round(diff_pct, 2),
                        }
                    )

        if not index_rows:
            raise RuntimeError("Failed to fetch NEPSE index history from official NEPSE API.")

        indices_df = (
            pd.DataFrame(index_rows)
            .drop_duplicates(subset=["Date", "Symbol"], keep="last")
            .sort_values(["Symbol", "Date"])
            .reset_index(drop=True)
        )

        # 2. Fetch Stock OHLCV, Quarterly Financials, and Latest Floorsheet per symbol
        equity_rows: list[dict[str, Any]] = []
        fundamental_rows: list[dict[str, Any]] = []
        floorsheet_rows: list[dict[str, Any]] = []
        fetched_symbols: set[str] = set()
        failed_symbols: list[str] = []

        def _fetch_symbol_bundle(sym: str) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
            eq_out: list[dict[str, Any]] = []
            fund_out: list[dict[str, Any]] = []
            fs_out: list[dict[str, Any]] = []

            raw_ohlcv = client.get_stock_ohlcv(sym, page=1, size=500, use_cache=False) or []
            sector_code = company_sector_map.get(sym, NepseSector.OTHERS.value)

            for r in raw_ohlcv:
                bdate = str(r.get("businessDate", "")).strip()
                close = _safe_float(r.get("closePrice") or r.get("lastTradedPrice"))
                if not bdate or close <= 0.0:
                    continue

                sec_obj = r.get("security") or {}
                comp_obj = sec_obj.get("companyId") or {}
                sec_master = comp_obj.get("sectorMaster") or {}
                if sec_master.get("sectorDescription"):
                    sector_code = _normalize_sector(sec_master.get("sectorDescription"))

                op = _safe_float(r.get("openPrice"), close)
                hi = _safe_float(r.get("highPrice"), max(op, close))
                lo = _safe_float(r.get("lowPrice"), min(op, close))
                if op <= 0.0:
                    op = close
                hi = max(hi, op, close)
                lo = min(lo, op, close) if lo > 0.0 else min(op, close)

                prev_close = _safe_float(r.get("previousDayClosePrice"), 0.0)
                if prev_close > 0.0:
                    diff_pct = ((close - prev_close) / prev_close) * 100.0
                else:
                    diff_pct = 0.0

                dt_obj = pd.Timestamp(bdate).date()
                lim = get_stock_circuit_limit(dt_obj) * 100.0
                diff_pct = float(np.clip(diff_pct, -lim, lim))

                eq_out.append(
                    {
                        "Date": bdate,
                        "Symbol": sym,
                        "Sector": sector_code,
                        "Open": round(op, 2),
                        "High": round(hi, 2),
                        "Low": round(lo, 2),
                        "Close": round(close, 2),
                        "Volume": _safe_int(r.get("totalTradedQuantity"), 0),
                        "Turnover": round(_safe_float(r.get("totalTradedValue"), 0.0), 2),
                        "Diff_Pct": round(diff_pct, 2),
                    }
                )

            # Quarterly Financial Reports (EPS, P/E, Book Value, Paid-Up Capital)
            try:
                reports = client.get_financial_reports(sym, use_cache=False) or []
            except Exception:
                reports = []

            for rep in reports:
                fr = rep.get("fiscalReport") or {}
                docs = rep.get("applicationDocumentDetailsList") or []
                sub_date = ""
                if docs and isinstance(docs, list):
                    sub_date = str(docs[0].get("submittedDate", "")).strip()
                if not sub_date:
                    fy = fr.get("financialYear") or {}
                    sub_date = str(fy.get("fromYear", "")).strip()

                eps = _safe_float(fr.get("epsValue"), np.nan)
                pe = _safe_float(fr.get("peValue"), np.nan)
                bv = _safe_float(fr.get("netWorthPerShare"), np.nan)
                paid_up = _safe_float(fr.get("paidUpCapital"), np.nan)

                if sub_date and np.isfinite(eps) and np.isfinite(bv) and np.isfinite(paid_up) and paid_up > 0.0:
                    if not np.isfinite(pe) or pe == 0.0:
                        latest_p = eq_out[0]["Close"] if eq_out else 100.0
                        pe = round(latest_p / eps, 2) if eps > 0.0 else 0.0
                    fund_out.append(
                        {
                            "Date": sub_date[:10],
                            "Symbol": sym,
                            "Sector": sector_code,
                            "EPS": round(eps, 2),
                            "PE_Ratio": round(pe, 2),
                            "Book_Value": round(bv, 2),
                            "Paid_Up_Capital": round(paid_up, 2),
                            "NPL_Pct": np.nan,
                        }
                    )

            # Latest-day Floorsheet contracts
            if include_floorsheet:
                try:
                    fs_list = client.get_floorsheet(symbol=sym, size=200) or []
                except Exception:
                    fs_list = []

                for c in fs_list:
                    cid = str(c.get("contractId", "")).strip()
                    bdate = str(c.get("businessDate", "")).strip()
                    buyer = _safe_int(c.get("buyerMemberId"), 0)
                    seller = _safe_int(c.get("sellerMemberId"), 0)
                    qty = _safe_int(c.get("contractQuantity"), 0)
                    rate = _safe_float(c.get("contractRate"), 0.0)
                    amt = _safe_float(c.get("contractAmount"), qty * rate)
                    if cid and bdate and buyer > 0 and seller > 0 and qty > 0 and rate > 0.0:
                        fs_out.append(
                            {
                                "Contract_No": cid,
                                "Date": bdate[:10],
                                "Symbol": sym,
                                "Buyer_Broker": buyer,
                                "Seller_Broker": seller,
                                "Quantity": qty,
                                "Rate": round(rate, 2),
                                "Amount": round(amt, 2),
                            }
                        )

            return sym, eq_out, fund_out, fs_out

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            sym_futures = {pool.submit(_fetch_symbol_bundle, sym): sym for sym in self.symbols}
            for fut in as_completed(sym_futures):
                sym = sym_futures[fut]
                try:
                    s_name, eq_out, fund_out, fs_out = fut.result()
                    if eq_out:
                        fetched_symbols.add(s_name)
                        equity_rows.extend(eq_out)
                        fundamental_rows.extend(fund_out)
                        floorsheet_rows.extend(fs_out)
                    else:
                        failed_symbols.append(sym)
                except Exception:
                    failed_symbols.append(sym)

        if not equity_rows:
            raise RuntimeError("Failed to fetch equity OHLCV from official NEPSE API.")

        equities_df = (
            pd.DataFrame(equity_rows)
            .drop_duplicates(subset=["Date", "Symbol"], keep="last")
            .sort_values(["Symbol", "Date"])
            .reset_index(drop=True)
        )

        # 3. Persist cleanly to data/raw/ (replacing stale synthetic CSVs)
        ohlcv_dir = self.settings.raw_ohlcv_dir
        ohlcv_dir.mkdir(parents=True, exist_ok=True)
        # Clear any previously uploaded / mock ohlcv CSVs so only fresh real data lives here
        for old_csv in ohlcv_dir.glob("*.csv"):
            old_csv.unlink()
        indices_df.to_csv(ohlcv_dir / "ohlcv_indices.csv", index=False)
        equities_df.to_csv(ohlcv_dir / "ohlcv_equities.csv", index=False)

        # Clean corporate_actions.csv (avoid applying synthetic mock book-closure factors to real prices)
        ca_cols = [
            "Symbol",
            "Book_Closure_Date",
            "Bonus_Pct",
            "Right_Pct",
            "Right_Ratio",
            "Cash_Dividend_Pct",
            "EPS",
            "PE_Ratio",
            "Book_Value",
        ]
        pd.DataFrame(columns=ca_cols).to_csv(self.settings.corporate_actions_csv, index=False)

        # Fundamentals CSV
        fund_cols = [
            "Date",
            "Symbol",
            "Sector",
            "EPS",
            "PE_Ratio",
            "Book_Value",
            "Paid_Up_Capital",
            "NPL_Pct",
        ]
        if fundamental_rows:
            fund_df = (
                pd.DataFrame(fundamental_rows)
                .drop_duplicates(subset=["Symbol", "Date"], keep="last")
                .sort_values(["Symbol", "Date"])
                .reset_index(drop=True)
            )
        else:
            fund_df = pd.DataFrame(columns=fund_cols)
        fund_df.to_csv(self.settings.fundamentals_csv, index=False)

        # Floorsheet CSV: replace mock yearly files, accumulate real live floorsheets by Contract_No
        fs_dir = self.settings.raw_floorsheet_dir
        fs_dir.mkdir(parents=True, exist_ok=True)
        for mock_fs in fs_dir.glob("floorsheet_20*.csv"):
            mock_fs.unlink()

        live_fs_path = fs_dir / "floorsheet_live.csv"
        fs_cols = [
            "Contract_No",
            "Date",
            "Symbol",
            "Buyer_Broker",
            "Seller_Broker",
            "Quantity",
            "Rate",
            "Amount",
        ]
        if floorsheet_rows:
            new_fs_df = pd.DataFrame(floorsheet_rows)
            if live_fs_path.exists():
                try:
                    prev_fs = pd.read_csv(live_fs_path, dtype={"Contract_No": str})
                    new_fs_df = pd.concat([prev_fs, new_fs_df], ignore_index=True)
                except Exception:
                    pass
            new_fs_df = (
                new_fs_df.drop_duplicates(subset=["Contract_No"], keep="last")
                .sort_values(["Date", "Symbol", "Contract_No"])
                .reset_index(drop=True)
            )
            new_fs_df.to_csv(live_fs_path, index=False)
            total_fs_rows = len(new_fs_df)
        else:
            if not live_fs_path.exists():
                pd.DataFrame(columns=fs_cols).to_csv(live_fs_path, index=False)
            total_fs_rows = 0

        # Ensure NRB macro CSV covers the latest NEPSE date via forward carry if needed
        self._ensure_nrb_macro_current()

        nepse_only = indices_df.loc[indices_df["Symbol"] == NepseSector.NEPSE_INDEX.value].sort_values("Date")
        latest_dt = str(nepse_only.iloc[-1]["Date"])
        latest_idx = float(nepse_only.iloc[-1]["Close"])

        summary = LiveSyncSummary(
            source="LIVE_NEPSE",
            provider="Official NEPSE (nepse-data-api)",
            synced_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            latest_trading_date=latest_dt,
            nepse_index_latest=round(latest_idx, 2),
            symbols_requested=len(self.symbols),
            symbols_fetched=len(fetched_symbols),
            equity_ohlcv_rows=len(equities_df),
            index_ohlcv_rows=len(indices_df),
            floorsheet_rows=total_fs_rows,
            fundamentals_rows=len(fund_df),
            failed_symbols=sorted(failed_symbols),
        )
        self.meta_path().write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")
        return summary

    def _ensure_nrb_macro_current(self) -> None:
        """Ensure ``nrb_macro.csv`` exists and includes a current-month baseline row."""
        macro_path = self.settings.nrb_macro_csv
        if macro_path.exists():
            df = pd.read_csv(macro_path)
            if not df.empty:
                df["Date"] = pd.to_datetime(df["Date"])
                latest = df["Date"].max()
                cur_month = pd.Timestamp(datetime.now().strftime("%Y-%m-01"))
                if latest < cur_month:
                    last_row = df.sort_values("Date").iloc[-1].copy()
                    last_row["Date"] = cur_month
                    df = pd.concat([df, pd.DataFrame([last_row])], ignore_index=True)
                df["Date"] = df["Date"].dt.strftime("%Y-%m-%d")
                df.to_csv(macro_path, index=False)
                return

        macro_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            [
                {
                    "Date": "2025-11-01",
                    "Interbank_Rate": 3.05,
                    "CD_Ratio": 79.40,
                    "Base_Rate": 7.15,
                    "WA_Deposit_Rate": 5.10,
                    "WA_Lending_Rate": 9.35,
                },
                {
                    "Date": datetime.now().strftime("%Y-%m-01"),
                    "Interbank_Rate": 3.00,
                    "CD_Ratio": 79.10,
                    "Base_Rate": 7.05,
                    "WA_Deposit_Rate": 4.95,
                    "WA_Lending_Rate": 9.15,
                },
            ]
        ).to_csv(macro_path, index=False)


def sync_live_nepse_data(settings: Settings | None = None) -> LiveSyncSummary:
    """Convenience entrypoint to pull live NEPSE data into ``data/raw/``."""
    return NepseLiveDataFetcher(settings=settings).sync_all(include_floorsheet=True)


if __name__ == "__main__":
    res = sync_live_nepse_data()
    print(json.dumps(asdict(res), indent=2))
