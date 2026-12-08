"""Realistic 3-Year Synthetic NEPSE Dataset Generator.

Generates standard-schema CSV exports in ``data/raw/`` matching authentic NEPSE
market microstructure so real exports can be swapped in with zero refactoring:
- Sunday–Thursday trading calendar (excluding Fridays/Saturdays & major festival breaks)
- 20 representative NEPSE scrips across 8 sectors + Sector Sub-Indices + NEPSE Index
- Strict ±10% daily price band clamping & circuit-locked illiquidity episodes
- 6 simulated Book Closure corporate action price drops (Bonus, Right, Cash, Multi-event)
- Contract-level Floorsheet data (Brokers 1–90) with embedded institutional whale
  accumulation patterns (Brokers 58, 42, 34, etc.) preceding upward breakouts
- Quarterly fundamentals (incl. BFI NPL%) and NRB monetary policy macro indicators
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from config.nepse_constants import (
    BFI_SECTORS,
    STANDARD_PAR_VALUE_NPR,
    NepseSector,
)
from config.nepse_rules import get_stock_circuit_limit, is_nepse_trading_weekday
from config.settings import Settings, get_settings
from data_pipeline.corporate_actions import CorporateActionAdjuster


@dataclass(frozen=True)
class SyntheticScripSpec:
    """Configuration profile for a representative synthetic NEPSE scrip."""

    symbol: str
    sector: NepseSector
    base_price: float
    daily_vol: float
    avg_daily_volume: int
    beta_market: float
    beta_sector: float
    base_eps: float
    base_book_value: float
    paid_up_capital_npr: float
    base_npl_pct: float | None
    is_thinly_traded: bool = False


WHALE_BROKERS: tuple[int, ...] = (58, 42, 34, 49, 44, 38, 28, 17, 14, 32)
LEAD_WHALES: tuple[int, ...] = (58, 42, 34)

REPRESENTATIVE_SCRIPS: tuple[SyntheticScripSpec, ...] = (
    # Commercial Banks
    SyntheticScripSpec("NABIL", NepseSector.COMMERCIAL_BANKS, 540.0, 0.017, 85_000, 1.05, 0.90, 28.5, 225.0, 27_056_997_000.0, 2.85),
    SyntheticScripSpec("GBIME", NepseSector.COMMERCIAL_BANKS, 235.0, 0.016, 140_000, 1.00, 0.95, 18.2, 165.0, 36_128_770_000.0, 3.65),
    SyntheticScripSpec("SCB", NepseSector.COMMERCIAL_BANKS, 595.0, 0.014, 42_000, 0.85, 0.80, 34.0, 215.0, 9_429_454_000.0, 1.35),
    SyntheticScripSpec("NICA", NepseSector.COMMERCIAL_BANKS, 460.0, 0.021, 95_000, 1.15, 0.90, 24.0, 198.0, 14_917_566_000.0, 3.10),
    # Hydropower
    SyntheticScripSpec("UPPER", NepseSector.HYDROPOWER, 215.0, 0.026, 260_000, 1.25, 1.05, 8.5, 112.0, 21_180_000_000.0, None),
    SyntheticScripSpec("SHPC", NepseSector.HYDROPOWER, 420.0, 0.024, 115_000, 1.10, 0.95, 16.4, 148.0, 7_169_500_000.0, None),
    SyntheticScripSpec("CHCL", NepseSector.HYDROPOWER, 520.0, 0.022, 68_000, 1.05, 0.90, 21.0, 172.0, 7_983_997_000.0, None),
    SyntheticScripSpec("API", NepseSector.HYDROPOWER, 245.0, 0.028, 175_000, 1.20, 1.10, 10.2, 118.0, 5_786_400_000.0, None),
    SyntheticScripSpec("NHPC", NepseSector.HYDROPOWER, 185.0, 0.035, 11_000, 1.30, 1.15, 4.1, 101.0, 2_469_000_000.0, None, is_thinly_traded=True),
    # Life Insurance
    SyntheticScripSpec("NLIC", NepseSector.LIFE_INSURANCE, 680.0, 0.019, 58_000, 1.05, 0.95, 22.0, 185.0, 8_207_966_000.0, None),
    SyntheticScripSpec("LICN", NepseSector.LIFE_INSURANCE, 1120.0, 0.020, 22_000, 0.95, 0.90, 26.5, 210.0, 5_000_000_000.0, None),
    # Non-Life Insurance
    SyntheticScripSpec("NRIC", NepseSector.NON_LIFE_INSURANCE, 760.0, 0.023, 72_000, 1.20, 0.90, 19.5, 175.0, 13_422_187_000.0, None),
    SyntheticScripSpec("SICL", NepseSector.NON_LIFE_INSURANCE, 790.0, 0.021, 34_000, 1.00, 0.95, 27.0, 205.0, 2_923_120_000.0, None),
    # Microfinance
    SyntheticScripSpec("CBBL", NepseSector.MICROFINANCE, 940.0, 0.025, 44_000, 1.15, 1.00, 36.0, 245.0, 3_627_000_000.0, 4.20),
    SyntheticScripSpec("DDBL", NepseSector.MICROFINANCE, 860.0, 0.029, 3_200, 1.10, 1.05, 29.0, 220.0, 1_912_000_000.0, 4.85, is_thinly_traded=True),
    # Manufacturing
    SyntheticScripSpec("SHIVM", NepseSector.MANUFACTURING, 560.0, 0.024, 125_000, 1.20, 1.00, 21.8, 194.0, 5_027_000_000.0, None),
    SyntheticScripSpec("HDL", NepseSector.MANUFACTURING, 1380.0, 0.026, 28_000, 1.15, 0.95, 48.0, 260.0, 2_673_000_000.0, None),
    # Hotels
    SyntheticScripSpec("SHL", NepseSector.HOTELS, 495.0, 0.027, 88_000, 1.10, 1.00, 18.0, 152.0, 932_800_000.0, None),
    SyntheticScripSpec("TRH", NepseSector.HOTELS, 810.0, 0.028, 32_000, 1.05, 1.05, 15.5, 146.0, 1_193_000_000.0, None),
    # Investment
    SyntheticScripSpec("HIDCL", NepseSector.INVESTMENT, 225.0, 0.026, 210_000, 1.25, 1.00, 9.4, 121.0, 22_770_000_000.0, None),
)


@dataclass(frozen=True)
class SimulatedCorpAction:
    """Specification of a simulated NEPSE book-closure corporate action."""

    symbol: str
    book_closure_date: str
    bonus_pct: float
    right_pct: float
    right_ratio: str
    cash_dividend_pct: float


SIMULATED_CORP_ACTIONS: tuple[SimulatedCorpAction, ...] = (
    # Pure Bonus Share
    SimulatedCorpAction("SHIVM", "2024-11-18", 15.0, 0.0, "0:0", 0.0),
    # Combined Bonus + Cash Dividend (classic NEPSE commercial bank AGM)
    SimulatedCorpAction("NABIL", "2024-12-15", 12.0, 0.0, "0:0", 15.0),
    # Sequential second corporate action on NABIL to verify multi-event compounding
    SimulatedCorpAction("NABIL", "2025-12-14", 10.0, 0.0, "0:0", 12.5),
    # 1:1 Right Share (100% right at Rs. 100 par value)
    SimulatedCorpAction("UPPER", "2025-02-10", 0.0, 100.0, "1:1", 0.0),
    # Bonus + Cash on GBIME
    SimulatedCorpAction("GBIME", "2025-11-10", 10.0, 0.0, "0:0", 8.0),
    # High-bonus microfinance AGM
    SimulatedCorpAction("CBBL", "2025-01-19", 20.0, 0.0, "0:0", 10.0),
)


def generate_nepse_trading_dates(start_date: date, end_date: date) -> list[date]:
    """Generate date-aware NEPSE trading days.

    - Pre-April 6, 2026: Sunday–Thursday (closed Friday/Saturday).
    - From April 6, 2026 onward: Monday–Friday (closed Saturday/Sunday).
    - Excludes major Dashain/Tihar festival closures.
    """
    festival_closures = {
        date(2023, 10, 22), date(2023, 10, 23), date(2023, 10, 24), date(2023, 11, 13),
        date(2024, 10, 10), date(2024, 10, 13), date(2024, 10, 14), date(2024, 11, 3),
        date(2025, 10, 1),  date(2025, 10, 2),  date(2025, 10, 5),  date(2025, 10, 21),
        date(2026, 10, 19), date(2026, 10, 20), date(2026, 10, 21), date(2026, 11, 9),
    }
    dates: list[date] = []
    cur = start_date
    while cur <= end_date:
        if is_nepse_trading_weekday(cur) and cur not in festival_closures:
            dates.append(cur)
        cur += timedelta(days=1)
    return dates


class NepseSyntheticDataGenerator:
    """Produces a complete 3+ year synthetic NEPSE dataset in ``data/raw/``."""

    def __init__(
        self,
        raw_data_dir: Path | None = None,
        start_date: date = date(2023, 7, 16),
        end_date: date = date(2026, 11, 30),
        seed: int = 42,
    ) -> None:
        settings: Settings = get_settings()
        self.raw_data_dir = raw_data_dir or settings.raw_data_dir
        self.start_date = start_date
        self.end_date = end_date
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def generate_all(self) -> dict[str, Path]:
        """Generate OHLCV, Sector Indices, Floorsheets, Corporate Actions, Fundamentals & NRB Macro."""
        ohlcv_dir = self.raw_data_dir / "ohlcv"
        floorsheet_dir = self.raw_data_dir / "floorsheet"
        ohlcv_dir.mkdir(parents=True, exist_ok=True)
        floorsheet_dir.mkdir(parents=True, exist_ok=True)

        trading_dates = generate_nepse_trading_dates(self.start_date, self.end_date)
        n_days = len(trading_dates)

        # 1. NRB Monetary Policy & Macro Regime Series
        nrb_df, daily_macro_impulse = self._generate_nrb_macro(trading_dates)
        nrb_path = self.raw_data_dir / "nrb_macro.csv"
        nrb_df.to_csv(nrb_path, index=False)

        # 2. Latent Market & Sector Return Factors
        market_returns, sector_returns = self._generate_market_and_sector_returns(
            n_days, daily_macro_impulse
        )

        # 3. Build Sector Sub-Indices & NEPSE Composite Index
        indices_df = self._build_index_ohlcv(trading_dates, market_returns, sector_returns)
        indices_path = ohlcv_dir / "ohlcv_indices.csv"
        indices_df.to_csv(indices_path, index=False)

        # 4. Schedule Whale Accumulation -> Breakout Episodes & Generate Continuous Equities
        whale_schedule = self._build_whale_schedule(n_days)
        continuous_equities = self._build_equity_ohlcv(
            trading_dates, market_returns, sector_returns, whale_schedule
        )

        # 5. Inject Authentic Book-Closure Price Drops into Raw Equities & Emit corporate_actions.csv
        raw_equities, corp_actions_df = self._inject_corporate_actions(continuous_equities)
        equities_path = ohlcv_dir / "ohlcv_equities.csv"
        raw_equities.to_csv(equities_path, index=False)

        ca_path = self.raw_data_dir / "corporate_actions.csv"
        corp_actions_df.to_csv(ca_path, index=False)

        # 6. Quarterly Fundamentals (with BFI NPL%)
        fundamentals_df = self._generate_fundamentals(trading_dates, raw_equities)
        fund_path = self.raw_data_dir / "fundamentals.csv"
        fundamentals_df.to_csv(fund_path, index=False)

        # 7. Contract-Level Daily Floorsheets Partitioned by Year
        fs_paths = self._generate_floorsheets(
            raw_equities, trading_dates, whale_schedule, floorsheet_dir
        )

        outputs: dict[str, Path] = {
            "equities_ohlcv": equities_path,
            "indices_ohlcv": indices_path,
            "corporate_actions": ca_path,
            "fundamentals": fund_path,
            "nrb_macro": nrb_path,
            "floorsheet_dir": floorsheet_dir,
        }
        for idx, path in enumerate(fs_paths):
            outputs[f"floorsheet_{idx}"] = path
        return outputs

    def _generate_nrb_macro(
        self, trading_dates: list[date]
    ) -> tuple[pd.DataFrame, np.ndarray]:
        """Generate monthly NRB monetary policy series and daily liquidity impulse."""
        monthly_dates = pd.date_range(self.start_date, self.end_date, freq="MS").date
        n_m = len(monthly_dates)
        t = np.linspace(0.0, 2.6 * np.pi, n_m)

        # Realistic Nepali banking cycle: tightening -> easing -> moderate recovery
        interbank = np.clip(4.8 + 1.8 * np.cos(t) + self.rng.normal(0.0, 0.25, n_m), 2.5, 8.5)
        cd_ratio = np.clip(82.5 + 4.2 * np.cos(t + 0.2) + self.rng.normal(0.0, 0.4, n_m), 76.0, 89.5)
        base_rate = np.clip(8.6 + 1.4 * np.cos(t - 0.15) + self.rng.normal(0.0, 0.15, n_m), 6.5, 11.2)
        wa_deposit = np.clip(base_rate - 2.1 + self.rng.normal(0.0, 0.12, n_m), 4.5, 9.0)
        wa_lending = np.clip(base_rate + 2.3 + self.rng.normal(0.0, 0.15, n_m), 8.5, 13.8)

        nrb_df = pd.DataFrame(
            {
                "Date": [d.isoformat() for d in monthly_dates],
                "Interbank_Rate": np.round(interbank, 2),
                "CD_Ratio": np.round(cd_ratio, 2),
                "Base_Rate": np.round(base_rate, 2),
                "WA_Deposit_Rate": np.round(wa_deposit, 2),
                "WA_Lending_Rate": np.round(wa_lending, 2),
            }
        )

        # Interpolate easing impulse (falling interbank/CD ratio is bullish for NEPSE)
        m_ts = np.array([pd.Timestamp(d).value for d in monthly_dates], dtype=np.float64)
        d_ts = np.array([pd.Timestamp(d).value for d in trading_dates], dtype=np.float64)
        interp_cd = np.interp(d_ts, m_ts, cd_ratio)
        daily_impulse = -0.00035 * (interp_cd - 82.5) / 4.0
        return nrb_df, daily_impulse

    def _generate_market_and_sector_returns(
        self,
        n_days: int,
        daily_macro_impulse: np.ndarray,
    ) -> tuple[np.ndarray, dict[NepseSector, np.ndarray]]:
        """Generate regime-switching NEPSE market returns and rotating sector excess returns."""
        t = np.linspace(0.0, 3.2 * np.pi, n_days)
        regime_drift = 0.00055 * np.sin(t) + daily_macro_impulse
        market_ret = np.clip(
            regime_drift + self.rng.normal(0.0, 0.0115, n_days),
            -0.055,
            0.055,
        )

        # Inject realistic NEPSE index circuit breaker events (pre-2026 4%/5% + post-2026 5.3%)
        if n_days > 450:
            market_ret[220] = 0.0435
            market_ret[510] = -0.0520
        if n_days > 780:
            market_ret[760] = 0.0540

        sectors = [
            NepseSector.COMMERCIAL_BANKS,
            NepseSector.HYDROPOWER,
            NepseSector.LIFE_INSURANCE,
            NepseSector.NON_LIFE_INSURANCE,
            NepseSector.MICROFINANCE,
            NepseSector.MANUFACTURING,
            NepseSector.HOTELS,
            NepseSector.INVESTMENT,
        ]
        sector_returns: dict[NepseSector, np.ndarray] = {}
        for idx, sec in enumerate(sectors):
            phase = idx * 0.85
            rotation = 0.0005 * np.sin(t * 1.4 + phase)
            sec_vol = 0.0135 if sec in {NepseSector.HYDROPOWER, NepseSector.MICROFINANCE} else 0.0095
            sec_ret = np.clip(
                0.85 * market_ret + rotation + self.rng.normal(0.0, sec_vol, n_days),
                -0.095,
                0.095,
            )
            sector_returns[sec] = sec_ret

        return market_ret, sector_returns

    def _build_index_ohlcv(
        self,
        trading_dates: list[date],
        market_returns: np.ndarray,
        sector_returns: dict[NepseSector, np.ndarray],
    ) -> pd.DataFrame:
        """Construct OHLCV tables for NEPSE Composite Index and all Sector Sub-Indices."""
        base_levels: dict[NepseSector, float] = {
            NepseSector.NEPSE_INDEX: 2050.0,
            NepseSector.COMMERCIAL_BANKS: 1260.0,
            NepseSector.HYDROPOWER: 2450.0,
            NepseSector.LIFE_INSURANCE: 10800.0,
            NepseSector.NON_LIFE_INSURANCE: 11200.0,
            NepseSector.MICROFINANCE: 3950.0,
            NepseSector.MANUFACTURING: 5600.0,
            NepseSector.HOTELS: 5100.0,
            NepseSector.INVESTMENT: 78.5,
        }

        series_map: dict[NepseSector, np.ndarray] = {
            NepseSector.NEPSE_INDEX: market_returns,
            **sector_returns,
        }

        rows: list[dict[str, object]] = []
        for sec, rets in series_map.items():
            level = base_levels[sec]
            for i, dt in enumerate(trading_dates):
                active_limit = get_stock_circuit_limit(dt)
                r = float(np.clip(rets[i], -active_limit, active_limit))
                prev_close = level
                close = round(prev_close * (1.0 + r), 2)
                open_p = round(prev_close * (1.0 + r * 0.35 + float(self.rng.normal(0.0, 0.002))), 2)
                open_p = max(
                    round(prev_close * (1.0 - active_limit), 2),
                    min(round(prev_close * (1.0 + active_limit), 2), open_p),
                )
                spread = abs(r) * 0.45 + 0.004
                high = round(max(open_p, close) * (1.0 + spread * 0.5), 2)
                low = round(min(open_p, close) * (1.0 - spread * 0.5), 2)
                low = max(0.01, low)

                is_composite = sec == NepseSector.NEPSE_INDEX
                turnover = round(
                    (3.8e9 if is_composite else 4.2e8)
                    * (1.0 + 3.0 * abs(r))
                    * float(self.rng.uniform(0.65, 1.55)),
                    2,
                )
                volume = round(turnover / max(close, 1.0) * (10.0 if is_composite else 1.0), 0)
                diff_pct = round(
                    np.clip((close / prev_close - 1.0) * 100.0, -active_limit * 100.0, active_limit * 100.0),
                    4,
                )

                rows.append(
                    {
                        "Date": dt.isoformat(),
                        "Symbol": sec.value,
                        "Sector": sec.value,
                        "Open": open_p,
                        "High": high,
                        "Low": low,
                        "Close": close,
                        "Volume": volume,
                        "Turnover": turnover,
                        "Diff_Pct": diff_pct,
                    }
                )
                level = close

        return pd.DataFrame(rows)

    def _build_whale_schedule(self, n_days: int) -> dict[str, np.ndarray]:
        """Create per-scrip daily institutional whale accumulation/distribution regimes.

        Returns a dict ``symbol -> array[n_days]`` in ``[-1.0, +1.0]`` where:
        - ``+1.0``: active quiet whale accumulation window (Brokers 58, 42, 34 buying)
        - ``-1.0``: whale distribution window (Brokers 58, 42, 34 offloading)
        - ``0.0``: neutral retail-dominated flow
        """
        schedule: dict[str, np.ndarray] = {}
        for idx, spec in enumerate(REPRESENTATIVE_SCRIPS):
            arr = np.zeros(n_days, dtype=np.float64)
            # Inject 6–8 alternating whale accumulation & distribution cycles per scrip
            cursor = 35 + (idx * 13) % 45
            sign = 1.0
            while cursor + 35 < n_days:
                accum_len = int(self.rng.integers(10, 16))
                arr[cursor : cursor + accum_len] = sign
                cursor += accum_len + int(self.rng.integers(55, 95))
                sign *= -1.0
            schedule[spec.symbol] = arr
        return schedule

    def _build_equity_ohlcv(
        self,
        trading_dates: list[date],
        market_returns: np.ndarray,
        sector_returns: dict[NepseSector, np.ndarray],
        whale_schedule: dict[str, np.ndarray],
    ) -> pd.DataFrame:
        """Generate continuous (pre-corporate-action-drop) equity OHLCV bars."""
        n_days = len(trading_dates)
        rows: list[dict[str, object]] = []

        for spec in REPRESENTATIVE_SCRIPS:
            whale_arr = whale_schedule[spec.symbol]
            sec_ret = sector_returns[spec.sector]

            # Lagged whale accumulation drives forward breakout drift 3–12 trading days later
            breakout_impulse = np.zeros(n_days, dtype=np.float64)
            for lag in range(3, 13):
                breakout_impulse[lag:] += 0.00145 * whale_arr[:-lag]

            price = spec.base_price
            for i, dt in enumerate(trading_dates):
                prev_close = price
                raw_ret = (
                    0.35 * spec.beta_market * market_returns[i]
                    + 0.55 * spec.beta_sector * sec_ret[i]
                    + breakout_impulse[i]
                    + float(self.rng.normal(0.0, spec.daily_vol))
                )

                # Explicit circuit-lock illiquidity episodes using active date's ±10%/±15% band
                active_limit = get_stock_circuit_limit(dt)
                force_circuit_lock = False
                if spec.is_thinly_traded and (i % 73 in {17, 18} or i % 111 == 42):
                    raw_ret = active_limit if (i % 2 == 0) else -active_limit
                    force_circuit_lock = True

                clamped_ret = float(np.clip(raw_ret, -active_limit, active_limit))
                close = round(prev_close * (1.0 + clamped_ret), 2)

                if force_circuit_lock:
                    # Zero-volume or ultra-thin flat-bar circuit lock at active band edge
                    open_p = high = low = close
                    volume = 0.0 if (i % 2 == 0) else float(self.rng.integers(10, 40))
                else:
                    intraday_open_jitter = float(self.rng.normal(0.0, spec.daily_vol * 0.35))
                    open_p = round(
                        np.clip(
                            prev_close * (1.0 + clamped_ret * 0.35 + intraday_open_jitter),
                            prev_close * (1.0 - active_limit),
                            prev_close * (1.0 + active_limit),
                        ),
                        2,
                    )
                    wick_up = abs(float(self.rng.normal(0.0, spec.daily_vol * 0.45)))
                    wick_dn = abs(float(self.rng.normal(0.0, spec.daily_vol * 0.45)))
                    high = round(
                        min(prev_close * (1.0 + active_limit), max(open_p, close) * (1.0 + wick_up)),
                        2,
                    )
                    low = round(
                        max(prev_close * (1.0 - active_limit), min(open_p, close) * (1.0 - wick_dn)),
                        2,
                    )
                    high = max(high, open_p, close)
                    low = min(low, open_p, close)

                    vol_mult = (
                        (1.0 + 18.0 * abs(clamped_ret))
                        * (1.35 if abs(whale_arr[i]) > 0.5 else 1.0)
                        * float(self.rng.lognormal(0.0, 0.38))
                    )
                    volume = float(max(10, int(spec.avg_daily_volume * vol_mult)))

                vwap = (open_p + high + low + close) / 4.0
                turnover = round(volume * vwap, 2)
                diff_pct = round(
                    np.clip((close / prev_close - 1.0) * 100.0, -active_limit * 100.0, active_limit * 100.0),
                    4,
                )

                rows.append(
                    {
                        "Date": dt.isoformat(),
                        "Symbol": spec.symbol,
                        "Sector": spec.sector.value,
                        "Open": open_p,
                        "High": high,
                        "Low": low,
                        "Close": close,
                        "Volume": volume,
                        "Turnover": turnover,
                        "Diff_Pct": diff_pct,
                    }
                )
                price = close

        return pd.DataFrame(rows)

    def _inject_corporate_actions(
        self, continuous_df: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Inject authentic pre-book-closure raw price scaling so raw OHLCV exhibits
        real NEPSE book-closure price drops that ``CorporateActionAdjuster`` reverses.

        Crucially, ``Diff_Pct`` on the book-closure day remains the true economic
        ex-day move (relative to NEPSE's overnight adjusted base price), clamped
        strictly in ``[-10.0, +10.0]``.
        """
        df = continuous_df.copy()
        df["_dt"] = pd.to_datetime(df["Date"]).dt.normalize()
        spec_map = {s.symbol: s for s in REPRESENTATIVE_SCRIPS}

        adjuster = CorporateActionAdjuster(
            par_value=STANDARD_PAR_VALUE_NPR,
            adjust_cash_dividend=True,
        )

        # Invert backward adjustment in REVERSE chronological order (latest event first)
        # so fixed-NPR cash dividends and par-value right-share adjustments are evaluated
        # at the exact historical raw price scale of each Book_Closure_Date.
        ordered = sorted(
            SIMULATED_CORP_ACTIONS,
            key=lambda a: (a.symbol, a.book_closure_date),
            reverse=True,
        )
        ca_rows: list[dict[str, object]] = []

        for action in ordered:
            bc_ts = pd.Timestamp(action.book_closure_date)
            sym_mask = df["Symbol"] == action.symbol
            pre_mask = sym_mask & (df["_dt"] < bc_ts)
            if not pre_mask.any():
                continue

            # Current adjusted-scale close immediately prior to book closure
            cum_idx = df.index[pre_mask][-1]
            p_ex_equiv = float(df.at[cum_idx, "Close"])

            # Solve for exact raw P_cum such that CorporateActionAdjuster maps P_cum -> p_ex_equiv:
            # p_ex = (P_cum - c + r * par) / (1 + b + r)
            # => P_cum = p_ex * (1 + b + r) + c - r * par
            b = action.bonus_pct / 100.0
            r = action.right_pct / 100.0
            c = (action.cash_dividend_pct / 100.0) * STANDARD_PAR_VALUE_NPR
            share_dilution = 1.0 + b + r
            p_cum_raw = p_ex_equiv * share_dilution + c - r * STANDARD_PAR_VALUE_NPR

            # Compute exact forward price multiplier k = p_ex / P_cum_raw
            _, k_price, k_vol = adjuster.compute_event_factors(
                p_cum=p_cum_raw,
                bonus_pct=action.bonus_pct,
                right_pct=action.right_pct,
                right_ratio=action.right_ratio,
                cash_dividend_pct=action.cash_dividend_pct,
            )

            # Un-adjust all bars strictly prior to book_closure_date to recreate raw unadjusted tape
            inv_price = 1.0 / k_price
            inv_vol = 1.0 / k_vol
            for col in ("Open", "High", "Low", "Close"):
                df.loc[pre_mask, col] = np.round(df.loc[pre_mask, col] * inv_price, 2)
            df.loc[pre_mask, "Volume"] = np.round(df.loc[pre_mask, "Volume"] * inv_vol, 0)
            df.loc[pre_mask, "Turnover"] = np.round(
                df.loc[pre_mask, "Volume"] * df.loc[pre_mask, "Close"], 2
            )

            spec = spec_map[action.symbol]
            pe_ratio = round(p_cum_raw / max(spec.base_eps, 1.0), 2)
            ca_rows.append(
                {
                    "Symbol": action.symbol,
                    "Book_Closure_Date": action.book_closure_date,
                    "Bonus_Pct": action.bonus_pct,
                    "Right_Pct": action.right_pct,
                    "Right_Ratio": action.right_ratio,
                    "Cash_Dividend_Pct": action.cash_dividend_pct,
                    "EPS": round(spec.base_eps, 2),
                    "PE_Ratio": pe_ratio,
                    "Book_Value": round(spec.base_book_value, 2),
                }
            )

        df = df.drop(columns=["_dt"])
        ca_df = pd.DataFrame(ca_rows)
        return df, ca_df

    def _generate_fundamentals(
        self,
        trading_dates: list[date],
        raw_equities: pd.DataFrame,
    ) -> pd.DataFrame:
        """Generate quarterly fundamental snapshots aligned to NEPSE reporting months."""
        # Approximate NEPSE quarterly publication anchors (mid-Kartik, mid-Magh, mid-Baisakh, mid-Shrawan)
        quarter_dates = sorted(
            {
                d
                for d in trading_dates
                if (d.month, d.day) in {(8, 15), (11, 15), (2, 14), (5, 14)}
                or (d.month in {2, 5, 8, 11} and 13 <= d.day <= 17)
            }
        )
        # Keep one publication date per (year, quarter_month)
        dedup_quarters: list[date] = []
        seen_ym: set[tuple[int, int]] = set()
        for qd in quarter_dates:
            key = (qd.year, qd.month)
            if key not in seen_ym:
                seen_ym.add(key)
                dedup_quarters.append(qd)

        close_lookup = raw_equities.set_index(["Symbol", "Date"])["Close"].to_dict()
        bfi_values = {s.value for s in BFI_SECTORS}

        rows: list[dict[str, object]] = []
        for spec in REPRESENTATIVE_SCRIPS:
            eps = spec.base_eps
            bv = spec.base_book_value
            npl = spec.base_npl_pct
            paid_up = spec.paid_up_capital_npr

            for qd in dedup_quarters:
                eps = round(max(1.5, eps * (1.0 + float(self.rng.normal(0.012, 0.06)))), 2)
                bv = round(max(100.0, bv * (1.0 + float(self.rng.normal(0.015, 0.025)))), 2)
                if spec.sector.value in bfi_values and npl is not None:
                    npl = round(float(np.clip(npl + self.rng.normal(0.02, 0.18), 0.65, 6.90)), 2)
                else:
                    npl = None

                ltp = float(close_lookup.get((spec.symbol, qd.isoformat()), spec.base_price))
                pe = round(ltp / max(eps, 0.5), 2)
                rows.append(
                    {
                        "Date": qd.isoformat(),
                        "Symbol": spec.symbol,
                        "Sector": spec.sector.value,
                        "EPS": eps,
                        "PE_Ratio": pe,
                        "Book_Value": bv,
                        "Paid_Up_Capital": round(paid_up, 2),
                        "NPL_Pct": npl,
                    }
                )
        return pd.DataFrame(rows)

    def _generate_floorsheets(
        self,
        raw_equities: pd.DataFrame,
        trading_dates: list[date],
        whale_schedule: dict[str, np.ndarray],
        floorsheet_dir: Path,
    ) -> list[Path]:
        """Generate contract-level NEPSE floorsheet CSVs partitioned by calendar year.

        During whale accumulation windows, lead institutional brokers (58, 42, 34)
        and secondary whale brokers dominate the buyer side with larger block sizes
        while retail brokers (remaining IDs 1–90) supply the sell side.
        """
        retail_brokers = np.array([b for b in range(1, 91) if b not in WHALE_BROKERS], dtype=np.int32)
        whale_brokers = np.array(WHALE_BROKERS, dtype=np.int32)
        lead_whales = np.array(LEAD_WHALES, dtype=np.int32)

        date_to_idx = {d.isoformat(): idx for idx, d in enumerate(trading_dates)}

        eq = raw_equities.copy()
        eq["Year"] = pd.to_datetime(eq["Date"]).dt.year
        written_paths: list[Path] = []

        for year, year_df in eq.groupby("Year", sort=True):
            contract_nos: list[str] = []
            dates_col: list[str] = []
            symbols_col: list[str] = []
            buyer_col: list[int] = []
            seller_col: list[int] = []
            qty_col: list[int] = []
            rate_col: list[float] = []
            amt_col: list[float] = []

            seq_counter = 1
            for row in year_df.itertuples(index=False):
                vol = int(row.Volume)
                if vol <= 0:
                    continue

                d_idx = date_to_idx[row.Date]
                whale_state = whale_schedule[row.Symbol][d_idx]

                # 10–18 realistic contracts per active scrip-day (compact yet rich broker distribution)
                n_trades = int(self.rng.integers(10, 19)) if vol >= 500 else max(1, min(4, vol // 10))
                if n_trades <= 0:
                    continue

                # Allocate day volume across trades with Dirichlet weights
                weights = self.rng.dirichlet(np.ones(n_trades) * 1.4)
                qtys = np.maximum(10, np.round(weights * vol / 10.0).astype(np.int64) * 10)
                rates = np.round(
                    self.rng.uniform(row.Low, max(row.High, row.Low + 0.01), size=n_trades), 2
                )

                # Assign buyer & seller broker IDs conditioned on whale accumulation/distribution
                if whale_state > 0.5:
                    # Whale accumulation: Brokers 58, 42, 34 & whale cohort take ~72% of buys
                    is_lead = self.rng.random(n_trades) < 0.48
                    is_whale = self.rng.random(n_trades) < 0.75
                    buyers = np.where(
                        is_lead,
                        self.rng.choice(lead_whales, size=n_trades),
                        np.where(
                            is_whale,
                            self.rng.choice(whale_brokers, size=n_trades),
                            self.rng.choice(retail_brokers, size=n_trades),
                        ),
                    )
                    sellers = self.rng.choice(retail_brokers, size=n_trades)
                    # Whales buy larger blocks
                    qtys = np.where(is_lead, (qtys * 1.5).astype(np.int64), qtys)
                elif whale_state < -0.5:
                    # Whale distribution: whales dominate sell side
                    is_lead = self.rng.random(n_trades) < 0.45
                    is_whale = self.rng.random(n_trades) < 0.72
                    sellers = np.where(
                        is_lead,
                        self.rng.choice(lead_whales, size=n_trades),
                        np.where(
                            is_whale,
                            self.rng.choice(whale_brokers, size=n_trades),
                            self.rng.choice(retail_brokers, size=n_trades),
                        ),
                    )
                    buyers = self.rng.choice(retail_brokers, size=n_trades)
                    qtys = np.where(is_lead, (qtys * 1.4).astype(np.int64), qtys)
                else:
                    buyers = self.rng.integers(1, 91, size=n_trades, dtype=np.int32)
                    sellers = self.rng.integers(1, 91, size=n_trades, dtype=np.int32)

                amounts = np.round(qtys * rates, 2)
                date_compact = str(row.Date).replace("-", "")

                for j in range(n_trades):
                    contract_nos.append(f"{date_compact}{seq_counter:07d}")
                    seq_counter += 1
                    dates_col.append(str(row.Date))
                    symbols_col.append(str(row.Symbol))
                    buyer_col.append(int(buyers[j]))
                    seller_col.append(int(sellers[j]))
                    qty_col.append(int(qtys[j]))
                    rate_col.append(float(rates[j]))
                    amt_col.append(float(amounts[j]))

            out_df = pd.DataFrame(
                {
                    "Contract_No": contract_nos,
                    "Date": dates_col,
                    "Symbol": symbols_col,
                    "Buyer_Broker": buyer_col,
                    "Seller_Broker": seller_col,
                    "Quantity": qty_col,
                    "Rate": rate_col,
                    "Amount": amt_col,
                }
            )
            out_path = floorsheet_dir / f"floorsheet_{year}.csv"
            out_df.to_csv(out_path, index=False)
            written_paths.append(out_path)

        return written_paths


if __name__ == "__main__":
    generator = NepseSyntheticDataGenerator()
    generated = generator.generate_all()
    for name, path in generated.items():
        print(f"[Generated] {name}: {path}")
