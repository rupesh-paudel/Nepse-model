"""Event-Driven NEPSE Long-Only Backtesting Engine with T+2 Settlement & Circuit Locks.

Enforces authentic Nepal Stock Exchange (NEPSE) and CDSC/Meroshare microstructure:
- Causal T -> T+1 Open execution with configurable bid-ask slippage
- Strict CDSC T+2 settlement lockout for both purchased shares and sale cash proceeds
- Date-aware circuit-lock execution blocking (pre-Apr 2026 ±10% / post-Apr 2026 ±15%)
- Whole-trade tiered SEBON brokerage, 0.015% SEBON fee, Rs. 25 DP fee, WACC & date-aware CGT
- Inverse-volatility (``Norm_ATR_14``) position sizing, max concurrent slots, Rs. 25K min ticket,
  5-trading-day target hold, and T+2-gated -5% hard stop-loss
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from backtest.costs import InvestorType, compute_buy_costs, compute_sell_costs
from config.nepse_constants import CIRCUIT_LOCK_TOLERANCE, SETTLEMENT_DAYS_T_PLUS
from config.nepse_rules import get_stock_circuit_limit


@dataclass(frozen=True)
class BacktestConfig:
    """Risk, execution, and NEPSE microstructure configuration."""

    initial_capital_npr: float = 1_000_000.0
    min_conviction: float = 70.0
    min_prob_edge: float = 0.15             # P(Bullish) > P(Bearish) + 0.15
    max_concurrent_positions: int = 5
    min_ticket_npr: float = 25_000.0        # Keeps Rs. 25 DP fee < 0.10%
    max_single_position_weight: float = 0.30
    target_hold_trading_days: int = 5
    stop_loss_pct: float = -0.05            # -5% hard stop-loss vs WACC (post T+2)
    slippage_bps: float = 10.0              # 10 bps realistic NEPSE execution slippage
    settlement_days: int = SETTLEMENT_DAYS_T_PLUS
    reference_atr: float = 0.025            # Reference NEPSE daily ATR for inv-vol scaling
    investor_type: InvestorType = InvestorType.INDIVIDUAL
    use_meta_oos_only: bool = True
    allow_bearish_flip_exit: bool = True
    liquidate_at_end: bool = True


@dataclass
class PositionLot:
    """Active long equity holding tracked with Meroshare WACC & CDSC settlement day."""

    symbol: str
    sector: str
    quantity: int
    entry_date: date
    entry_day_idx: int
    entry_fill_price: float
    wacc_per_share: float
    total_cost_basis: float
    settle_day_idx: int
    target_exit_day_idx: int
    buy_brokerage: float
    buy_sebon: float
    buy_dp: float
    buy_slippage_npr: float
    entry_conviction: float
    entry_prob_bull: float
    pending_exit: bool = False
    pending_exit_reason: str = ""


@dataclass(frozen=True)
class PendingBuyOrder:
    """Causal buy order generated at day T close for day T+1 Open execution."""

    symbol: str
    sector: str
    signal_date: date
    conviction_score: float
    prob_bull: float
    prob_bear: float
    norm_atr_14: float


@dataclass(frozen=True)
class PendingSellOrder:
    """Exit order queued for earliest T+2-settled liquid open session."""

    symbol: str
    reason: str
    queued_date: date


@dataclass
class PendingCashSettlement:
    """Cash proceeds from a sell locked in CDSC until ``T_sell + 2`` trading days."""

    settle_day_idx: int
    amount_npr: float
    source_symbol: str


@dataclass
class ExecutionDiagnostics:
    """Counts of NEPSE microstructure blocks and deferrals during simulation."""

    upper_circuit_blocked_buys: int = 0
    lower_circuit_deferred_sells: int = 0
    t2_share_lock_deferrals: int = 0
    insufficient_settled_cash_skips: int = 0
    min_ticket_skips: int = 0


@dataclass
class BacktestResult:
    """Complete daily equity curve, closed trade ledger, and execution diagnostics."""

    config: BacktestConfig
    equity_curve: pd.DataFrame
    trades: pd.DataFrame
    diagnostics: ExecutionDiagnostics
    final_equity_npr: float


def is_bar_upper_circuit_locked(bar: dict[str, object], as_of: date) -> bool:
    """Return True if a scrip bar is upper-circuit-locked under the active NEPSE regime."""
    limit_pct = get_stock_circuit_limit(as_of) * 100.0
    tol_pct = CIRCUIT_LOCK_TOLERANCE * 100.0

    diff_val = float(bar.get("Adj_Diff_Pct", bar.get("Diff_Pct", 0.0)))
    vol = float(bar.get("Volume", 0.0))
    open_p = float(bar.get("Adj_Open", bar.get("Open", 0.0)))
    high_p = float(bar.get("Adj_High", bar.get("High", 0.0)))
    low_p = float(bar.get("Adj_Low", bar.get("Low", 0.0)))
    close_p = float(bar.get("Adj_Close", bar.get("Close", 0.0)))

    at_upper = bool(bar.get("Is_Upper_Circuit", False)) or (diff_val >= limit_pct - tol_pct)
    if not at_upper:
        return False

    explicit_lock = bool(bar.get("Is_Circuit_Locked", False))
    flat_bar = abs(high_p - low_p) <= max(1e-6, close_p * 1e-4) and abs(open_p - close_p) <= max(
        1e-6, close_p * 1e-4
    )
    return explicit_lock or (vol <= 0.0) or flat_bar


def is_bar_lower_circuit_locked(bar: dict[str, object], as_of: date) -> bool:
    """Return True if a scrip bar is lower-circuit-locked under the active NEPSE regime."""
    limit_pct = get_stock_circuit_limit(as_of) * 100.0
    tol_pct = CIRCUIT_LOCK_TOLERANCE * 100.0

    diff_val = float(bar.get("Adj_Diff_Pct", bar.get("Diff_Pct", 0.0)))
    vol = float(bar.get("Volume", 0.0))
    open_p = float(bar.get("Adj_Open", bar.get("Open", 0.0)))
    high_p = float(bar.get("Adj_High", bar.get("High", 0.0)))
    low_p = float(bar.get("Adj_Low", bar.get("Low", 0.0)))
    close_p = float(bar.get("Adj_Close", bar.get("Close", 0.0)))

    at_lower = bool(bar.get("Is_Lower_Circuit", False)) or (diff_val <= -(limit_pct - tol_pct))
    if not at_lower:
        return False

    explicit_lock = bool(bar.get("Is_Circuit_Locked", False))
    flat_bar = abs(high_p - low_p) <= max(1e-6, close_p * 1e-4) and abs(open_p - close_p) <= max(
        1e-6, close_p * 1e-4
    )
    return explicit_lock or (vol <= 0.0) or flat_bar


class NepseBacktestEngine:
    """Simulates long-only NEPSE trading with strict T+2 settlement and circuit rules."""

    def __init__(self, config: BacktestConfig | None = None) -> None:
        self.config = config or BacktestConfig()

    def run(
        self,
        oof_predictions_df: pd.DataFrame,
        ohlcv_adjusted_df: pd.DataFrame,
        nepse_index_df: pd.DataFrame | None = None,
    ) -> BacktestResult:
        """Run causal daily event-driven simulation across out-of-sample predictions.

        Args:
            oof_predictions_df: Walk-forward predictions from Phase 3.
            ohlcv_adjusted_df: Full adjusted OHLCV market tape for execution & MTM.
            nepse_index_df: Optional NEPSE Composite Index series for benchmark tracking.

        Returns:
            ``BacktestResult`` with daily equity curve, closed trades, and diagnostics.
        """
        cfg = self.config
        preds = oof_predictions_df.copy()
        preds["Date"] = pd.to_datetime(preds["Date"]).dt.normalize()
        preds["Symbol"] = preds["Symbol"].astype(str).str.strip().str.upper()

        if cfg.use_meta_oos_only and "Meta_Is_OOS" in preds.columns:
            oos_subset = preds.loc[preds["Meta_Is_OOS"].astype(bool)]
            if not oos_subset.empty:
                preds = oos_subset.copy()

        ohlcv = ohlcv_adjusted_df.copy()
        ohlcv["Date"] = pd.to_datetime(ohlcv["Date"]).dt.normalize()
        ohlcv["Symbol"] = ohlcv["Symbol"].astype(str).str.strip().str.upper()

        if preds.empty:
            raise ValueError("oof_predictions_df contains no rows to backtest.")

        sim_start = preds["Date"].min()
        sim_end = ohlcv["Date"].max()
        market_window = ohlcv.loc[(ohlcv["Date"] >= sim_start) & (ohlcv["Date"] <= sim_end)].copy()
        trading_dates = sorted(market_window["Date"].unique())

        # Fast O(1) lookup tables by (Timestamp, Symbol)
        bars_by_date: dict[pd.Timestamp, dict[str, dict[str, object]]] = {}
        for dt_key, grp in market_window.groupby("Date", sort=False):
            bars_by_date[pd.Timestamp(dt_key)] = {
                str(rec["Symbol"]): rec for rec in grp.to_dict(orient="records")
            }

        preds_by_date: dict[pd.Timestamp, list[dict[str, object]]] = {}
        for dt_key, grp in preds.groupby("Date", sort=False):
            preds_by_date[pd.Timestamp(dt_key)] = grp.to_dict(orient="records")

        # Benchmark lookups
        nepse_close_map: dict[pd.Timestamp, float] = {}
        if nepse_index_df is not None and not nepse_index_df.empty:
            idx_df = nepse_index_df.copy()
            idx_df["Date"] = pd.to_datetime(idx_df["Date"]).dt.normalize()
            if "Symbol" in idx_df.columns:
                nepse_only = idx_df.loc[idx_df["Symbol"].astype(str).str.upper() == "NEPSE"]
                if not nepse_only.empty:
                    idx_df = nepse_only
            nepse_close_map = {
                pd.Timestamp(r.Date): float(r.Close)
                for r in idx_df.sort_values("Date").itertuples(index=False)
            }

        # Portfolio state
        settled_cash: float = float(cfg.initial_capital_npr)
        pending_cash: list[PendingCashSettlement] = []
        positions: dict[str, PositionLot] = {}
        pending_buys: list[PendingBuyOrder] = []
        pending_sells: dict[str, PendingSellOrder] = {}
        last_known_price: dict[str, float] = {}

        diagnostics = ExecutionDiagnostics()
        trade_rows: list[dict[str, object]] = []
        equity_rows: list[dict[str, object]] = []

        cumulative_friction: float = 0.0
        cumulative_brokerage: float = 0.0
        cumulative_sebon: float = 0.0
        cumulative_dp: float = 0.0
        cumulative_cgt: float = 0.0
        cumulative_slippage: float = 0.0
        peak_equity: float = float(cfg.initial_capital_npr)

        slip_frac = cfg.slippage_bps / 10_000.0
        n_dates = len(trading_dates)

        # Equal-weight universe benchmark tracking (normalized to initial capital)
        ew_benchmark_equity = float(cfg.initial_capital_npr)
        prev_day_closes: dict[str, float] = {}
        nepse_base_level: float | None = None

        for day_idx, ts in enumerate(trading_dates):
            cur_date = pd.Timestamp(ts).date()
            day_bars = bars_by_date.get(ts, {})
            is_final_day = day_idx == n_dates - 1

            # Update last known prices for MTM
            for sym, bar in day_bars.items():
                last_known_price[sym] = float(bar.get("Adj_Close", bar.get("Close", 0.0)))

            # ------------------------------------------------------------------
            # STEP 1: Release CDSC T+2 settled cash proceeds into settled_cash
            # ------------------------------------------------------------------
            still_pending_cash: list[PendingCashSettlement] = []
            for item in pending_cash:
                if item.settle_day_idx <= day_idx:
                    settled_cash += item.amount_npr
                else:
                    still_pending_cash.append(item)
            pending_cash = still_pending_cash

            # ------------------------------------------------------------------
            # STEP 2: Execute Pending Sell Orders at Today's Open (- slippage)
            # ------------------------------------------------------------------
            for sym in list(pending_sells.keys()):
                order = pending_sells[sym]
                pos = positions.get(sym)
                if pos is None:
                    del pending_sells[sym]
                    continue

                # Strict CDSC T+2 share settlement enforcement
                if day_idx < pos.settle_day_idx:
                    diagnostics.t2_share_lock_deferrals += 1
                    continue

                bar = day_bars.get(sym)
                if bar is None:
                    continue

                # Lower-circuit-lock check: defer sell until liquidity returns
                if is_bar_lower_circuit_locked(bar, cur_date):
                    diagnostics.lower_circuit_deferred_sells += 1
                    continue

                raw_open = float(bar.get("Adj_Open", bar.get("Open", pos.entry_fill_price)))
                fill_price = raw_open * (1.0 - slip_frac)
                sell_slippage_npr = raw_open * slip_frac * pos.quantity

                sell_cost = compute_sell_costs(
                    quantity=pos.quantity,
                    fill_price=fill_price,
                    wacc_per_share=pos.wacc_per_share,
                    buy_date=pos.entry_date,
                    sell_date=cur_date,
                    investor_type=cfg.investor_type,
                    charge_dp_fee=True,
                )

                # Cash from sale is locked until T_sell + 2 trading days
                pending_cash.append(
                    PendingCashSettlement(
                        settle_day_idx=day_idx + cfg.settlement_days,
                        amount_npr=sell_cost.net_settlement_proceeds,
                        source_symbol=sym,
                    )
                )

                total_brokerage = pos.buy_brokerage + sell_cost.brokerage_fee
                total_sebon = pos.buy_sebon + sell_cost.sebon_fee
                total_dp = pos.buy_dp + sell_cost.dp_fee
                total_cgt = sell_cost.cgt_amount
                total_slip = pos.buy_slippage_npr + sell_slippage_npr
                round_trip_friction = total_brokerage + total_sebon + total_dp + total_cgt

                cumulative_brokerage += sell_cost.brokerage_fee
                cumulative_sebon += sell_cost.sebon_fee
                cumulative_dp += sell_cost.dp_fee
                cumulative_cgt += total_cgt
                cumulative_slippage += sell_slippage_npr
                cumulative_friction += sell_cost.total_friction

                net_ret_pct = (sell_cost.net_realized_pnl / pos.total_cost_basis) * 100.0
                trade_rows.append(
                    {
                        "Symbol": sym,
                        "Sector": pos.sector,
                        "Entry_Date": pos.entry_date.isoformat(),
                        "Exit_Date": cur_date.isoformat(),
                        "Holding_Trading_Days": day_idx - pos.entry_day_idx,
                        "Holding_Calendar_Days": sell_cost.holding_calendar_days,
                        "Quantity": pos.quantity,
                        "Entry_Price": round(pos.entry_fill_price, 4),
                        "Exit_Price": round(fill_price, 4),
                        "WACC": round(pos.wacc_per_share, 4),
                        "Gross_Buy_NPR": round(pos.quantity * pos.entry_fill_price, 2),
                        "Gross_Sell_NPR": round(sell_cost.gross_amount, 2),
                        "Total_Brokerage_NPR": round(total_brokerage, 2),
                        "Total_SEBON_NPR": round(total_sebon, 2),
                        "Total_DP_NPR": round(total_dp, 2),
                        "CGT_Rate": sell_cost.cgt_rate,
                        "CGT_Paid_NPR": round(total_cgt, 2),
                        "Slippage_NPR": round(total_slip, 2),
                        "Total_Friction_NPR": round(round_trip_friction, 2),
                        "Net_PnL_NPR": round(sell_cost.net_realized_pnl, 2),
                        "Net_Return_Pct": round(net_ret_pct, 4),
                        "Entry_Conviction": round(pos.entry_conviction, 2),
                        "Entry_Prob_Bull": round(pos.entry_prob_bull, 4),
                        "Exit_Reason": order.reason,
                    }
                )

                del positions[sym]
                del pending_sells[sym]

            # ------------------------------------------------------------------
            # STEP 3: Execute Pending Buy Orders from T-1 Close at Today's Open
            # ------------------------------------------------------------------
            if pending_buys and not is_final_day:
                free_slots = cfg.max_concurrent_positions - len(positions)
                if free_slots > 0:
                    # Compute current total equity for inverse-volatility target sizing
                    pending_cash_total = sum(p.amount_npr for p in pending_cash)
                    mtm_holdings = sum(
                        pos.quantity * last_known_price.get(s, pos.entry_fill_price)
                        for s, pos in positions.items()
                    )
                    cur_total_equity = settled_cash + pending_cash_total + mtm_holdings

                    # Filter candidates eligible on today's market open
                    eligible_orders: list[tuple[PendingBuyOrder, dict[str, object]]] = []
                    for order in pending_buys:
                        if order.symbol in positions:
                            continue
                        bar = day_bars.get(order.symbol)
                        if bar is None:
                            continue
                        if is_bar_upper_circuit_locked(bar, cur_date):
                            diagnostics.upper_circuit_blocked_buys += 1
                            continue
                        eligible_orders.append((order, bar))

                    # Rank by conviction * directional edge and take up to free_slots
                    eligible_orders.sort(
                        key=lambda pair: pair[0].conviction_score
                        * (pair[0].prob_bull - pair[0].prob_bear),
                        reverse=True,
                    )
                    selected = eligible_orders[:free_slots]

                    for order, bar in selected:
                        if len(positions) >= cfg.max_concurrent_positions:
                            break

                        raw_open = float(bar.get("Adj_Open", bar.get("Open", 0.0)))
                        if raw_open <= 0.0:
                            continue
                        fill_price = raw_open * (1.0 + slip_frac)

                        # Inverse-volatility position weight anchored to reference NEPSE ATR
                        safe_atr = float(np.clip(order.norm_atr_14, 0.010, 0.10))
                        base_slot_weight = 1.0 / float(cfg.max_concurrent_positions)
                        inv_vol_mult = float(np.clip(cfg.reference_atr / safe_atr, 0.55, 1.45))
                        target_weight = min(
                            cfg.max_single_position_weight,
                            base_slot_weight * inv_vol_mult,
                        )
                        target_budget = cur_total_equity * target_weight

                        # Reserve ~0.5% headroom for buy brokerage + SEBON + Rs. 25 DP fee
                        max_affordable_gross = max(0.0, (settled_cash - 30.0) / 1.0045)
                        alloc_gross = min(target_budget, max_affordable_gross)

                        if alloc_gross < cfg.min_ticket_npr:
                            if max_affordable_gross < cfg.min_ticket_npr:
                                diagnostics.insufficient_settled_cash_skips += 1
                            else:
                                diagnostics.min_ticket_skips += 1
                            continue

                        qty = int(np.floor(alloc_gross / fill_price))
                        if qty <= 0 or (qty * fill_price) < cfg.min_ticket_npr:
                            diagnostics.min_ticket_skips += 1
                            continue

                        buy_cost = compute_buy_costs(
                            quantity=qty,
                            fill_price=fill_price,
                            charge_dp_fee=True,
                        )
                        if buy_cost.total_cash_outflow > settled_cash:
                            qty = int(np.floor((settled_cash - 30.0) / (fill_price * 1.0045)))
                            if qty <= 0 or (qty * fill_price) < cfg.min_ticket_npr:
                                diagnostics.insufficient_settled_cash_skips += 1
                                continue
                            buy_cost = compute_buy_costs(
                                quantity=qty,
                                fill_price=fill_price,
                                charge_dp_fee=True,
                            )

                        settled_cash -= buy_cost.total_cash_outflow
                        buy_slippage_npr = raw_open * slip_frac * qty

                        cumulative_brokerage += buy_cost.brokerage_fee
                        cumulative_sebon += buy_cost.sebon_fee
                        cumulative_dp += buy_cost.dp_fee
                        cumulative_slippage += buy_slippage_npr
                        cumulative_friction += buy_cost.total_fees

                        positions[order.symbol] = PositionLot(
                            symbol=order.symbol,
                            sector=order.sector,
                            quantity=qty,
                            entry_date=cur_date,
                            entry_day_idx=day_idx,
                            entry_fill_price=fill_price,
                            wacc_per_share=buy_cost.wacc_per_share,
                            total_cost_basis=buy_cost.total_cash_outflow,
                            settle_day_idx=day_idx + cfg.settlement_days,
                            target_exit_day_idx=day_idx + cfg.target_hold_trading_days,
                            buy_brokerage=buy_cost.brokerage_fee,
                            buy_sebon=buy_cost.sebon_fee,
                            buy_dp=buy_cost.dp_fee,
                            buy_slippage_npr=buy_slippage_npr,
                            entry_conviction=order.conviction_score,
                            entry_prob_bull=order.prob_bull,
                        )

            # Clear executed/unfilled T-1 buy queue (NEPSE day-only validity)
            pending_buys = []

            # ------------------------------------------------------------------
            # STEP 4: Optional End-of-Backtest Mark Liquidation for Clean Accounting
            # ------------------------------------------------------------------
            if is_final_day and cfg.liquidate_at_end and positions:
                for sym in list(positions.keys()):
                    pos = positions[sym]
                    bar = day_bars.get(sym)
                    exit_p = float(bar.get("Adj_Close", pos.entry_fill_price)) if bar else last_known_price.get(sym, pos.entry_fill_price)
                    sell_cost = compute_sell_costs(
                        quantity=pos.quantity,
                        fill_price=exit_p,
                        wacc_per_share=pos.wacc_per_share,
                        buy_date=pos.entry_date,
                        sell_date=cur_date,
                        investor_type=cfg.investor_type,
                        charge_dp_fee=True,
                    )
                    settled_cash += sell_cost.net_settlement_proceeds
                    cumulative_brokerage += sell_cost.brokerage_fee
                    cumulative_sebon += sell_cost.sebon_fee
                    cumulative_dp += sell_cost.dp_fee
                    cumulative_cgt += sell_cost.cgt_amount
                    cumulative_friction += sell_cost.total_friction

                    round_trip_friction = (
                        pos.buy_brokerage
                        + pos.buy_sebon
                        + pos.buy_dp
                        + sell_cost.total_friction
                    )
                    trade_rows.append(
                        {
                            "Symbol": sym,
                            "Sector": pos.sector,
                            "Entry_Date": pos.entry_date.isoformat(),
                            "Exit_Date": cur_date.isoformat(),
                            "Holding_Trading_Days": day_idx - pos.entry_day_idx,
                            "Holding_Calendar_Days": sell_cost.holding_calendar_days,
                            "Quantity": pos.quantity,
                            "Entry_Price": round(pos.entry_fill_price, 4),
                            "Exit_Price": round(exit_p, 4),
                            "WACC": round(pos.wacc_per_share, 4),
                            "Gross_Buy_NPR": round(pos.quantity * pos.entry_fill_price, 2),
                            "Gross_Sell_NPR": round(sell_cost.gross_amount, 2),
                            "Total_Brokerage_NPR": round(pos.buy_brokerage + sell_cost.brokerage_fee, 2),
                            "Total_SEBON_NPR": round(pos.buy_sebon + sell_cost.sebon_fee, 2),
                            "Total_DP_NPR": round(pos.buy_dp + sell_cost.dp_fee, 2),
                            "CGT_Rate": sell_cost.cgt_rate,
                            "CGT_Paid_NPR": round(sell_cost.cgt_amount, 2),
                            "Slippage_NPR": round(pos.buy_slippage_npr, 2),
                            "Total_Friction_NPR": round(round_trip_friction, 2),
                            "Net_PnL_NPR": round(sell_cost.net_realized_pnl, 2),
                            "Net_Return_Pct": round(
                                (sell_cost.net_realized_pnl / pos.total_cost_basis) * 100.0, 4
                            ),
                            "Entry_Conviction": round(pos.entry_conviction, 2),
                            "Entry_Prob_Bull": round(pos.entry_prob_bull, 4),
                            "Exit_Reason": "END_OF_BACKTEST",
                        }
                    )
                    del positions[sym]

            # ------------------------------------------------------------------
            # STEP 5: End-of-Day Mark-to-Market Valuation & Benchmark Tracking
            # ------------------------------------------------------------------
            pending_cash_val = sum(item.amount_npr for item in pending_cash)
            invested_mv = sum(
                pos.quantity * last_known_price.get(s, pos.entry_fill_price)
                for s, pos in positions.items()
            )
            total_equity = settled_cash + pending_cash_val + invested_mv
            peak_equity = max(peak_equity, total_equity)
            drawdown = (total_equity / peak_equity) - 1.0 if peak_equity > 0.0 else 0.0

            # Equal-weight universe benchmark update
            cur_day_closes = {
                s: float(b.get("Adj_Close", b.get("Close", 0.0))) for s, b in day_bars.items()
            }
            if prev_day_closes:
                common = [
                    (cur_day_closes[s] / prev_day_closes[s]) - 1.0
                    for s in cur_day_closes
                    if s in prev_day_closes and prev_day_closes[s] > 0.0
                ]
                if common:
                    ew_benchmark_equity *= 1.0 + float(np.mean(common))
            prev_day_closes = cur_day_closes

            # NEPSE Composite Index benchmark update
            nepse_level = nepse_close_map.get(ts)
            if nepse_level is not None and nepse_level > 0.0:
                if nepse_base_level is None:
                    nepse_base_level = nepse_level
                nepse_bench_equity = cfg.initial_capital_npr * (nepse_level / nepse_base_level)
            else:
                nepse_bench_equity = (
                    equity_rows[-1]["NEPSE_Benchmark_Equity"]
                    if equity_rows
                    else cfg.initial_capital_npr
                )

            equity_rows.append(
                {
                    "Date": ts,
                    "Total_Equity": round(total_equity, 2),
                    "Settled_Cash": round(settled_cash, 2),
                    "Pending_Settlement_Cash": round(pending_cash_val, 2),
                    "Invested_Market_Value": round(invested_mv, 2),
                    "Open_Positions": len(positions),
                    "Drawdown": round(drawdown, 6),
                    "NEPSE_Benchmark_Equity": round(float(nepse_bench_equity), 2),
                    "EW_Benchmark_Equity": round(ew_benchmark_equity, 2),
                    "Cumulative_Friction_NPR": round(cumulative_friction, 2),
                    "Cumulative_Brokerage_NPR": round(cumulative_brokerage, 2),
                    "Cumulative_SEBON_NPR": round(cumulative_sebon, 2),
                    "Cumulative_DP_NPR": round(cumulative_dp, 2),
                    "Cumulative_CGT_NPR": round(cumulative_cgt, 2),
                    "Cumulative_Slippage_NPR": round(cumulative_slippage, 2),
                }
            )

            if is_final_day:
                break

            # ------------------------------------------------------------------
            # STEP 6: End-of-Day Signal & Risk Evaluation -> Queue for T+1 Open
            # ------------------------------------------------------------------
            today_preds = preds_by_date.get(ts, [])
            pred_map = {str(rec["Symbol"]): rec for rec in today_preds}

            # 6A. Evaluate exit triggers for existing holdings (enforced once T+2 settled)
            for sym, pos in positions.items():
                if sym in pending_sells:
                    continue

                cur_close = last_known_price.get(sym, pos.entry_fill_price)
                unrealized_ret = (cur_close - pos.wacc_per_share) / pos.wacc_per_share

                # Shares must be T+2 settled on tomorrow's open (day_idx + 1 >= settle_day_idx)
                is_settled_tomorrow = (day_idx + 1) >= pos.settle_day_idx
                if not is_settled_tomorrow:
                    if unrealized_ret <= cfg.stop_loss_pct:
                        diagnostics.t2_share_lock_deferrals += 1
                    continue

                reason = ""
                if unrealized_ret <= cfg.stop_loss_pct:
                    reason = "STOP_LOSS_5PCT"
                elif (day_idx + 1) >= pos.target_exit_day_idx:
                    reason = "TARGET_5D_HOLD"
                elif cfg.allow_bearish_flip_exit and sym in pred_map:
                    rec = pred_map[sym]
                    p_bear = float(rec.get("Meta_Prob_Bear", 0.0))
                    p_bull = float(rec.get("Meta_Prob_Bull", 0.0))
                    conv = float(rec.get("Conviction_Score", 0.0))
                    if conv >= 65.0 and (p_bear > p_bull + cfg.min_prob_edge):
                        reason = "BEARISH_SIGNAL_FLIP"

                if reason:
                    pending_sells[sym] = PendingSellOrder(
                        symbol=sym,
                        reason=reason,
                        queued_date=cur_date,
                    )

            # 6B. Evaluate new high-conviction bullish entry signals for T+1 Open
            for rec in today_preds:
                sym = str(rec["Symbol"])
                if sym in positions or sym in pending_sells:
                    continue
                conv = float(rec.get("Conviction_Score", 0.0))
                p_bull = float(rec.get("Meta_Prob_Bull", 0.0))
                p_bear = float(rec.get("Meta_Prob_Bear", 0.0))
                pred_label = str(rec.get("Predicted_Label", ""))

                if (
                    pred_label == "BULLISH"
                    and conv >= cfg.min_conviction
                    and (p_bull > p_bear + cfg.min_prob_edge)
                ):
                    pending_buys.append(
                        PendingBuyOrder(
                            symbol=sym,
                            sector=str(rec.get("Sector", "OTHERS")),
                            signal_date=cur_date,
                            conviction_score=conv,
                            prob_bull=p_bull,
                            prob_bear=p_bear,
                            norm_atr_14=float(rec.get("Norm_ATR_14", cfg.reference_atr) or cfg.reference_atr),
                        )
                    )

        equity_df = pd.DataFrame(equity_rows)
        equity_df["Daily_Return"] = equity_df["Total_Equity"].pct_change().fillna(0.0)
        equity_df["NEPSE_Daily_Return"] = (
            equity_df["NEPSE_Benchmark_Equity"].pct_change().fillna(0.0)
        )
        equity_df["EW_Daily_Return"] = equity_df["EW_Benchmark_Equity"].pct_change().fillna(0.0)

        trades_df = pd.DataFrame(trade_rows)
        final_eq = float(equity_df["Total_Equity"].iloc[-1]) if not equity_df.empty else cfg.initial_capital_npr

        return BacktestResult(
            config=cfg,
            equity_curve=equity_df,
            trades=trades_df,
            diagnostics=diagnostics,
            final_equity_npr=final_eq,
        )
