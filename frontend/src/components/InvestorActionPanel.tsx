"use client";

import React, { useEffect, useMemo, useState } from "react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Clock,
  Info,
  ShieldAlert,
  ShieldCheck,
  Target,
  TrendingUp,
} from "lucide-react";
import {
  calculateInvestmentPlan,
  formatNPR,
  formatNPRDecimal,
  type AdvisorStockDetailResponse,
  type InvestmentPlanResponse,
} from "@/lib/api";

interface InvestorActionPanelProps {
  detail: AdvisorStockDetailResponse | null;
  loading: boolean;
  totalBudget: number;
}

export function InvestorActionPanel({
  detail,
  loading,
  totalBudget,
}: InvestorActionPanelProps) {
  const [useRecommendedShare, setUseRecommendedShare] = useState<boolean>(true);
  const [plan, setPlan] = useState<InvestmentPlanResponse | null>(null);
  const [planLoading, setPlanLoading] = useState<boolean>(false);
  const [showFees, setShowFees] = useState<boolean>(false);

  const stock = detail?.stock ?? null;

  const effectiveBudget = useMemo(() => {
    if (!stock) return totalBudget;
    if (!useRecommendedShare || stock.recommended_max_allocation_pct <= 0) {
      return totalBudget;
    }
    return Math.max(
      1000,
      Math.round((totalBudget * stock.recommended_max_allocation_pct) / 100)
    );
  }, [stock, totalBudget, useRecommendedShare]);

  useEffect(() => {
    if (!stock || effectiveBudget <= 0) {
      setPlan(null);
      return;
    }
    let cancelled = false;
    const timer = setTimeout(async () => {
      setPlanLoading(true);
      try {
        const res = await calculateInvestmentPlan({
          symbol: stock.symbol,
          budget_npr: effectiveBudget,
          entry_price: stock.current_price,
          target_price: stock.target_price,
          stop_loss_price: stock.stop_loss_price,
        });
        if (!cancelled) setPlan(res);
      } catch {
        if (!cancelled) setPlan(null);
      } finally {
        if (!cancelled) setPlanLoading(false);
      }
    }, 180);

    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [stock, effectiveBudget]);

  if (loading || !detail || !stock) {
    return (
      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <div className="animate-pulse space-y-4">
          <div className="h-7 w-40 rounded-lg bg-slate-100" />
          <div className="h-28 rounded-xl bg-slate-100" />
          <div className="h-44 rounded-xl bg-slate-100" />
          <div className="h-24 rounded-xl bg-slate-100" />
        </div>
      </div>
    );
  }

  const actionStyles = {
    BUY: {
      badge: "bg-emerald-600 text-white",
      soft: "border-emerald-200 bg-emerald-50/70",
      label: "BUY NOW",
    },
    WATCH: {
      badge: "bg-amber-500 text-white",
      soft: "border-amber-200 bg-amber-50/70",
      label: "WAIT & WATCH",
    },
    AVOID: {
      badge: "bg-rose-600 text-white",
      soft: "border-rose-200 bg-rose-50/70",
      label: "AVOID",
    },
  }[stock.action];

  const riskBadge = {
    LOW: "bg-emerald-50 text-emerald-700 border-emerald-200",
    MEDIUM: "bg-amber-50 text-amber-700 border-amber-200",
    HIGH: "bg-rose-50 text-rose-700 border-rose-200",
  }[stock.risk_level];

  const riskText = {
    LOW: "Low Risk",
    MEDIUM: "Medium Risk",
    HIGH: "High Risk",
  }[stock.risk_level];

  const chartPrices = detail.price_history.map((p) => p.close);
  const yMin = Math.floor(
    Math.min(...chartPrices, stock.stop_loss_price) * 0.96
  );
  const yMax = Math.ceil(
    Math.max(...chartPrices, stock.target_price) * 1.04
  );

  const isUp = stock.change_1d_pct >= 0;
  const tp = stock.tuned_params;

  return (
    <div className="space-y-4">
      {/* Main Header & Verdict */}
      <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <div className="flex items-center gap-2.5">
              <h2 className="text-xl font-bold tracking-tight text-slate-900">
                {stock.symbol}
              </h2>
              <span
                className={`rounded-full px-3 py-0.5 text-xs font-bold tracking-wide ${actionStyles.badge}`}
              >
                {actionStyles.label}
              </span>
            </div>
            <p className="mt-1 text-sm text-slate-500">
              {stock.sector_label} · {stock.confidence_label}
            </p>
          </div>

          <div className="text-right">
            <div className="text-2xl font-bold tabular-nums text-slate-900">
              {formatNPRDecimal(stock.current_price)}
            </div>
            <div
              className={`text-xs font-semibold tabular-nums ${
                isUp ? "text-emerald-600" : "text-rose-600"
              }`}
            >
              {isUp ? "+" : ""}
              {stock.change_1d_pct.toFixed(2)}% today
            </div>
          </div>
        </div>

        {/* Status Chips */}
        <div className="mt-3 flex flex-wrap gap-2 text-xs">
          <span className={`rounded-full border px-2.5 py-0.5 font-medium ${riskBadge}`}>
            {riskText}
          </span>
          <span
            className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 font-medium ${
              stock.is_investable
                ? "border-slate-200 bg-slate-50 text-slate-700"
                : "border-rose-200 bg-rose-50 text-rose-700"
            }`}
          >
            {stock.is_investable ? (
              <ShieldCheck className="h-3.5 w-3.5 text-emerald-600" />
            ) : (
              <ShieldAlert className="h-3.5 w-3.5 text-rose-600" />
            )}
            {stock.liquidity_label}
          </span>
          {stock.backtest_trades > 0 && (
            <span className="rounded-full border border-sky-200 bg-sky-50 px-2.5 py-0.5 font-medium text-sky-700">
              Past Win Rate: {stock.backtest_win_rate_pct.toFixed(0)}% ({stock.backtest_trades} setups)
            </span>
          )}
        </div>

        <div className={`mt-4 rounded-xl border p-3.5 text-sm text-slate-800 ${actionStyles.soft}`}>
          {stock.one_line_summary}
        </div>

        {/* Simple Price Levels */}
        <div className="mt-4 grid grid-cols-3 gap-2.5">
          <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-3">
            <div className="text-[11px] font-medium text-slate-500">Buy Around</div>
            <div className="mt-0.5 text-sm font-bold tabular-nums text-slate-900">
              {formatNPRDecimal(stock.entry_low)}–{stock.entry_high.toFixed(0)}
            </div>
            <div className="mt-0.5 text-[11px] text-slate-500">
              Hold ~{stock.target_hold_days} days
            </div>
          </div>
          <div className="rounded-xl border border-emerald-200 bg-emerald-50/60 p-3">
            <div className="flex items-center gap-1 text-[11px] font-medium text-emerald-700">
              <Target className="h-3 w-3" /> Sell Goal
            </div>
            <div className="mt-0.5 text-sm font-bold tabular-nums text-emerald-800">
              {formatNPRDecimal(stock.target_price)}
            </div>
            <div className="mt-0.5 text-[11px] font-semibold text-emerald-600">
              +{stock.target_gain_pct.toFixed(1)}% upside
            </div>
          </div>
          <div className="rounded-xl border border-rose-200 bg-rose-50/60 p-3">
            <div className="flex items-center gap-1 text-[11px] font-medium text-rose-700">
              <ShieldAlert className="h-3 w-3" /> Stop-Loss
            </div>
            <div className="mt-0.5 text-sm font-bold tabular-nums text-rose-800">
              {formatNPRDecimal(stock.stop_loss_price)}
            </div>
            <div className="mt-0.5 text-[11px] font-semibold text-rose-600">
              -{stock.stop_loss_pct.toFixed(1)}% max drop
            </div>
          </div>
        </div>
      </div>

      {/* Personalized NPR Trade Calculator */}
      <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-sm font-bold text-slate-900">
            Your Investment Plan in Rs.
          </h3>
          {stock.recommended_max_allocation_pct > 0 && (
            <div className="inline-flex rounded-lg border border-slate-200 bg-slate-50 p-0.5 text-[11px]">
              <button
                type="button"
                onClick={() => setUseRecommendedShare(true)}
                className={`rounded-md px-2.5 py-1 font-medium transition ${
                  useRecommendedShare
                    ? "bg-white text-slate-900 shadow-sm"
                    : "text-slate-500 hover:text-slate-700"
                }`}
              >
                Safe Share ({stock.recommended_max_allocation_pct}%)
              </button>
              <button
                type="button"
                onClick={() => setUseRecommendedShare(false)}
                className={`rounded-md px-2.5 py-1 font-medium transition ${
                  !useRecommendedShare
                    ? "bg-white text-slate-900 shadow-sm"
                    : "text-slate-500 hover:text-slate-700"
                }`}
              >
                Full Budget
              </button>
            </div>
          )}
        </div>

        {!stock.is_investable ? (
          <div className="mt-3 flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 p-3.5 text-xs text-rose-800">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
            <div>
              <span className="font-semibold">Not recommended for investing:</span>{" "}
              {stock.symbol} has very low daily trading volume. Even if it rises on paper,
              selling your shares quickly in NEPSE can be difficult.
            </div>
          </div>
        ) : planLoading && !plan ? (
          <div className="mt-3 h-24 animate-pulse rounded-xl bg-slate-100" />
        ) : plan ? (
          <div className="mt-3 space-y-3">
            <div className="grid grid-cols-2 gap-2.5">
              <div className="rounded-xl bg-slate-50 p-3">
                <div className="text-[11px] text-slate-500">Shares to Buy</div>
                <div className="mt-0.5 text-lg font-bold tabular-nums text-slate-900">
                  {plan.shares.toLocaleString("en-IN")} shares
                </div>
                <div className="text-[11px] text-slate-500">
                  Total cost: {formatNPR(plan.actual_invested_npr)}
                </div>
              </div>
              <div className="rounded-xl bg-slate-50 p-3">
                <div className="text-[11px] text-slate-500">Your Cost per Share (WACC)</div>
                <div className="mt-0.5 text-lg font-bold tabular-nums text-slate-900">
                  {formatNPRDecimal(plan.wacc_per_share)}
                </div>
                <div className="text-[11px] text-slate-500">
                  Includes broker, SEBON &amp; DP
                </div>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-2.5">
              <div className="rounded-xl border border-emerald-200 bg-emerald-50/70 p-3">
                <div className="text-[11px] font-medium text-emerald-700">
                  Estimated Net Profit at Goal
                </div>
                <div className="mt-0.5 text-lg font-bold tabular-nums text-emerald-700">
                  +{formatNPR(plan.expected_net_profit_npr)}
                </div>
                <div className="text-[11px] text-emerald-600">
                  +{plan.expected_net_return_pct.toFixed(1)}% after all fees &amp; CGT
                </div>
              </div>

              <div className="rounded-xl border border-rose-200 bg-rose-50/70 p-3">
                <div className="text-[11px] font-medium text-rose-700">
                  Max Loss if Stop-Loss Hit
                </div>
                <div className="mt-0.5 text-lg font-bold tabular-nums text-rose-700">
                  {formatNPR(plan.max_loss_npr)}
                </div>
                <div className="text-[11px] text-rose-600">
                  {plan.max_loss_pct.toFixed(1)}% protected downside
                </div>
              </div>
            </div>

            {plan.warning_message && (
              <div className="flex items-start gap-2 rounded-xl border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-800">
                <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-600" />
                <span>{plan.warning_message}</span>
              </div>
            )}

            <div className="flex items-center gap-2 text-xs text-slate-500">
              <Clock className="h-3.5 w-3.5 shrink-0 text-slate-400" />
              <span>
                Plan to hold ~{stock.target_hold_days} trading days. Under NEPSE T+2 rules,
                shares arrive in Meroshare after 2 trading days.
              </span>
            </div>

            {/* Collapsible Fee Breakdown */}
            <div className="border-t border-slate-100 pt-2">
              <button
                type="button"
                onClick={() => setShowFees((v) => !v)}
                className="flex w-full items-center justify-between text-xs font-medium text-slate-500 hover:text-slate-700"
              >
                <span>See exact NEPSE broker, SEBON, DP &amp; CGT fees</span>
                {showFees ? (
                  <ChevronUp className="h-3.5 w-3.5" />
                ) : (
                  <ChevronDown className="h-3.5 w-3.5" />
                )}
              </button>
              {showFees && (
                <div className="mt-2 grid grid-cols-2 gap-x-4 gap-y-1 rounded-xl bg-slate-50 p-3 text-xs text-slate-600 tabular-nums">
                  <span>Buy Brokerage:</span>
                  <span className="text-right font-medium text-slate-800">
                    {formatNPRDecimal(plan.buy_brokerage_npr)}
                  </span>
                  <span>Buy SEBON (0.015%):</span>
                  <span className="text-right font-medium text-slate-800">
                    {formatNPRDecimal(plan.buy_sebon_npr)}
                  </span>
                  <span>Buy DP Charge:</span>
                  <span className="text-right font-medium text-slate-800">
                    {formatNPRDecimal(plan.buy_dp_npr)}
                  </span>
                  <span>Est. Sell Fees at Goal:</span>
                  <span className="text-right font-medium text-slate-800">
                    {formatNPRDecimal(plan.sell_fees_at_target_npr)}
                  </span>
                  <span>Est. CGT Tax at Goal:</span>
                  <span className="text-right font-medium text-slate-800">
                    {formatNPRDecimal(plan.cgt_at_target_npr)}
                  </span>
                  <span>Unused Cash Leftover:</span>
                  <span className="text-right font-medium text-slate-800">
                    {formatNPRDecimal(plan.unused_cash_npr)}
                  </span>
                </div>
              )}
            </div>
          </div>
        ) : null}
      </div>

      {/* Simple 90-Day Price Chart */}
      <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="mb-3 flex items-center justify-between">
          <div>
            <h3 className="text-sm font-bold text-slate-900">
              Recent 90-Day Price Trend
            </h3>
            <p className="text-xs text-slate-500">
              Green line = Sell Goal · Red line = Stop-Loss
            </p>
          </div>
          <span className="text-[11px] text-slate-400 tabular-nums">
            Today&apos;s limit: Rs. {detail.active_lower_circuit.toFixed(0)} – {detail.active_upper_circuit.toFixed(0)}
          </span>
        </div>

        <div className="h-48 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <AreaChart
              data={detail.price_history}
              margin={{ top: 8, right: 8, left: 0, bottom: 0 }}
            >
              <defs>
                <linearGradient id="priceFill" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="#059669" stopOpacity={0.18} />
                  <stop offset="95%" stopColor="#059669" stopOpacity={0.0} />
                </linearGradient>
              </defs>
              <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
              <XAxis
                dataKey="date"
                tick={{ fontSize: 10, fill: "#64748b" }}
                tickFormatter={(d: string) => d.slice(5)}
                minTickGap={24}
              />
              <YAxis
                domain={[yMin, yMax]}
                tick={{ fontSize: 10, fill: "#64748b" }}
                width={48}
                tickFormatter={(v: number) => `${Math.round(v)}`}
              />
              <Tooltip
                contentStyle={{
                  backgroundColor: "#ffffff",
                  border: "1px solid #e2e8f0",
                  borderRadius: "10px",
                  fontSize: "12px",
                }}
                formatter={(val: number) => [formatNPRDecimal(val), "Close Price"]}
              />
              <ReferenceLine
                y={stock.target_price}
                stroke="#059669"
                strokeDasharray="4 4"
                strokeWidth={1.5}
              />
              <ReferenceLine
                y={stock.stop_loss_price}
                stroke="#e11d48"
                strokeDasharray="4 4"
                strokeWidth={1.5}
              />
              <Area
                type="monotone"
                dataKey="close"
                stroke="#0f766e"
                strokeWidth={2}
                fill="url(#priceFill)"
                isAnimationActive={false}
              />
            </AreaChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Plain-English Reasons */}
      <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
        <h3 className="text-sm font-bold text-slate-900">Why this rating?</h3>
        <ul className="mt-3 space-y-2.5">
          {stock.reasons.map((r, i) => (
            <li key={i} className="flex items-start gap-2.5 text-sm text-slate-700">
              {r.tone === "POSITIVE" ? (
                <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" />
              ) : (
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-500" />
              )}
              <span>{r.text}</span>
            </li>
          ))}
        </ul>
      </div>

      {/* Best Parameters Found From Past Data */}
      <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="flex items-center gap-2">
          <TrendingUp className="h-4 w-4 text-emerald-600" />
          <h3 className="text-sm font-bold text-slate-900">
            Best Parameters for {stock.symbol} (From Past Data)
          </h3>
        </div>
        <p className="mt-1.5 text-xs leading-relaxed text-slate-600">
          {tp.analyst_note}
        </p>

        <div className="mt-3 grid grid-cols-2 gap-2 text-xs sm:grid-cols-3">
          <div className="rounded-xl bg-slate-50 p-2.5">
            <div className="text-slate-500">Best Hold Period</div>
            <div className="mt-0.5 font-bold text-slate-900">
              {tp.target_hold_days} trading days
            </div>
          </div>
          <div className="rounded-xl bg-slate-50 p-2.5">
            <div className="text-slate-500">Profit Goal / Stop</div>
            <div className="mt-0.5 font-bold text-slate-900">
              +{tp.take_profit_pct.toFixed(1)}% / -{tp.stop_loss_pct.toFixed(1)}%
            </div>
          </div>
          <div className="rounded-xl bg-slate-50 p-2.5">
            <div className="text-slate-500">Max Portfolio Share</div>
            <div className="mt-0.5 font-bold text-slate-900">
              {tp.recommended_max_allocation_pct > 0
                ? `Up to ${tp.recommended_max_allocation_pct}%`
                : "0% (Avoid)"}
            </div>
          </div>
          <div className="rounded-xl bg-slate-50 p-2.5">
            <div className="text-slate-500">Past Setups Tested</div>
            <div className="mt-0.5 font-bold text-slate-900">
              {tp.backtest_trades} trades
            </div>
          </div>
          <div className="rounded-xl bg-slate-50 p-2.5">
            <div className="text-slate-500">Past Win Rate</div>
            <div className="mt-0.5 font-bold text-emerald-700">
              {tp.backtest_trades > 0 ? `${tp.backtest_win_rate_pct.toFixed(0)}%` : "—"}
            </div>
          </div>
          <div className="rounded-xl bg-slate-50 p-2.5">
            <div className="text-slate-500">Avg Net Return / Trade</div>
            <div className="mt-0.5 font-bold text-emerald-700">
              {tp.backtest_trades > 0
                ? `${tp.backtest_avg_net_return_pct >= 0 ? "+" : ""}${tp.backtest_avg_net_return_pct.toFixed(1)}%`
                : "—"}
            </div>
          </div>
        </div>
      </div>

      {/* Simple Company Basics */}
      <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
        <h3 className="text-sm font-bold text-slate-900">Company Basics</h3>
        <p className="mt-1 text-xs text-slate-600">{detail.basics.valuation_note}</p>
        <div className="mt-3 grid grid-cols-2 gap-2 text-xs sm:grid-cols-4">
          <div className="rounded-xl bg-slate-50 p-2.5">
            <div className="text-slate-500">EPS (Earnings)</div>
            <div className="mt-0.5 font-bold tabular-nums text-slate-900">
              {detail.basics.eps !== null ? `Rs. ${detail.basics.eps.toFixed(1)}` : "—"}
            </div>
          </div>
          <div className="rounded-xl bg-slate-50 p-2.5">
            <div className="text-slate-500">P/E Ratio</div>
            <div className="mt-0.5 font-bold tabular-nums text-slate-900">
              {detail.basics.pe_ratio !== null ? `${detail.basics.pe_ratio.toFixed(1)}x` : "—"}
            </div>
          </div>
          <div className="rounded-xl bg-slate-50 p-2.5">
            <div className="text-slate-500">Book Value</div>
            <div className="mt-0.5 font-bold tabular-nums text-slate-900">
              {detail.basics.book_value !== null
                ? `Rs. ${detail.basics.book_value.toFixed(0)}`
                : "—"}
            </div>
          </div>
          <div className="rounded-xl bg-slate-50 p-2.5">
            <div className="text-slate-500">
              {detail.basics.is_bfi ? "Bad Loans (NPL)" : "Price / Book"}
            </div>
            <div className="mt-0.5 font-bold tabular-nums text-slate-900">
              {detail.basics.is_bfi && detail.basics.npl_pct !== null
                ? `${detail.basics.npl_pct.toFixed(2)}%`
                : detail.basics.pb_ratio !== null
                ? `${detail.basics.pb_ratio.toFixed(2)}x`
                : "—"}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
