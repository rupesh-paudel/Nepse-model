"use client";

import React, { useEffect, useState } from "react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Calculator, RefreshCw, Sliders } from "lucide-react";
import {
  formatNPR,
  simulateBacktest,
  type BacktestSimulateResponse,
} from "@/lib/api";

export function BacktestLab() {
  const [minConviction, setMinConviction] = useState<number>(70);
  const [maxPositions, setMaxPositions] = useState<number>(5);
  const [initialCapital, setInitialCapital] = useState<number>(1_000_000);
  const [result, setResult] = useState<BacktestSimulateResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const timer = setTimeout(async () => {
      setLoading(true);
      setError(null);
      try {
        const res = await simulateBacktest({
          min_conviction: minConviction,
          max_positions: maxPositions,
          initial_capital: initialCapital,
        });
        setResult(res);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Simulation failed");
      } finally {
        setLoading(false);
      }
    }, 250);

    return () => clearTimeout(timer);
  }, [minConviction, maxPositions, initialCapital]);

  return (
    <section className="rounded-xl border border-slate-800/90 bg-[#0d1321] p-4">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3 border-b border-slate-800/80 pb-3">
        <div className="flex items-center gap-2">
          <Calculator className="h-4 w-4 text-emerald-400" />
          <h2 className="text-sm font-semibold tracking-wide text-slate-100">
            INTERACTIVE NEPSE T+2 BACKTEST & FRICTION LAB
          </h2>
          {loading && (
            <RefreshCw className="h-3.5 w-3.5 animate-spin text-sky-400" />
          )}
        </div>

        {/* Live Strategy Controls */}
        <div className="flex flex-wrap items-center gap-4 text-xs">
          <label className="flex items-center gap-2 rounded-lg border border-slate-800 bg-slate-950/70 px-3 py-1.5">
            <Sliders className="h-3.5 w-3.5 text-sky-400" />
            <span className="text-slate-400">Conviction ≥</span>
            <input
              type="range"
              min={50}
              max={80}
              step={2}
              value={minConviction}
              onChange={(e) => setMinConviction(Number(e.target.value))}
              className="w-24 accent-emerald-400"
            />
            <span className="w-6 text-right font-mono font-bold text-emerald-300">
              {minConviction}
            </span>
          </label>

          <label className="flex items-center gap-2 rounded-lg border border-slate-800 bg-slate-950/70 px-3 py-1.5">
            <span className="text-slate-400">Max Slots:</span>
            <input
              type="range"
              min={1}
              max={10}
              step={1}
              value={maxPositions}
              onChange={(e) => setMaxPositions(Number(e.target.value))}
              className="w-20 accent-sky-400"
            />
            <span className="w-5 text-right font-mono font-bold text-sky-300">
              {maxPositions}
            </span>
          </label>

          <select
            value={initialCapital}
            onChange={(e) => setInitialCapital(Number(e.target.value))}
            className="rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1.5 font-mono text-xs text-slate-200 focus:border-sky-500 focus:outline-none"
          >
            <option value={500_000}>Rs. 5,00,000</option>
            <option value={1_000_000}>Rs. 10,00,000</option>
            <option value={2_500_000}>Rs. 25,00,000</option>
            <option value={5_000_000}>Rs. 50,00,000</option>
            <option value={10_000_000}>Rs. 1,00,00,000</option>
          </select>
        </div>
      </div>

      {error && (
        <div className="mb-3 rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">
          {error}
        </div>
      )}

      {result && (
        <>
          {/* KPI Strip */}
          <div className="mb-4 grid grid-cols-2 gap-2.5 sm:grid-cols-3 lg:grid-cols-6">
            <div className="rounded-lg border border-slate-800 bg-[#080d18] p-3">
              <div className="text-[10px] uppercase tracking-wider text-slate-400">
                Net Return (CAGR)
              </div>
              <div
                className={`mt-1 font-mono text-lg font-bold tabular-nums ${
                  result.strategy.total_return_pct >= 0
                    ? "text-emerald-400"
                    : "text-rose-400"
                }`}
              >
                {result.strategy.total_return_pct >= 0 ? "+" : ""}
                {result.strategy.total_return_pct.toFixed(2)}%
              </div>
              <div className="font-mono text-[10px] text-slate-400">
                CAGR {result.strategy.cagr_pct >= 0 ? "+" : ""}
                {result.strategy.cagr_pct.toFixed(2)}% · Alpha{" "}
                <span className="text-sky-300">
                  {result.alpha_cagr_vs_nepse_pct >= 0 ? "+" : ""}
                  {result.alpha_cagr_vs_nepse_pct.toFixed(1)}%
                </span>
              </div>
            </div>

            <div className="rounded-lg border border-slate-800 bg-[#080d18] p-3">
              <div className="text-[10px] uppercase tracking-wider text-slate-400">
                Sharpe / Sortino
              </div>
              <div className="mt-1 font-mono text-lg font-bold tabular-nums text-sky-300">
                {result.strategy.sharpe_ratio.toFixed(2)}
              </div>
              <div className="font-mono text-[10px] text-slate-400">
                Sortino {result.strategy.sortino_ratio.toFixed(2)} vs NEPSE{" "}
                {result.nepse_benchmark.sharpe_ratio.toFixed(2)}
              </div>
            </div>

            <div className="rounded-lg border border-slate-800 bg-[#080d18] p-3">
              <div className="text-[10px] uppercase tracking-wider text-slate-400">
                Max Drawdown
              </div>
              <div className="mt-1 font-mono text-lg font-bold tabular-nums text-rose-400">
                {result.strategy.max_drawdown_pct.toFixed(2)}%
              </div>
              <div className="font-mono text-[10px] text-slate-400">
                NEPSE B&H {result.nepse_benchmark.max_drawdown_pct.toFixed(2)}%
              </div>
            </div>

            <div className="rounded-lg border border-slate-800 bg-[#080d18] p-3">
              <div className="text-[10px] uppercase tracking-wider text-slate-400">
                Win Rate / Trades
              </div>
              <div className="mt-1 font-mono text-lg font-bold tabular-nums text-emerald-300">
                {result.win_rate_pct.toFixed(1)}%
              </div>
              <div className="font-mono text-[10px] text-slate-400">
                {result.total_trades} closed · Avg {result.avg_holding_trading_days.toFixed(1)}d
              </div>
            </div>

            <div className="rounded-lg border border-slate-800 bg-[#080d18] p-3">
              <div className="text-[10px] uppercase tracking-wider text-slate-400">
                Profit Factor
              </div>
              <div className="mt-1 font-mono text-lg font-bold tabular-nums text-slate-100">
                {result.profit_factor.toFixed(2)}
              </div>
              <div className="font-mono text-[10px] text-slate-400">
                W +{result.avg_win_pct.toFixed(1)}% / L {result.avg_loss_pct.toFixed(1)}%
              </div>
            </div>

            <div className="rounded-lg border border-amber-500/30 bg-amber-500/5 p-3">
              <div className="text-[10px] uppercase tracking-wider text-amber-300">
                Total Friction Drag
              </div>
              <div className="mt-1 font-mono text-lg font-bold tabular-nums text-amber-200">
                {formatNPR(result.friction.total_friction_npr)}
              </div>
              <div className="font-mono text-[10px] text-amber-300/80">
                {result.friction.friction_drag_pct_of_initial.toFixed(2)}% of capital
              </div>
            </div>
          </div>

          {/* Equity Curve Chart + Itemized Friction Breakdown */}
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
            <div className="rounded-lg border border-slate-800/80 bg-[#080d18] p-3 lg:col-span-8">
              <div className="mb-2 flex items-center justify-between text-xs">
                <span className="font-medium text-slate-200">
                  Net-of-Fee Strategy Equity Curve vs. NEPSE Index Buy & Hold
                </span>
                <span className="font-mono text-[11px] text-slate-400">
                  {result.start_date} → {result.end_date} ({result.trading_days} days)
                </span>
              </div>
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={result.equity_curve}>
                    <defs>
                      <linearGradient id="stratFill" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="5%" stopColor="#10b981" stopOpacity={0.32} />
                        <stop offset="95%" stopColor="#10b981" stopOpacity={0.0} />
                      </linearGradient>
                    </defs>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis
                      dataKey="date"
                      tick={{ fill: "#64748b", fontSize: 10 }}
                      minTickGap={35}
                    />
                    <YAxis
                      tick={{ fill: "#64748b", fontSize: 10 }}
                      tickFormatter={(v: number) => `${(v / 100_000).toFixed(1)}L`}
                      width={48}
                    />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#0d1321",
                        borderColor: "#334155",
                        fontSize: "11px",
                      }}
                      formatter={(val: number) => formatNPR(val)}
                    />
                    <Area
                      type="monotone"
                      dataKey="strategy_equity"
                      name="NEPSE Quant (Net)"
                      stroke="#10b981"
                      strokeWidth={2}
                      fill="url(#stratFill)"
                    />
                    <Line
                      type="monotone"
                      dataKey="nepse_benchmark_equity"
                      name="NEPSE Index B&H"
                      stroke="#f43f5e"
                      strokeWidth={1.6}
                      dot={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="ew_benchmark_equity"
                      name="Equal-Weight Universe"
                      stroke="#64748b"
                      strokeWidth={1.2}
                      strokeDasharray="4 4"
                      dot={false}
                    />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Itemized NEPSE Friction & Execution Ledger */}
            <div className="flex flex-col justify-between rounded-lg border border-slate-800/80 bg-[#080d18] p-4 lg:col-span-4">
              <div>
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
                  Itemized NEPSE Friction & Tax Drag
                </h3>
                <p className="mt-0.5 text-[11px] text-slate-400">
                  Whole-trade SEBON slabs, CDSC DP & date-aware CGT
                </p>

                <div className="mt-3 space-y-2.5 font-mono text-xs tabular-nums">
                  <div className="flex justify-between border-b border-slate-800/70 pb-1.5">
                    <span className="text-slate-400">Tiered Brokerage (0.24%–0.36%)</span>
                    <span className="text-slate-100">
                      {formatNPR(result.friction.total_brokerage_npr)}
                    </span>
                  </div>
                  <div className="flex justify-between border-b border-slate-800/70 pb-1.5">
                    <span className="text-slate-400">SEBON Regulatory Fee (0.015%)</span>
                    <span className="text-slate-100">
                      {formatNPR(result.friction.total_sebon_npr)}
                    </span>
                  </div>
                  <div className="flex justify-between border-b border-slate-800/70 pb-1.5">
                    <span className="text-slate-400">CDSC DP Charges (Rs. 25/side)</span>
                    <span className="text-slate-100">
                      {formatNPR(result.friction.total_dp_npr)}
                    </span>
                  </div>
                  <div className="flex justify-between border-b border-slate-800/70 pb-1.5">
                    <span className="text-slate-400">Capital Gains Tax (Date-Aware)</span>
                    <span className="text-amber-300">
                      {formatNPR(result.friction.total_cgt_npr)}
                    </span>
                  </div>
                  <div className="flex justify-between border-b border-slate-800/70 pb-1.5">
                    <span className="text-slate-400">Execution Slippage (10 bps)</span>
                    <span className="text-slate-300">
                      {formatNPR(result.friction.total_slippage_npr)}
                    </span>
                  </div>
                  <div className="flex justify-between pt-1 font-bold">
                    <span className="text-slate-200">Ending Net Portfolio</span>
                    <span className="text-emerald-400">
                      {formatNPR(result.final_equity_npr)}
                    </span>
                  </div>
                </div>
              </div>

              <div className="mt-4 rounded-md border border-slate-800 bg-slate-950/70 p-2.5 text-[11px] text-slate-400">
                <div className="font-semibold text-slate-300">Microstructure Guardrails</div>
                <div className="mt-1 grid grid-cols-2 gap-1 font-mono text-[10px]">
                  <span>Upper-Ckt Blocks: {result.diagnostics.upper_circuit_blocked_buys ?? 0}</span>
                  <span>Lower-Ckt Defers: {result.diagnostics.lower_circuit_deferred_sells ?? 0}</span>
                  <span>T+2 Lock Defers: {result.diagnostics.t2_share_lock_deferrals ?? 0}</span>
                  <span>Cash-Lock Skips: {result.diagnostics.insufficient_settled_cash_skips ?? 0}</span>
                </div>
              </div>
            </div>
          </div>
        </>
      )}
    </section>
  );
}
