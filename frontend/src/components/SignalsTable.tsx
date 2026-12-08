"use client";

import React from "react";
import { Filter, Flame, Lock, TrendingDown, TrendingUp } from "lucide-react";
import type { SignalItem } from "@/lib/api";

interface SignalsTableProps {
  signals: SignalItem[];
  availableSectors: string[];
  selectedSymbol: string;
  onSelectSymbol: (symbol: string) => void;
  minConviction: number;
  onMinConvictionChange: (v: number) => void;
  sectorFilter: string;
  onSectorFilterChange: (s: string) => void;
  directionFilter: string;
  onDirectionFilterChange: (d: string) => void;
  liquidOnly: boolean;
  onLiquidOnlyChange: (b: boolean) => void;
  loading: boolean;
}

export function SignalsTable({
  signals,
  availableSectors,
  selectedSymbol,
  onSelectSymbol,
  minConviction,
  onMinConvictionChange,
  sectorFilter,
  onSectorFilterChange,
  directionFilter,
  onDirectionFilterChange,
  liquidOnly,
  onLiquidOnlyChange,
  loading,
}: SignalsTableProps) {
  return (
    <section className="rounded-xl border border-slate-800/90 bg-[#0d1321] p-4">
      {/* Header + Controls */}
      <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <Flame className="h-4 w-4 text-amber-400" />
          <h2 className="text-sm font-semibold tracking-wide text-slate-100">
            HIGH-CONVICTION 5D QUANT SIGNALS
          </h2>
          <span className="rounded-full bg-slate-800 px-2 py-0.5 font-mono text-xs text-slate-300">
            {signals.length} scrips
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-3 text-xs">
          {/* Conviction Slider */}
          <label className="flex items-center gap-2 rounded-lg border border-slate-800 bg-slate-950/70 px-3 py-1.5">
            <Filter className="h-3.5 w-3.5 text-slate-400" />
            <span className="text-slate-400">Min Conviction:</span>
            <input
              type="range"
              min={0}
              max={80}
              step={5}
              value={minConviction}
              onChange={(e) => onMinConvictionChange(Number(e.target.value))}
              className="w-24 accent-sky-400"
            />
            <span className="w-7 text-right font-mono font-semibold text-sky-300">
              {minConviction}
            </span>
          </label>

          {/* Sector Dropdown */}
          <select
            value={sectorFilter}
            onChange={(e) => onSectorFilterChange(e.target.value)}
            className="rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-200 focus:border-sky-500 focus:outline-none"
          >
            <option value="ALL">All Sectors</option>
            {availableSectors.map((sec) => (
              <option key={sec} value={sec}>
                {sec}
              </option>
            ))}
          </select>

          {/* Direction Toggle */}
          <div className="flex overflow-hidden rounded-lg border border-slate-800 bg-slate-950">
            {(["ALL", "BULLISH", "NEUTRAL", "BEARISH"] as const).map((dir) => (
              <button
                key={dir}
                onClick={() => onDirectionFilterChange(dir)}
                className={`px-2.5 py-1.5 text-[11px] font-medium transition ${
                  directionFilter === dir
                    ? "bg-sky-500/25 text-sky-200"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                {dir}
              </button>
            ))}
          </div>

          {/* Liquid Only Checkbox */}
          <label className="flex cursor-pointer items-center gap-1.5 text-slate-300">
            <input
              type="checkbox"
              checked={liquidOnly}
              onChange={(e) => onLiquidOnlyChange(e.target.checked)}
              className="rounded border-slate-700 bg-slate-900 accent-emerald-400"
            />
            <span>Liquid Only</span>
          </label>
        </div>
      </div>

      {/* Table */}
      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-left text-xs">
          <thead>
            <tr className="border-b border-slate-800 text-[11px] uppercase tracking-wider text-slate-400">
              <th className="py-2.5 pl-2 pr-3">Scrip</th>
              <th className="px-3 py-2.5 text-right">LTP (Rs.)</th>
              <th className="px-3 py-2.5">5D Forecast</th>
              <th className="px-3 py-2.5">Calibrated Probs (B / N / U)</th>
              <th className="px-3 py-2.5 text-right">Conviction</th>
              <th className="px-3 py-2.5 text-right">5D Range</th>
              <th className="px-3 py-2.5">Smart Money Flow</th>
              <th className="px-3 py-2.5 text-right">Liquidity</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/60">
            {loading && signals.length === 0 ? (
              <tr>
                <td colSpan={8} className="py-8 text-center text-slate-400">
                  Loading calibrated signals...
                </td>
              </tr>
            ) : signals.length === 0 ? (
              <tr>
                <td colSpan={8} className="py-8 text-center text-slate-400">
                  No scrips match current filters. Lower the Min Conviction slider to inspect
                  more candidates.
                </td>
              </tr>
            ) : (
              signals.map((sig) => {
                const isSelected = sig.symbol === selectedSymbol;
                const dirBadge =
                  sig.predicted_direction === "BULLISH"
                    ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
                    : sig.predicted_direction === "BEARISH"
                    ? "border-rose-500/40 bg-rose-500/15 text-rose-300"
                    : "border-slate-700 bg-slate-800/80 text-slate-300";

                const whaleBadge =
                  sig.smart_money_status === "ACCUMULATION"
                    ? "border-emerald-500/35 bg-emerald-500/15 text-emerald-300"
                    : sig.smart_money_status === "DISTRIBUTION"
                    ? "border-rose-500/35 bg-rose-500/15 text-rose-300"
                    : "border-slate-700/70 bg-slate-900 text-slate-400";

                return (
                  <tr
                    key={sig.symbol}
                    onClick={() => onSelectSymbol(sig.symbol)}
                    className={`cursor-pointer transition ${
                      isSelected
                        ? "bg-sky-500/10"
                        : "hover:bg-slate-800/40"
                    }`}
                  >
                    <td className="py-2.5 pl-2 pr-3">
                      <div className="flex items-center gap-2">
                        <span className="font-mono font-bold text-slate-100">
                          {sig.symbol}
                        </span>
                        {sig.is_circuit_locked && (
                          <span title="Circuit Locked Illiquidity">
                            <Lock className="h-3 w-3 text-rose-400" />
                          </span>
                        )}
                      </div>
                      <div className="text-[10px] text-slate-400">{sig.sector}</div>
                    </td>

                    <td className="px-3 py-2.5 text-right font-mono tabular-nums">
                      <div className="font-semibold text-slate-100">
                        {sig.current_ltp.toFixed(2)}
                      </div>
                      <div
                        className={`text-[10px] ${
                          sig.diff_pct >= 0 ? "text-emerald-400" : "text-rose-400"
                        }`}
                      >
                        {sig.diff_pct >= 0 ? "+" : ""}
                        {sig.diff_pct.toFixed(2)}%
                      </div>
                    </td>

                    <td className="px-3 py-2.5">
                      <span
                        className={`inline-flex items-center gap-1 rounded border px-2 py-0.5 text-[11px] font-semibold ${dirBadge}`}
                      >
                        {sig.predicted_direction === "BULLISH" && (
                          <TrendingUp className="h-3 w-3" />
                        )}
                        {sig.predicted_direction === "BEARISH" && (
                          <TrendingDown className="h-3 w-3" />
                        )}
                        {sig.predicted_direction}
                      </span>
                    </td>

                    <td className="px-3 py-2.5">
                      <div className="w-36">
                        <div className="flex h-2 overflow-hidden rounded-full bg-slate-900">
                          <div
                            style={{ width: `${sig.prob_bearish * 100}%` }}
                            className="bg-rose-500/80"
                          />
                          <div
                            style={{ width: `${sig.prob_neutral * 100}%` }}
                            className="bg-slate-500/70"
                          />
                          <div
                            style={{ width: `${sig.prob_bullish * 100}%` }}
                            className="bg-emerald-500/85"
                          />
                        </div>
                        <div className="mt-1 flex justify-between font-mono text-[10px] tabular-nums text-slate-400">
                          <span className="text-rose-400">
                            {(sig.prob_bearish * 100).toFixed(0)}%
                          </span>
                          <span>{(sig.prob_neutral * 100).toFixed(0)}%</span>
                          <span className="text-emerald-400">
                            {(sig.prob_bullish * 100).toFixed(0)}%
                          </span>
                        </div>
                      </div>
                    </td>

                    <td className="px-3 py-2.5 text-right font-mono tabular-nums">
                      <span
                        className={`text-sm font-bold ${
                          sig.conviction_score >= 65
                            ? "text-sky-300"
                            : sig.conviction_score >= 45
                            ? "text-slate-100"
                            : "text-slate-400"
                        }`}
                      >
                        {sig.conviction_score.toFixed(1)}
                      </span>
                      <span className="text-[10px] text-slate-500"> /100</span>
                    </td>

                    <td className="px-3 py-2.5 text-right font-mono text-[11px] tabular-nums">
                      <span className="text-rose-400">
                        {sig.expected_ret_low_pct.toFixed(1)}%
                      </span>
                      <span className="mx-1 text-slate-500">to</span>
                      <span className="text-emerald-400">
                        +{sig.expected_ret_high_pct.toFixed(1)}%
                      </span>
                    </td>

                    <td className="px-3 py-2.5">
                      <div className="flex items-center gap-2">
                        <span
                          className={`rounded border px-1.5 py-0.5 text-[10px] font-semibold ${whaleBadge}`}
                        >
                          {sig.smart_money_status}
                        </span>
                        <span className="font-mono text-[10px] tabular-nums text-slate-400">
                          5D: {sig.whale_net_accum_5d >= 0 ? "+" : ""}
                          {sig.whale_net_accum_5d.toFixed(1)}%
                        </span>
                      </div>
                    </td>

                    <td className="px-3 py-2.5 text-right font-mono tabular-nums">
                      <div className="inline-flex items-center gap-2">
                        <div className="h-1.5 w-12 overflow-hidden rounded-full bg-slate-800">
                          <div
                            style={{ width: `${Math.min(100, sig.liquidity_score)}%` }}
                            className={`h-full ${
                              sig.passes_liquidity_filter
                                ? "bg-emerald-400"
                                : "bg-rose-400"
                            }`}
                          />
                        </div>
                        <span className="w-8 text-slate-200">
                          {sig.liquidity_score.toFixed(0)}
                        </span>
                      </div>
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>
    </section>
  );
}
