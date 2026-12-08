"use client";

import React from "react";
import {
  Activity,
  ArrowDownRight,
  ArrowUpRight,
  Building2,
  ShieldCheck,
  Upload,
} from "lucide-react";
import type { MarketRegimeResponse } from "@/lib/api";

interface MarketRegimeBannerProps {
  data: MarketRegimeResponse | null;
  onOpenUpload: () => void;
}

export function MarketRegimeBanner({ data, onOpenUpload }: MarketRegimeBannerProps) {
  if (!data) {
    return (
      <div className="h-24 animate-pulse rounded-xl border border-slate-800/80 bg-[#0d1321]" />
    );
  }

  const regimeStyles = {
    BULL: "bg-emerald-500/15 text-emerald-300 border-emerald-500/40",
    BEAR: "bg-rose-500/15 text-rose-300 border-rose-500/40",
    SIDEWAYS: "bg-amber-500/15 text-amber-300 border-amber-500/40",
  }[data.regime];

  const isUp = data.nepse_change_1d_pct >= 0;
  const reg = data.regulatory_status;
  const nrb = data.nrb_macro;

  return (
    <header className="rounded-xl border border-slate-800/90 bg-[#0d1321]/95 px-5 py-4 shadow-lg shadow-black/40">
      <div className="flex flex-wrap items-center justify-between gap-4">
        {/* Brand + Live NEPSE Composite Readout */}
        <div className="flex flex-wrap items-center gap-5">
          <div>
            <div className="flex items-center gap-2">
              <Activity className="h-5 w-5 text-sky-400" />
              <h1 className="text-base font-semibold tracking-tight text-slate-100">
                NEPSE QUANT TERMINAL
              </h1>
              <span
                className={`rounded-md border px-2 py-0.5 text-xs font-semibold tracking-wider ${regimeStyles}`}
              >
                {data.regime} REGIME
              </span>
            </div>
            <p className="mt-0.5 text-xs text-slate-400">
              As of <span className="font-mono text-slate-300">{data.as_of_date}</span> · Purged
              Walk-Forward Ensemble + TreeSHAP
            </p>
          </div>

          <div className="h-9 w-px bg-slate-800 hidden sm:block" />

          {/* NEPSE Composite Metric */}
          <div className="flex items-baseline gap-3">
            <div>
              <div className="text-[11px] uppercase tracking-wider text-slate-400">
                NEPSE Index
              </div>
              <div className="flex items-center gap-2 font-mono text-xl font-bold tabular-nums text-slate-100">
                {data.nepse_index.toLocaleString("en-US", {
                  minimumFractionDigits: 2,
                  maximumFractionDigits: 2,
                })}
                <span
                  className={`inline-flex items-center text-xs font-semibold ${
                    isUp ? "text-emerald-400" : "text-rose-400"
                  }`}
                >
                  {isUp ? (
                    <ArrowUpRight className="h-3.5 w-3.5" />
                  ) : (
                    <ArrowDownRight className="h-3.5 w-3.5" />
                  )}
                  {isUp ? "+" : ""}
                  {data.nepse_change_1d_pct.toFixed(2)}%
                </span>
              </div>
            </div>

            <div className="hidden md:flex gap-3 text-xs font-mono tabular-nums">
              <div className="rounded-md bg-slate-900/90 px-2.5 py-1 border border-slate-800">
                <span className="text-slate-400">5D </span>
                <span
                  className={
                    data.nepse_ret_5d_pct >= 0 ? "text-emerald-400" : "text-rose-400"
                  }
                >
                  {data.nepse_ret_5d_pct >= 0 ? "+" : ""}
                  {data.nepse_ret_5d_pct.toFixed(2)}%
                </span>
              </div>
              <div className="rounded-md bg-slate-900/90 px-2.5 py-1 border border-slate-800">
                <span className="text-slate-400">20D </span>
                <span
                  className={
                    data.nepse_ret_20d_pct >= 0 ? "text-emerald-400" : "text-rose-400"
                  }
                >
                  {data.nepse_ret_20d_pct >= 0 ? "+" : ""}
                  {data.nepse_ret_20d_pct.toFixed(2)}%
                </span>
              </div>
            </div>
          </div>
        </div>

        {/* Upload Real CSV CTA */}
        <button
          onClick={onOpenUpload}
          className="inline-flex items-center gap-2 rounded-lg border border-sky-500/40 bg-sky-500/10 px-3.5 py-2 text-xs font-medium text-sky-300 transition hover:bg-sky-500/20 hover:text-sky-200"
        >
          <Upload className="h-3.5 w-3.5" />
          Upload Live NEPSE CSV
        </button>
      </div>

      {/* Bottom Strip: Active 2026 Regulatory Rules + NRB Macro Policy */}
      <div className="mt-3.5 flex flex-wrap items-center justify-between gap-3 border-t border-slate-800/80 pt-3 text-xs">
        <div className="flex flex-wrap items-center gap-2">
          <span className="inline-flex items-center gap-1 text-[11px] font-medium uppercase tracking-wider text-slate-400">
            <ShieldCheck className="h-3.5 w-3.5 text-sky-400" />
            Active NEPSE Rules:
          </span>
          <span className="rounded border border-slate-700/80 bg-slate-900 px-2 py-0.5 font-mono text-[11px] text-slate-200">
            {reg.trading_week}
          </span>
          <span className="rounded border border-sky-500/30 bg-sky-500/10 px-2 py-0.5 font-mono text-[11px] text-sky-300">
            ±{reg.stock_daily_limit_pct}% Band (Pre-Open ±{reg.preopen_limit_pct}%)
          </span>
          <span className="rounded border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 font-mono text-[11px] text-emerald-300">
            CGT {reg.individual_cgt_long_term_pct}% / {reg.individual_cgt_short_term_pct}%
          </span>
          <span className="rounded border border-slate-700/80 bg-slate-900 px-2 py-0.5 font-mono text-[11px] text-slate-300">
            {reg.settlement_cycle}
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-3 font-mono tabular-nums text-[11px]">
          <span className="inline-flex items-center gap-1 text-slate-400 font-sans uppercase tracking-wider">
            <Building2 className="h-3.5 w-3.5 text-amber-400" />
            NRB Macro:
          </span>
          <span className="text-slate-300">
            CD <strong className="text-amber-300">{nrb.cd_ratio.toFixed(2)}%</strong>{" "}
            <span className={nrb.cd_ratio_delta <= 0 ? "text-emerald-400" : "text-rose-400"}>
              ({nrb.cd_ratio_delta >= 0 ? "+" : ""}
              {nrb.cd_ratio_delta.toFixed(2)})
            </span>
          </span>
          <span className="text-slate-300">
            Interbank <strong className="text-slate-100">{nrb.interbank_rate.toFixed(2)}%</strong>
          </span>
          <span className="text-slate-300">
            Base <strong className="text-slate-100">{nrb.base_rate.toFixed(2)}%</strong>
          </span>
          <span className="text-slate-400 hidden xl:inline">
            Dep/Lend {nrb.wa_deposit_rate.toFixed(1)}% / {nrb.wa_lending_rate.toFixed(1)}%
          </span>
        </div>
      </div>
    </header>
  );
}
