"use client";

import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  ArrowDownRight,
  ArrowUpRight,
  CloudDownload,
  RefreshCw,
  Search,
  Sparkles,
  Upload,
  Wallet,
} from "lucide-react";
import { CsvUploadModal } from "@/components/CsvUploadModal";
import { InvestorActionPanel } from "@/components/InvestorActionPanel";
import {
  fetchAdvisorOverview,
  fetchAdvisorStockDetail,
  formatNPR,
  formatNPRDecimal,
  reoptimizeStockParams,
  syncLiveNepse,
  type AdvisorOverviewResponse,
  type AdvisorStockCard,
  type AdvisorStockDetailResponse,
} from "@/lib/api";

const BUDGET_PRESETS = [25_000, 50_000, 100_000, 250_000, 500_000];

export default function NepseSmartInvestorPage() {
  const [overview, setOverview] = useState<AdvisorOverviewResponse | null>(null);
  const [selectedSymbol, setSelectedSymbol] = useState<string>("");
  const [detail, setDetail] = useState<AdvisorStockDetailResponse | null>(null);

  const [budget, setBudget] = useState<number>(100_000);
  const [actionFilter, setActionFilter] = useState<"ALL" | "BUY" | "WATCH" | "AVOID">("ALL");
  const [sectorFilter, setSectorFilter] = useState<string>("ALL");
  const [searchQuery, setSearchQuery] = useState<string>("");

  const [loading, setLoading] = useState<boolean>(true);
  const [detailLoading, setDetailLoading] = useState<boolean>(false);
  const [syncing, setSyncing] = useState<boolean>(false);
  const [retuning, setRetuning] = useState<boolean>(false);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [apiError, setApiError] = useState<string | null>(null);
  const [uploadOpen, setUploadOpen] = useState<boolean>(false);

  const loadOverview = useCallback(async () => {
    setLoading(true);
    setApiError(null);
    try {
      const res = await fetchAdvisorOverview();
      setOverview(res);
      setSelectedSymbol((prev) => {
        if (prev && res.stocks.some((s) => s.symbol === prev)) return prev;
        return res.stocks[0]?.symbol ?? "";
      });
    } catch (err) {
      setApiError(
        err instanceof Error
          ? err.message
          : "Unable to connect to the NEPSE advisor backend."
      );
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadOverview();
  }, [loadOverview]);

  useEffect(() => {
    if (!selectedSymbol) return;
    let cancelled = false;
    setDetailLoading(true);
    fetchAdvisorStockDetail(selectedSymbol, 90)
      .then((res) => {
        if (!cancelled) setDetail(res);
      })
      .catch((err) => {
        if (!cancelled) {
          setApiError(
            err instanceof Error ? err.message : "Could not load stock details."
          );
        }
      })
      .finally(() => {
        if (!cancelled) setDetailLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedSymbol]);

  const filteredStocks = useMemo(() => {
    if (!overview) return [];
    const q = searchQuery.trim().toLowerCase();
    return overview.stocks.filter((s) => {
      if (actionFilter !== "ALL" && s.action !== actionFilter) return false;
      if (sectorFilter !== "ALL" && s.sector_label !== sectorFilter) return false;
      if (
        q &&
        !s.symbol.toLowerCase().includes(q) &&
        !s.sector_label.toLowerCase().includes(q)
      ) {
        return false;
      }
      return true;
    });
  }, [overview, actionFilter, sectorFilter, searchQuery]);

  async function handleLiveSync() {
    setSyncing(true);
    setStatusMessage(null);
    setApiError(null);
    try {
      const res = await syncLiveNepse();
      setStatusMessage(res.message);
      await loadOverview();
      if (selectedSymbol) {
        const refreshed = await fetchAdvisorStockDetail(selectedSymbol, 90);
        setDetail(refreshed);
      }
    } catch (err) {
      setApiError(
        err instanceof Error ? err.message : "Failed to sync live NEPSE data."
      );
    } finally {
      setSyncing(false);
    }
  }

  async function handleRetune() {
    setRetuning(true);
    setStatusMessage(null);
    try {
      const res = await reoptimizeStockParams();
      setStatusMessage(res.message);
      await loadOverview();
      if (selectedSymbol) {
        const refreshed = await fetchAdvisorStockDetail(selectedSymbol, 90);
        setDetail(refreshed);
      }
    } catch (err) {
      setApiError(err instanceof Error ? err.message : "Failed to re-tune parameters.");
    } finally {
      setRetuning(false);
    }
  }

  const mood = overview?.market_mood;
  const moodBannerStyle =
    mood?.mood === "BULL"
      ? "border-emerald-200 bg-emerald-50/80 text-emerald-900"
      : mood?.mood === "BEAR"
      ? "border-rose-200 bg-rose-50/80 text-rose-900"
      : "border-amber-200 bg-amber-50/80 text-amber-950";

  return (
    <div className="min-h-screen bg-slate-50 pb-12">
      {/* Top Bar */}
      <header className="sticky top-0 z-30 border-b border-slate-200 bg-white/95 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-3.5 sm:px-6">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-emerald-600 text-white shadow-sm">
              <Sparkles className="h-5 w-5" />
            </div>
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <h1 className="text-base font-bold tracking-tight text-slate-900">
                  NEPSE Smart Investor
                </h1>
                {overview && (
                  <span
                    className={`rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${
                      overview.data_source === "LIVE_NEPSE"
                        ? "bg-emerald-50 text-emerald-700 border border-emerald-200"
                        : "bg-amber-50 text-amber-800 border border-amber-200"
                    }`}
                  >
                    {overview.data_source === "LIVE_NEPSE"
                      ? "Live NEPSE Data"
                      : "Demo Data"}
                  </span>
                )}
              </div>
              <p className="text-xs text-slate-500">
                Simple stock-by-stock guide tuned from past NEPSE data
                {overview ? ` · Latest session: ${overview.as_of_date}` : ""}
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => void handleLiveSync()}
              disabled={syncing}
              className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 px-3.5 py-2 text-xs font-semibold text-white shadow-sm hover:bg-emerald-700 disabled:opacity-50"
            >
              <CloudDownload className={`h-3.5 w-3.5 ${syncing ? "animate-pulse" : ""}`} />
              {syncing ? "Syncing NEPSE..." : "Sync Live NEPSE"}
            </button>
            <button
              type="button"
              onClick={() => void handleRetune()}
              disabled={retuning}
              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${retuning ? "animate-spin" : ""}`} />
              {retuning ? "Tuning..." : "Re-tune Params"}
            </button>
            <button
              type="button"
              onClick={() => setUploadOpen(true)}
              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              <Upload className="h-3.5 w-3.5" />
              Upload CSV
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl space-y-5 px-4 pt-5 sm:px-6">
        {apiError && (
          <div className="flex items-center gap-2.5 rounded-2xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">
            <AlertTriangle className="h-4 w-4 shrink-0 text-rose-600" />
            <span>
              {apiError} — Make sure the backend API is running on{" "}
              <code className="rounded bg-rose-100 px-1.5 py-0.5 text-xs">
                http://localhost:8000
              </code>
              .
            </span>
          </div>
        )}

        {statusMessage && (
          <div className="rounded-2xl border border-emerald-200 bg-emerald-50 px-4 py-2.5 text-xs font-medium text-emerald-800">
            {statusMessage}
          </div>
        )}

        {/* 1. Plain-English Market Mood Card */}
        {mood ? (
          <section className={`rounded-2xl border p-5 shadow-sm ${moodBannerStyle}`}>
            <div className="flex flex-wrap items-center justify-between gap-4">
              <div className="max-w-2xl">
                <div className="text-xs font-semibold uppercase tracking-wider opacity-75">
                  Today&apos;s NEPSE Market Mood
                </div>
                <h2 className="mt-0.5 text-lg font-bold">{mood.mood_title}</h2>
                <p className="mt-1 text-sm opacity-90">{mood.mood_guidance}</p>
              </div>

              <div className="flex flex-wrap items-center gap-4">
                <div className="rounded-xl bg-white/80 px-4 py-2.5 shadow-sm">
                  <div className="text-[11px] font-medium text-slate-500">NEPSE Index</div>
                  <div className="flex items-baseline gap-2">
                    <span className="text-xl font-bold tabular-nums text-slate-900">
                      {mood.nepse_index.toLocaleString("en-IN", {
                        minimumFractionDigits: 2,
                        maximumFractionDigits: 2,
                      })}
                    </span>
                    <span
                      className={`inline-flex items-center text-xs font-bold tabular-nums ${
                        mood.change_1d_pct >= 0 ? "text-emerald-600" : "text-rose-600"
                      }`}
                    >
                      {mood.change_1d_pct >= 0 ? (
                        <ArrowUpRight className="h-3.5 w-3.5" />
                      ) : (
                        <ArrowDownRight className="h-3.5 w-3.5" />
                      )}
                      {mood.change_1d_pct >= 0 ? "+" : ""}
                      {mood.change_1d_pct.toFixed(2)}%
                    </span>
                  </div>
                </div>
              </div>
            </div>

            <div className="mt-3 flex flex-wrap gap-2 border-t border-black/5 pt-3 text-xs opacity-80">
              <span>Trading: {mood.trading_week}</span>
              <span>·</span>
              <span>Daily Price Limit: ±{mood.stock_daily_limit_pct}%</span>
              <span>·</span>
              <span>
                Tax (CGT): {mood.cgt_short_term_pct}% short-term / {mood.cgt_long_term_pct}% (&gt;1 yr)
              </span>
              <span>·</span>
              <span>{mood.settlement_note}</span>
            </div>
          </section>
        ) : loading ? (
          <div className="h-28 animate-pulse rounded-2xl bg-slate-200/70" />
        ) : null}

        {/* 2. Friendly Budget Input */}
        <section className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm sm:p-5">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="flex items-center gap-3">
              <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-emerald-50 text-emerald-600">
                <Wallet className="h-5 w-5" />
              </div>
              <div>
                <label
                  htmlFor="budget-input"
                  className="block text-sm font-bold text-slate-900"
                >
                  How much do you want to invest?
                </label>
                <p className="text-xs text-slate-500">
                  We calculate exact shares, broker/SEBON/DP/CGT fees, and safe per-stock sizing automatically.
                </p>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <div className="relative">
                <span className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-sm font-semibold text-slate-400">
                  Rs.
                </span>
                <input
                  id="budget-input"
                  type="number"
                  min={5000}
                  step={5000}
                  value={budget}
                  onChange={(e) => setBudget(Math.max(1000, Number(e.target.value) || 0))}
                  className="w-40 rounded-xl border border-slate-300 bg-white py-2 pl-10 pr-3 text-sm font-bold tabular-nums text-slate-900 focus:border-emerald-500 focus:outline-none focus:ring-2 focus:ring-emerald-500/20"
                />
              </div>
              <div className="flex flex-wrap gap-1.5">
                {BUDGET_PRESETS.map((amt) => (
                  <button
                    key={amt}
                    type="button"
                    onClick={() => setBudget(amt)}
                    className={`rounded-lg px-2.5 py-1.5 text-xs font-medium transition ${
                      budget === amt
                        ? "bg-emerald-600 text-white shadow-sm"
                        : "bg-slate-100 text-slate-600 hover:bg-slate-200"
                    }`}
                  >
                    {formatNPR(amt)}
                  </button>
                ))}
              </div>
            </div>
          </div>
        </section>

        {/* 3. Main Two-Column Content: Simple Stock List + Action Plan */}
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
          {/* Left: Filterable Stock Cards */}
          <section className="space-y-3 lg:col-span-7">
            {/* Clean Filter Bar */}
            <div className="rounded-2xl border border-slate-200 bg-white p-3.5 shadow-sm">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap gap-1.5">
                  {(
                    [
                      ["ALL", `All (${overview?.stocks.length ?? 0})`],
                      ["BUY", `Buy Now (${overview?.buy_count ?? 0})`],
                      ["WATCH", `Watchlist (${overview?.watch_count ?? 0})`],
                      ["AVOID", `Avoid (${overview?.avoid_count ?? 0})`],
                    ] as const
                  ).map(([key, label]) => (
                    <button
                      key={key}
                      type="button"
                      onClick={() => setActionFilter(key)}
                      className={`rounded-xl px-3 py-1.5 text-xs font-semibold transition ${
                        actionFilter === key
                          ? key === "BUY"
                            ? "bg-emerald-600 text-white"
                            : key === "WATCH"
                            ? "bg-amber-500 text-white"
                            : key === "AVOID"
                            ? "bg-rose-600 text-white"
                            : "bg-slate-900 text-white"
                          : "bg-slate-100 text-slate-600 hover:bg-slate-200"
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <div className="relative">
                    <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-400" />
                    <input
                      type="text"
                      placeholder="Search stock..."
                      value={searchQuery}
                      onChange={(e) => setSearchQuery(e.target.value)}
                      className="w-36 rounded-xl border border-slate-200 bg-slate-50 py-1.5 pl-8 pr-2.5 text-xs text-slate-800 placeholder:text-slate-400 focus:border-emerald-500 focus:bg-white focus:outline-none"
                    />
                  </div>
                  <select
                    value={sectorFilter}
                    onChange={(e) => setSectorFilter(e.target.value)}
                    className="rounded-xl border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs text-slate-700 focus:border-emerald-500 focus:bg-white focus:outline-none"
                  >
                    <option value="ALL">All Sectors</option>
                    {(overview?.available_sectors ?? []).map((sec) => (
                      <option key={sec} value={sec}>
                        {sec}
                      </option>
                    ))}
                  </select>
                </div>
              </div>
            </div>

            {/* Stock Cards */}
            {loading ? (
              <div className="space-y-2.5">
                {[1, 2, 3, 4].map((n) => (
                  <div
                    key={n}
                    className="h-28 animate-pulse rounded-2xl border border-slate-200 bg-white"
                  />
                ))}
              </div>
            ) : filteredStocks.length === 0 ? (
              <div className="rounded-2xl border border-slate-200 bg-white p-8 text-center text-sm text-slate-500">
                No stocks match your current filter. Try switching to &ldquo;All&rdquo;.
              </div>
            ) : (
              <div className="space-y-2.5">
                {filteredStocks.map((s) => (
                  <StockRowCard
                    key={s.symbol}
                    stock={s}
                    selected={s.symbol === selectedSymbol}
                    onSelect={() => setSelectedSymbol(s.symbol)}
                  />
                ))}
              </div>
            )}
          </section>

          {/* Right: Sticky Action Plan & Calculator */}
          <aside className="lg:col-span-5">
            <div className="lg:sticky lg:top-20">
              <InvestorActionPanel
                detail={detail}
                loading={detailLoading}
                totalBudget={budget}
              />
            </div>
          </aside>
        </div>

        {/* Simple Honest Footer Note */}
        <footer className="rounded-2xl border border-slate-200 bg-white px-5 py-3.5 text-xs text-slate-500">
          <strong>Important reminder:</strong> Every stock&apos;s profit goal, stop-loss, and hold
          duration are tuned automatically from its past NEPSE price behavior after real SEBON
          brokerage, DP, and CGT fees. Always check live TMS market prices before placing orders,
          never put all your money in one stock, and remember that past performance does not
          guarantee future profits.
        </footer>
      </main>

      <CsvUploadModal
        open={uploadOpen}
        onClose={() => setUploadOpen(false)}
        onSuccess={() => void loadOverview()}
      />
    </div>
  );
}

function StockRowCard({
  stock,
  selected,
  onSelect,
}: {
  stock: AdvisorStockCard;
  selected: boolean;
  onSelect: () => void;
}) {
  const isUp = stock.change_1d_pct >= 0;

  const badgeClass = {
    BUY: "bg-emerald-600 text-white",
    WATCH: "bg-amber-100 text-amber-800 border border-amber-200",
    AVOID: "bg-rose-100 text-rose-700 border border-rose-200",
  }[stock.action];

  const badgeLabel = {
    BUY: "BUY NOW",
    WATCH: "WATCH",
    AVOID: "AVOID",
  }[stock.action];

  const riskColor = {
    LOW: "text-emerald-700",
    MEDIUM: "text-amber-700",
    HIGH: "text-rose-700",
  }[stock.risk_level];

  return (
    <button
      type="button"
      onClick={onSelect}
      className={`w-full rounded-2xl border p-4 text-left transition ${
        selected
          ? "border-emerald-500 bg-white ring-2 ring-emerald-500/20 shadow-md"
          : "border-slate-200 bg-white hover:border-slate-300 hover:shadow-sm"
      }`}
    >
      <div className="flex items-start justify-between gap-3">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-base font-bold text-slate-900">{stock.symbol}</span>
            <span className={`rounded-full px-2.5 py-0.5 text-[11px] font-bold ${badgeClass}`}>
              {badgeLabel}
            </span>
            <span className="text-xs text-slate-500">{stock.sector_label}</span>
          </div>
          <p className="mt-1 text-xs text-slate-600">{stock.one_line_summary}</p>
        </div>

        <div className="shrink-0 text-right">
          <div className="text-base font-bold tabular-nums text-slate-900">
            {formatNPRDecimal(stock.current_price)}
          </div>
          <div
            className={`text-xs font-semibold tabular-nums ${
              isUp ? "text-emerald-600" : "text-rose-600"
            }`}
          >
            {isUp ? "+" : ""}
            {stock.change_1d_pct.toFixed(2)}%
          </div>
        </div>
      </div>

      <div className="mt-3 grid grid-cols-4 gap-2 border-t border-slate-100 pt-2.5 text-xs">
        <div>
          <div className="text-[11px] text-slate-400">Sell Goal</div>
          <div className="font-semibold tabular-nums text-emerald-700">
            +{stock.target_gain_pct.toFixed(1)}%
          </div>
        </div>
        <div>
          <div className="text-[11px] text-slate-400">Stop-Loss</div>
          <div className="font-semibold tabular-nums text-rose-700">
            -{stock.stop_loss_pct.toFixed(1)}%
          </div>
        </div>
        <div>
          <div className="text-[11px] text-slate-400">Hold / Risk</div>
          <div className={`font-semibold ${riskColor}`}>
            ~{stock.target_hold_days}d · {stock.risk_level.charAt(0) + stock.risk_level.slice(1).toLowerCase()}
          </div>
        </div>
        <div className="text-right">
          <div className="text-[11px] text-slate-400">Past Win Rate</div>
          <div className="font-semibold tabular-nums text-slate-800">
            {stock.backtest_trades > 0
              ? `${stock.backtest_win_rate_pct.toFixed(0)}% (${stock.backtest_trades})`
              : "Low Vol."}
          </div>
        </div>
      </div>
    </button>
  );
}
