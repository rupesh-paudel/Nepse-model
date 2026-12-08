"use client";

import React, { useEffect, useRef } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
  AreaChart,
  Area,
} from "recharts";
import { BrainCircuit, CandlestickChart, Layers } from "lucide-react";
import type { ScripDeepDiveResponse } from "@/lib/api";

interface ScripDeepDiveProps {
  data: ScripDeepDiveResponse | null;
  loading: boolean;
}

export function ScripDeepDive({ data, loading }: ScripDeepDiveProps) {
  const chartContainerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!data || !chartContainerRef.current) return;

    let disposed = false;
    let resizeObserver: ResizeObserver | null = null;
    let cleanupChart: (() => void) | null = null;

    import("lightweight-charts").then(({ createChart, ColorType, LineStyle }) => {
      if (disposed || !chartContainerRef.current) return;

      const container = chartContainerRef.current;
      container.innerHTML = "";

      const chart = createChart(container, {
        width: container.clientWidth,
        height: 320,
        layout: {
          background: { type: ColorType.Solid, color: "#080d18" },
          textColor: "#94a3b8",
          fontFamily: "JetBrains Mono, monospace",
          fontSize: 11,
        },
        grid: {
          vertLines: { color: "rgba(30, 41, 59, 0.45)" },
          horzLines: { color: "rgba(30, 41, 59, 0.45)" },
        },
        rightPriceScale: {
          borderColor: "#1e293b",
        },
        timeScale: {
          borderColor: "#1e293b",
          timeVisible: false,
        },
        crosshair: {
          vertLine: { color: "#38bdf8", style: LineStyle.Dashed },
          horzLine: { color: "#38bdf8", style: LineStyle.Dashed },
        },
      });

      const candleSeries = chart.addCandlestickSeries({
        upColor: "#10b981",
        downColor: "#f43f5e",
        borderVisible: false,
        wickUpColor: "#10b981",
        wickDownColor: "#f43f5e",
      });

      candleSeries.setData(
        data.ohlcv.map((b) => ({
          time: b.time,
          open: b.open,
          high: b.high,
          low: b.low,
          close: b.close,
        }))
      );

      // Volume Histogram Overlay at bottom 18%
      const volSeries = chart.addHistogramSeries({
        priceFormat: { type: "volume" },
        priceScaleId: "",
      });
      volSeries.priceScale().applyOptions({
        scaleMargins: { top: 0.82, bottom: 0 },
      });
      volSeries.setData(
        data.ohlcv.map((b) => ({
          time: b.time,
          value: b.volume,
          color:
            b.close >= b.open
              ? "rgba(16, 185, 129, 0.28)"
              : "rgba(244, 63, 94, 0.28)",
        }))
      );

      // Predicted 5D Support & Resistance Overlay Bands
      candleSeries.createPriceLine({
        price: data.support_resistance.predicted_resistance_5d,
        color: "#10b981",
        lineWidth: 2,
        lineStyle: LineStyle.Dashed,
        axisLabelVisible: true,
        title: "5D Pred Res",
      });

      candleSeries.createPriceLine({
        price: data.support_resistance.predicted_support_5d,
        color: "#f43f5e",
        lineWidth: 2,
        lineStyle: LineStyle.Dashed,
        axisLabelVisible: true,
        title: "5D Pred Sup",
      });

      candleSeries.createPriceLine({
        price: data.support_resistance.pivot_level,
        color: "#f59e0b",
        lineWidth: 1,
        lineStyle: LineStyle.Dotted,
        axisLabelVisible: true,
        title: "Pivot",
      });

      chart.timeScale().fitContent();

      resizeObserver = new ResizeObserver((entries) => {
        for (const entry of entries) {
          chart.applyOptions({ width: Math.floor(entry.contentRect.width) });
        }
      });
      resizeObserver.observe(container);

      cleanupChart = () => {
        resizeObserver?.disconnect();
        chart.remove();
      };
    });

    return () => {
      disposed = true;
      cleanupChart?.();
    };
  }, [data]);

  if (loading || !data) {
    return (
      <section className="rounded-xl border border-slate-800/90 bg-[#0d1321] p-5">
        <div className="h-[460px] animate-pulse rounded-lg bg-slate-900/60" />
      </section>
    );
  }

  const shapChartData = [...data.shap_drivers]
    .reverse()
    .map((d) => ({
      feature: d.feature.replace(/_/g, " "),
      value: Number(d.shap_value.toFixed(4)),
      impact: d.impact,
    }));

  const f = data.fundamentals;
  const sr = data.support_resistance;

  return (
    <section className="rounded-xl border border-slate-800/90 bg-[#0d1321] p-4">
      {/* Header Strip */}
      <div className="mb-3 flex flex-wrap items-center justify-between gap-3 border-b border-slate-800/80 pb-3">
        <div className="flex items-center gap-3">
          <CandlestickChart className="h-5 w-5 text-sky-400" />
          <div>
            <div className="flex items-center gap-2">
              <h2 className="font-mono text-base font-bold text-slate-100">
                {data.symbol}
              </h2>
              <span className="rounded bg-slate-800 px-2 py-0.5 text-[11px] text-slate-300">
                {data.sector}
              </span>
              <span
                className={`rounded px-2 py-0.5 text-[11px] font-semibold ${
                  data.signal.predicted_direction === "BULLISH"
                    ? "bg-emerald-500/20 text-emerald-300"
                    : data.signal.predicted_direction === "BEARISH"
                    ? "bg-rose-500/20 text-rose-300"
                    : "bg-slate-800 text-slate-300"
                }`}
              >
                {data.signal.predicted_direction} · Conviction{" "}
                {data.signal.conviction_score.toFixed(1)}
              </span>
            </div>
            <p className="text-[11px] text-slate-400">
              Corporate-Action-Adjusted OHLCV · 5D Predicted Band:{" "}
              <span className="font-mono text-rose-400">Rs. {sr.predicted_support_5d}</span> –{" "}
              <span className="font-mono text-emerald-400">
                Rs. {sr.predicted_resistance_5d}
              </span>{" "}
              · Active Circuit:{" "}
              <span className="font-mono text-slate-300">
                {sr.active_lower_circuit_price} / {sr.active_upper_circuit_price}
              </span>
            </p>
          </div>
        </div>

        {/* Fundamentals Mini-Cards */}
        <div className="flex flex-wrap gap-2 font-mono text-[11px] tabular-nums">
          <div className="rounded border border-slate-800 bg-slate-950/70 px-2.5 py-1">
            <span className="text-slate-400">EPS </span>
            <span className="text-slate-100">{f.eps ?? "—"}</span>
          </div>
          <div className="rounded border border-slate-800 bg-slate-950/70 px-2.5 py-1">
            <span className="text-slate-400">P/E </span>
            <span className="text-slate-100">{f.live_pe_ratio ?? "—"}x</span>
          </div>
          <div className="rounded border border-slate-800 bg-slate-950/70 px-2.5 py-1">
            <span className="text-slate-400">P/B </span>
            <span className="text-slate-100">{f.live_pb_ratio ?? "—"}x</span>
          </div>
          {f.is_bfi && (
            <div className="rounded border border-amber-500/30 bg-amber-500/10 px-2.5 py-1">
              <span className="text-amber-300">NPL </span>
              <span className="text-amber-200">{f.npl_pct ?? "—"}%</span>
            </div>
          )}
        </div>
      </div>

      {/* Main Split: Candlestick + Smart Money (Left 7 cols) | SHAP Explainability (Right 5 cols) */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <div className="space-y-3 lg:col-span-7">
          <div
            ref={chartContainerRef}
            className="w-full overflow-hidden rounded-lg border border-slate-800/80 bg-[#080d18]"
          />

          {/* Smart Money 5D/15D Whale Flow Sub-Pane */}
          <div className="rounded-lg border border-slate-800/80 bg-[#080d18] p-3">
            <div className="mb-2 flex items-center justify-between text-xs">
              <span className="flex items-center gap-1.5 font-medium text-slate-200">
                <Layers className="h-3.5 w-3.5 text-amber-400" />
                Smart Money Whale Net Accumulation (5D & 15D % of Turnover)
              </span>
              <span className="font-mono text-[11px] text-slate-400">
                Top-5 Conc: {data.signal.broker_conc_ratio_5d.toFixed(2)}x
              </span>
            </div>
            <div className="h-32 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={data.broker_flow_history}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis
                    dataKey="date"
                    tick={{ fill: "#64748b", fontSize: 10 }}
                    tickFormatter={(v: string) => v.slice(5)}
                    minTickGap={24}
                  />
                  <YAxis
                    tick={{ fill: "#64748b", fontSize: 10 }}
                    tickFormatter={(v: number) => `${v}%`}
                    width={42}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0d1321",
                      borderColor: "#334155",
                      fontSize: "11px",
                    }}
                  />
                  <ReferenceLine y={0} stroke="#475569" strokeDasharray="3 3" />
                  <Area
                    type="monotone"
                    dataKey="whale_net_accum_5d"
                    name="Whale 5D %"
                    stroke="#38bdf8"
                    fill="#38bdf8"
                    fillOpacity={0.18}
                    strokeWidth={1.8}
                  />
                  <Area
                    type="monotone"
                    dataKey="whale_net_accum_15d"
                    name="Whale 15D %"
                    stroke="#f59e0b"
                    fill="#f59e0b"
                    fillOpacity={0.08}
                    strokeWidth={1.5}
                  />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>

        {/* TreeSHAP Feature Attribution Panel */}
        <div className="flex flex-col justify-between rounded-lg border border-slate-800/80 bg-[#080d18] p-4 lg:col-span-5">
          <div>
            <div className="mb-1 flex items-center gap-2">
              <BrainCircuit className="h-4 w-4 text-sky-400" />
              <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-100">
                Why the AI Predicted {data.signal.predicted_direction} (TreeSHAP)
              </h3>
            </div>
            <p className="mb-4 text-[11px] text-slate-400">
              Top-5 local feature contributions driving the calibrated{" "}
              <span className="font-mono text-slate-200">{data.symbol}</span> signal on{" "}
              <span className="font-mono text-slate-200">{data.as_of_date}</span>.
            </p>

            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={shapChartData}
                  layout="vertical"
                  margin={{ top: 4, right: 16, left: 10, bottom: 4 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" horizontal={false} />
                  <XAxis
                    type="number"
                    tick={{ fill: "#94a3b8", fontSize: 10 }}
                    tickFormatter={(v: number) => v.toFixed(2)}
                  />
                  <YAxis
                    type="category"
                    dataKey="feature"
                    width={135}
                    tick={{ fill: "#cbd5e1", fontSize: 10 }}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0d1321",
                      borderColor: "#334155",
                      fontSize: "11px",
                    }}
                  />
                  <ReferenceLine x={0} stroke="#64748b" />
                  <Bar dataKey="value" name="SHAP Impact" radius={[4, 4, 4, 4]}>
                    {shapChartData.map((entry, idx) => (
                      <Cell
                        key={`cell-${idx}`}
                        fill={entry.value >= 0 ? "#10b981" : "#f43f5e"}
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Model Consensus & Probability Box */}
          <div className="mt-4 grid grid-cols-3 gap-2 border-t border-slate-800/80 pt-3 font-mono text-xs tabular-nums">
            <div className="rounded border border-rose-500/20 bg-rose-500/5 p-2 text-center">
              <div className="text-[10px] text-slate-400">P(Bearish)</div>
              <div className="mt-0.5 font-bold text-rose-400">
                {(data.signal.prob_bearish * 100).toFixed(1)}%
              </div>
            </div>
            <div className="rounded border border-slate-700/60 bg-slate-900/70 p-2 text-center">
              <div className="text-[10px] text-slate-400">P(Neutral)</div>
              <div className="mt-0.5 font-bold text-slate-200">
                {(data.signal.prob_neutral * 100).toFixed(1)}%
              </div>
            </div>
            <div className="rounded border border-emerald-500/20 bg-emerald-500/5 p-2 text-center">
              <div className="text-[10px] text-slate-400">P(Bullish)</div>
              <div className="mt-0.5 font-bold text-emerald-400">
                {(data.signal.prob_bullish * 100).toFixed(1)}%
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
