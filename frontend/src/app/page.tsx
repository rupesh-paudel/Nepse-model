"use client";

import React, { useCallback, useEffect, useState } from "react";
import { AlertTriangle } from "lucide-react";
import { BacktestLab } from "@/components/BacktestLab";
import { CsvUploadModal } from "@/components/CsvUploadModal";
import { MarketRegimeBanner } from "@/components/MarketRegimeBanner";
import { ScripDeepDive } from "@/components/ScripDeepDive";
import { SectorRotationHeatmap } from "@/components/SectorRotationHeatmap";
import { SignalsTable } from "@/components/SignalsTable";
import {
  fetchMarketRegime,
  fetchScripDeepDive,
  fetchSignals,
  type MarketRegimeResponse,
  type ScripDeepDiveResponse,
  type SignalItem,
} from "@/lib/api";

export default function NepseQuantTerminalPage() {
  const [regime, setRegime] = useState<MarketRegimeResponse | null>(null);
  const [signals, setSignals] = useState<SignalItem[]>([]);
  const [availableSectors, setAvailableSectors] = useState<string[]>([]);
  const [selectedSymbol, setSelectedSymbol] = useState<string>("NABIL");
  const [deepDive, setDeepDive] = useState<ScripDeepDiveResponse | null>(null);

  const [minConviction, setMinConviction] = useState<number>(0);
  const [sectorFilter, setSectorFilter] = useState<string>("ALL");
  const [directionFilter, setDirectionFilter] = useState<string>("ALL");
  const [liquidOnly, setLiquidOnly] = useState<boolean>(true);

  const [signalsLoading, setSignalsLoading] = useState<boolean>(true);
  const [deepDiveLoading, setDeepDiveLoading] = useState<boolean>(true);
  const [apiError, setApiError] = useState<string | null>(null);
  const [uploadOpen, setUploadOpen] = useState<boolean>(false);

  const loadMarketAndSignals = useCallback(async () => {
    setSignalsLoading(true);
    setApiError(null);
    try {
      const [regRes, sigRes] = await Promise.all([
        fetchMarketRegime(),
        fetchSignals({
          min_conviction: minConviction,
          sector: sectorFilter,
          direction: directionFilter,
          liquid_only: liquidOnly,
        }),
      ]);
      setRegime(regRes);
      setSignals(sigRes.signals);
      setAvailableSectors(sigRes.available_sectors);

      if (
        sigRes.signals.length > 0 &&
        !sigRes.signals.some((s) => s.symbol === selectedSymbol)
      ) {
        setSelectedSymbol(sigRes.signals[0].symbol);
      }
    } catch (err) {
      setApiError(
        err instanceof Error
          ? err.message
          : "Unable to connect to NEPSE Quant FastAPI backend."
      );
    } finally {
      setSignalsLoading(false);
    }
  }, [minConviction, sectorFilter, directionFilter, liquidOnly, selectedSymbol]);

  useEffect(() => {
    void loadMarketAndSignals();
  }, [loadMarketAndSignals]);

  useEffect(() => {
    if (!selectedSymbol) return;
    let cancelled = false;
    setDeepDiveLoading(true);
    fetchScripDeepDive(selectedSymbol, 180)
      .then((res) => {
        if (!cancelled) setDeepDive(res);
      })
      .catch((err) => {
        if (!cancelled) {
          setApiError(err instanceof Error ? err.message : "Failed to load scrip details.");
        }
      })
      .finally(() => {
        if (!cancelled) setDeepDiveLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedSymbol]);

  return (
    <main className="mx-auto max-w-[1600px] space-y-4 px-4 py-4 sm:px-6">
      {apiError && (
        <div className="flex items-center gap-2 rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-xs text-rose-200">
          <AlertTriangle className="h-4 w-4 shrink-0 text-rose-400" />
          <span>
            {apiError} — Make sure FastAPI is running on{" "}
            <code className="font-mono text-rose-100">http://localhost:8000</code>.
          </span>
        </div>
      )}

      {/* 1. Market Regime, 2026 Policy & NRB Macro Banner */}
      <MarketRegimeBanner data={regime} onOpenUpload={() => setUploadOpen(true)} />

      {/* 2. Sector Rotation Heatmap */}
      {regime && (
        <SectorRotationHeatmap
          sectors={regime.sector_heatmap}
          selectedSector={sectorFilter}
          onSelectSector={setSectorFilter}
        />
      )}

      {/* 3. High-Conviction Signals Screener */}
      <SignalsTable
        signals={signals}
        availableSectors={availableSectors}
        selectedSymbol={selectedSymbol}
        onSelectSymbol={setSelectedSymbol}
        minConviction={minConviction}
        onMinConvictionChange={setMinConviction}
        sectorFilter={sectorFilter}
        onSectorFilterChange={setSectorFilter}
        directionFilter={directionFilter}
        onDirectionFilterChange={setDirectionFilter}
        liquidOnly={liquidOnly}
        onLiquidOnlyChange={setLiquidOnly}
        loading={signalsLoading}
      />

      {/* 4. Interactive Scrip Deep-Dive (Lightweight Charts + Smart Money + TreeSHAP) */}
      <ScripDeepDive data={deepDive} loading={deepDiveLoading} />

      {/* 5. Interactive Backtest & NEPSE Friction Lab */}
      <BacktestLab />

      {/* Live CSV Ingestion Modal */}
      <CsvUploadModal
        open={uploadOpen}
        onClose={() => setUploadOpen(false)}
        onSuccess={() => void loadMarketAndSignals()}
      />
    </main>
  );
}
