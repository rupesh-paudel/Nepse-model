"use client";

import React from "react";
import { Compass } from "lucide-react";
import type { SectorHeatmapItem } from "@/lib/api";

interface SectorRotationHeatmapProps {
  sectors: SectorHeatmapItem[];
  selectedSector: string;
  onSelectSector: (sector: string) => void;
}

const SECTOR_LABELS: Record<string, string> = {
  BANKING: "Commercial Banks",
  HYDROPOWER: "Hydropower",
  LIFEINSU: "Life Insurance",
  NONLIFEINSU: "Non-Life Insurance",
  MICROFINANCE: "Microfinance",
  MANUFAC: "Manufacturing",
  HOTELS: "Hotels & Tourism",
  INVESTMENT: "Investment",
};

function tileColor(rs20: number): string {
  if (rs20 >= 3.0) return "border-emerald-500/50 bg-emerald-500/15 hover:bg-emerald-500/20";
  if (rs20 >= 0.5) return "border-emerald-500/30 bg-emerald-500/10 hover:bg-emerald-500/15";
  if (rs20 <= -3.0) return "border-rose-500/50 bg-rose-500/15 hover:bg-rose-500/20";
  if (rs20 <= -0.5) return "border-rose-500/30 bg-rose-500/10 hover:bg-rose-500/15";
  return "border-slate-700/70 bg-slate-900/80 hover:bg-slate-800/80";
}

function quadrantBadge(q: SectorHeatmapItem["rotation_quadrant"]): string {
  switch (q) {
    case "LEADING":
      return "text-emerald-300 bg-emerald-500/20 border-emerald-500/40";
    case "IMPROVING":
      return "text-sky-300 bg-sky-500/20 border-sky-500/40";
    case "WEAKENING":
      return "text-amber-300 bg-amber-500/20 border-amber-500/40";
    case "LAGGING":
      return "text-rose-300 bg-rose-500/20 border-rose-500/40";
  }
}

export function SectorRotationHeatmap({
  sectors,
  selectedSector,
  onSelectSector,
}: SectorRotationHeatmapProps) {
  return (
    <section className="rounded-xl border border-slate-800/90 bg-[#0d1321] p-4">
      <div className="mb-3 flex items-center justify-between">
        <div className="flex items-center gap-2">
          <Compass className="h-4 w-4 text-sky-400" />
          <h2 className="text-sm font-semibold tracking-wide text-slate-100">
            SECTOR ROTATION HEATMAP (RELATIVE STRENGTH VS. NEPSE)
          </h2>
        </div>
        {selectedSector !== "ALL" && (
          <button
            onClick={() => onSelectSector("ALL")}
            className="text-xs text-sky-400 hover:text-sky-300"
          >
            Clear sector filter ({selectedSector})
          </button>
        )}
      </div>

      <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4 lg:grid-cols-8">
        {sectors.map((item) => {
          const isSelected = selectedSector === item.sector;
          return (
            <button
              key={item.sector}
              onClick={() =>
                onSelectSector(isSelected ? "ALL" : item.sector)
              }
              className={`group rounded-lg border p-2.5 text-left transition ${tileColor(
                item.rs_vs_nepse_20d_pct
              )} ${isSelected ? "ring-2 ring-sky-400 ring-offset-1 ring-offset-[#060911]" : ""}`}
            >
              <div className="flex items-center justify-between gap-1">
                <span className="truncate text-[11px] font-semibold text-slate-100">
                  {SECTOR_LABELS[item.sector] || item.sector}
                </span>
              </div>
              <div className="mt-1 flex items-center justify-between">
                <span
                  className={`rounded border px-1.5 py-0.5 text-[9px] font-semibold tracking-wider ${quadrantBadge(
                    item.rotation_quadrant
                  )}`}
                >
                  {item.rotation_quadrant}
                </span>
                <span className="font-mono text-[10px] text-slate-400">
                  {item.latest_level.toLocaleString("en-US", { maximumFractionDigits: 0 })}
                </span>
              </div>
              <div className="mt-2 grid grid-cols-2 gap-1 border-t border-slate-800/60 pt-1.5 font-mono text-[11px] tabular-nums">
                <div>
                  <div className="text-[9px] text-slate-400">5D RS</div>
                  <div
                    className={
                      item.rs_vs_nepse_5d_pct >= 0 ? "text-emerald-400" : "text-rose-400"
                    }
                  >
                    {item.rs_vs_nepse_5d_pct >= 0 ? "+" : ""}
                    {item.rs_vs_nepse_5d_pct.toFixed(1)}%
                  </div>
                </div>
                <div>
                  <div className="text-[9px] text-slate-400">20D RS</div>
                  <div
                    className={
                      item.rs_vs_nepse_20d_pct >= 0 ? "text-emerald-400" : "text-rose-400"
                    }
                  >
                    {item.rs_vs_nepse_20d_pct >= 0 ? "+" : ""}
                    {item.rs_vs_nepse_20d_pct.toFixed(1)}%
                  </div>
                </div>
              </div>
            </button>
          );
        })}
      </div>
    </section>
  );
}
