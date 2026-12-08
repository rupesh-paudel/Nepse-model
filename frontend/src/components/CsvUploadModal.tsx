"use client";

import React, { useState } from "react";
import { CheckCircle2, FileSpreadsheet, Upload, X } from "lucide-react";
import { uploadNepseCsv, type CsvUploadResponse } from "@/lib/api";

interface CsvUploadModalProps {
  open: boolean;
  onClose: () => void;
  onSuccess: () => void;
}

type DatasetType =
  | "ohlcv"
  | "floorsheet"
  | "corporate_actions"
  | "fundamentals"
  | "nrb_macro";

export function CsvUploadModal({ open, onClose, onSuccess }: CsvUploadModalProps) {
  const [datasetType, setDatasetType] = useState<DatasetType>("ohlcv");
  const [file, setFile] = useState<File | null>(null);
  const [triggerPipeline, setTriggerPipeline] = useState<boolean>(true);
  const [submitting, setSubmitting] = useState<boolean>(false);
  const [response, setResponse] = useState<CsvUploadResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  if (!open) return null;

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!file) return;
    setSubmitting(true);
    setError(null);
    setResponse(null);
    try {
      const res = await uploadNepseCsv(file, datasetType, triggerPipeline);
      setResponse(res);
      onSuccess();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm">
      <div className="w-full max-w-lg rounded-xl border border-slate-700 bg-[#0d1321] p-5 shadow-2xl">
        <div className="flex items-center justify-between border-b border-slate-800 pb-3">
          <div className="flex items-center gap-2">
            <FileSpreadsheet className="h-5 w-5 text-sky-400" />
            <h3 className="text-sm font-semibold text-slate-100">
              Upload Real NEPSE CSV Data
            </h3>
          </div>
          <button
            onClick={onClose}
            className="rounded p-1 text-slate-400 hover:bg-slate-800 hover:text-slate-200"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="mt-4 space-y-4 text-xs">
          <div>
            <label className="mb-1 block text-slate-300">Dataset Schema</label>
            <select
              value={datasetType}
              onChange={(e) => setDatasetType(e.target.value as DatasetType)}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-slate-100 focus:border-sky-500 focus:outline-none"
            >
              <option value="ohlcv">Daily OHLCV / Sector Indices (Date, Symbol, Sector, OHLCV, Diff_Pct)</option>
              <option value="floorsheet">Daily Floorsheet (Contract_No, Date, Symbol, Buyer/Seller Broker...)</option>
              <option value="corporate_actions">Corporate Actions (Book_Closure_Date, Bonus/Right/Cash...)</option>
              <option value="fundamentals">Quarterly Fundamentals (EPS, PE, Book Value, BFI NPL%)</option>
              <option value="nrb_macro">NRB Monetary Policy Macro (CD Ratio, Interbank, Base Rate)</option>
            </select>
          </div>

          <div>
            <label className="mb-1 block text-slate-300">CSV File</label>
            <input
              type="file"
              accept=".csv"
              onChange={(e) => setFile(e.target.files?.[0] ?? null)}
              className="w-full rounded-lg border border-dashed border-slate-700 bg-slate-950/70 p-3 text-slate-300 file:mr-3 file:rounded file:border-0 file:bg-sky-500/20 file:px-3 file:py-1 file:text-xs file:font-medium file:text-sky-300"
            />
          </div>

          <label className="flex items-center gap-2 text-slate-300">
            <input
              type="checkbox"
              checked={triggerPipeline}
              onChange={(e) => setTriggerPipeline(e.target.checked)}
              className="accent-sky-400"
            />
            <span>Run Phase 1 → Phase 2 → Live Phase 3 Inference immediately</span>
          </label>

          {error && (
            <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-2.5 text-rose-300">
              {error}
            </div>
          )}

          {response && (
            <div className="rounded-lg border border-emerald-500/40 bg-emerald-500/10 p-3 text-emerald-200">
              <div className="flex items-center gap-1.5 font-semibold">
                <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                {response.message}
              </div>
              {response.latest_date && (
                <div className="mt-1 font-mono text-[11px] text-emerald-300/80">
                  Latest Date: {response.latest_date} · Scored Scrips:{" "}
                  {response.live_signals_scored}
                </div>
              )}
            </div>
          )}

          <div className="flex justify-end gap-2 pt-2">
            <button
              type="button"
              onClick={onClose}
              className="rounded-lg border border-slate-700 px-3.5 py-2 text-slate-300 hover:bg-slate-800"
            >
              Close
            </button>
            <button
              type="submit"
              disabled={!file || submitting}
              className="inline-flex items-center gap-1.5 rounded-lg bg-sky-500 px-4 py-2 font-semibold text-slate-950 transition hover:bg-sky-400 disabled:cursor-not-allowed disabled:opacity-50"
            >
              <Upload className="h-3.5 w-3.5" />
              {submitting ? "Ingesting & Scoring..." : "Upload & Process"}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
