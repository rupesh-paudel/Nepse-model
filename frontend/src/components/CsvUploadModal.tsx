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
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/45 p-4 backdrop-blur-sm">
      <div className="w-full max-w-lg rounded-2xl border border-slate-200 bg-white p-6 shadow-2xl">
        <div className="flex items-center justify-between border-b border-slate-100 pb-3">
          <div className="flex items-center gap-2">
            <FileSpreadsheet className="h-5 w-5 text-emerald-600" />
            <h3 className="text-base font-semibold text-slate-900">
              Upload NEPSE Market Data (CSV)
            </h3>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-600"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="mt-4 space-y-4 text-sm">
          <div>
            <label className="mb-1.5 block font-medium text-slate-700">
              Data Type
            </label>
            <select
              value={datasetType}
              onChange={(e) => setDatasetType(e.target.value as DatasetType)}
              className="w-full rounded-xl border border-slate-300 bg-white px-3 py-2.5 text-sm text-slate-800 focus:border-emerald-500 focus:outline-none focus:ring-2 focus:ring-emerald-500/20"
            >
              <option value="ohlcv">Daily Stock Prices (OHLCV)</option>
              <option value="floorsheet">Daily Broker Floorsheet</option>
              <option value="corporate_actions">Bonus / Right / Dividend History</option>
              <option value="fundamentals">Company Financials (EPS, P/E, Book Value)</option>
              <option value="nrb_macro">NRB Interest &amp; Liquidity Rates</option>
            </select>
          </div>

          <div>
            <label className="mb-1.5 block font-medium text-slate-700">
              Choose CSV File
            </label>
            <input
              type="file"
              accept=".csv"
              onChange={(e) => setFile(e.target.files?.[0] ?? null)}
              className="w-full rounded-xl border border-dashed border-slate-300 bg-slate-50 p-3 text-sm text-slate-600 file:mr-3 file:rounded-lg file:border-0 file:bg-emerald-50 file:px-3 file:py-1.5 file:text-xs file:font-semibold file:text-emerald-700 hover:file:bg-emerald-100"
            />
          </div>

          <label className="flex items-center gap-2.5 text-xs text-slate-600">
            <input
              type="checkbox"
              checked={triggerPipeline}
              onChange={(e) => setTriggerPipeline(e.target.checked)}
              className="h-4 w-4 rounded border-slate-300 text-emerald-600 focus:ring-emerald-500"
            />
            Automatically update stock recommendations right after upload
          </label>

          {error && (
            <div className="rounded-xl border border-rose-200 bg-rose-50 px-3.5 py-2.5 text-xs text-rose-700">
              {error}
            </div>
          )}

          {response && (
            <div className="flex items-start gap-2 rounded-xl border border-emerald-200 bg-emerald-50 px-3.5 py-2.5 text-xs text-emerald-800">
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" />
              <div>
                <div className="font-semibold">{response.message}</div>
                {response.latest_date && (
                  <div className="mt-0.5 text-emerald-700">
                    Updated through {response.latest_date} ({response.live_signals_scored} stocks refreshed)
                  </div>
                )}
              </div>
            </div>
          )}

          <div className="flex justify-end gap-2 pt-2">
            <button
              type="button"
              onClick={onClose}
              className="rounded-xl border border-slate-200 px-4 py-2 text-xs font-medium text-slate-600 hover:bg-slate-50"
            >
              Close
            </button>
            <button
              type="submit"
              disabled={!file || submitting}
              className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 px-4 py-2 text-xs font-semibold text-white shadow-sm hover:bg-emerald-700 disabled:cursor-not-allowed disabled:opacity-50"
            >
              <Upload className="h-3.5 w-3.5" />
              {submitting ? "Updating..." : "Upload & Refresh"}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
