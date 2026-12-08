# NEPSE Market Prediction & Quantitative Analytics Platform

Production-grade, end-to-end quantitative analytics, Smart Money floorsheet modeling, and T+2 friction-aware backtesting platform engineered specifically for the **Nepal Stock Exchange (NEPSE)**.

## NEPSE Domain Architecture
- **Date-Aware 2026 Regulatory Rules (`config/nepse_rules.py`):**
  - Pre-April 6, 2026: Sun–Thu trading week; Pre-April 20, 2026: ±10% stock bands, 4%/5%/6% index circuits.
  - From April 6 / April 20, 2026: Mon–Fri trading week; **±15%** stock bands (±5% pre-open), **5%** (15m) & **8%** (day) index circuits.
  - From Sept 22, 2026: Individual CGT **3.75%** (>365d) / **5.0%** (≤365d), Institutional **10%**, whole-trade tiered SEBON brokerage (`0.24%–0.36%`, Rs. 10 min), `0.015%` SEBON fee, Rs. 25 CDSC DP fee.
- **Phase 1 (`data_pipeline/`):** Modular OHLCV, Floorsheet, Corporate Action, Fundamental (incl. BFI NPL%), and NRB Macro ingestors; exact backward `CorporateActionAdjuster` across Bonus/Right/Cash Book Closure dates; circuit-lock & 20D turnover liquidity screener; SQLite (`data/nepse.db`, 1-line `.env` swap to PostgreSQL/TimescaleDB) + Parquet (`data/processed/`).
- **Phase 2 (`features/`):** 67 strictly causal features (verified zero look-ahead bias) covering Wilder RSI/MACD/BB/Norm-ATR/OBV/Volume Shock, Sector & NEPSE relative strength, 5D/15D Smart Money whale accumulation & Top-5 broker concentration, `nepali-datetime` Bikram Sambat seasonality (Ashadh squeeze, quarterly filings, Dashain/Tihar), and backward-only `merge_asof` Fundamentals & NRB Macro joins.
- **Phase 3 (`models/`):** Expanding-window Purged Walk-Forward CV (5D purge + 2D embargo, fold-isolated scalers), regularized LightGBM + TreeSHAP, XGBoost, PyTorch Multi-Head Attention + GRU sequence model (20-day windows + sector embeddings), and residual-shrunk `CalibratedClassifierCV` stacking Meta-Ensemble.
- **Phase 4 (`backtest/`):** Causal $T \to T+1$ Open simulator enforcing CDSC T+2 share & cash settlement lockouts, date-aware circuit-lock execution blocking, Meroshare WACC, inverse-volatility sizing, and NEPSE Index Buy-and-Hold benchmarking.
- **Phase 5 (`api/` + `frontend/`):** FastAPI REST backend (`/api/market/regime`, `/api/signals`, `/api/scrip/{symbol}`, `/api/backtest/simulate`, `/api/ingest/upload-csv`) + dark-mode Next.js / Tailwind / TradingView `lightweight-charts` quantitative terminal.

## Quickstart

### 1. One-Command Launch (Windows PowerShell)
```powershell
.\run_platform.ps1
```
To regenerate the 3.4-year dataset and re-run Phases 1–4 before launching:
```powershell
.\run_platform.ps1 -RebuildData
```

### 2. Manual Startup
**Backend (FastAPI on port 8000):**
```powershell
.venv\Scripts\python.exe -m uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```
**Frontend (Next.js on port 3000):**
```powershell
cd frontend
npm install
npm run dev
```

### 3. Run Full Verification Suite
```powershell
.venv\Scripts\python.exe -m pytest
```
