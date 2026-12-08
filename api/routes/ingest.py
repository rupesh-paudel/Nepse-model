"""Live NEPSE CSV Ingestion & Pipeline Trigger Route (Phase 1 -> Phase 2 -> Phase 3 Inference)."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
import pandas as pd

from api.dependencies import NepseDataService, get_data_service
from api.models import CsvUploadResponse
from data_pipeline.ingestors.floorsheet_ingestor import FloorsheetIngestor
from data_pipeline.ingestors.fundamental_ingestor import (
    CorporateActionIngestor,
    FundamentalIngestor,
)
from data_pipeline.ingestors.nrb_macro_ingestor import NRBMacroIngestor
from data_pipeline.ingestors.ohlcv_ingestor import OHLCVIngestor
from data_pipeline.pipeline import Phase1Pipeline
from features.pipeline import FeaturePipeline

router = APIRouter(prefix="/api/ingest", tags=["Data Ingestion"])

DATASET_SCHEMA_MAP: dict[str, tuple[str, ...]] = {
    "ohlcv": OHLCVIngestor.REQUIRED_COLUMNS,
    "floorsheet": FloorsheetIngestor.REQUIRED_COLUMNS,
    "corporate_actions": CorporateActionIngestor.REQUIRED_COLUMNS,
    "fundamentals": FundamentalIngestor.REQUIRED_COLUMNS,
    "nrb_macro": NRBMacroIngestor.REQUIRED_COLUMNS,
}


@router.post("/upload-csv", response_model=CsvUploadResponse)
async def upload_nepse_csv(
    file: UploadFile = File(...),
    dataset_type: Literal[
        "ohlcv", "floorsheet", "corporate_actions", "fundamentals", "nrb_macro"
    ] = Form(...),
    trigger_pipeline: bool = Form(default=True),
    service: NepseDataService = Depends(get_data_service),
) -> CsvUploadResponse:
    """Upload a real NEPSE CSV export and optionally run Phase 1 -> Phase 2 -> Live Inference."""
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are supported.")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")

    try:
        uploaded_df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {exc}") from exc

    required_cols = DATASET_SCHEMA_MAP[dataset_type]
    missing = [col for col in required_cols if col not in uploaded_df.columns]
    if missing:
        raise HTTPException(
            status_code=422,
            detail=f"CSV for '{dataset_type}' is missing required columns: {missing}",
        )

    # Sanitize filename and resolve destination path inside data/raw/
    safe_name = Path(file.filename).name.replace(" ", "_")
    raw_dir = service.settings.raw_data_dir

    if dataset_type == "ohlcv":
        dest_dir = raw_dir / "ohlcv"
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = dest_dir / f"uploaded_{safe_name}"
        uploaded_df.to_csv(dest_path, index=False)
    elif dataset_type == "floorsheet":
        dest_dir = raw_dir / "floorsheet"
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = dest_dir / f"uploaded_{safe_name}"
        uploaded_df.to_csv(dest_path, index=False)
    else:
        # Merge cleanly into single-file tables (corporate_actions / fundamentals / nrb_macro)
        dest_map = {
            "corporate_actions": service.settings.corporate_actions_csv,
            "fundamentals": service.settings.fundamentals_csv,
            "nrb_macro": service.settings.nrb_macro_csv,
        }
        dest_path = dest_map[dataset_type]
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        if dest_path.exists():
            existing = pd.read_csv(dest_path)
            combined = pd.concat([existing, uploaded_df], ignore_index=True)
            combined.to_csv(dest_path, index=False)
        else:
            uploaded_df.to_csv(dest_path, index=False)

    p1_rows: int | None = None
    p2_rows: int | None = None
    live_scored: int | None = None
    latest_date: str | None = None

    if trigger_pipeline:
        p1_summary = Phase1Pipeline(settings=service.settings).run()
        p2_summary = FeaturePipeline(settings=service.settings).run()
        service.invalidate_cache()
        live_df = service.get_latest_live_signals()

        p1_rows = p1_summary.equity_ohlcv_rows
        p2_rows = p2_summary.total_rows
        live_scored = len(live_df)
        latest_date = pd.Timestamp(live_df["Date"].max()).date().isoformat()

    return CsvUploadResponse(
        status="SUCCESS",
        dataset_type=dataset_type,
        saved_path=str(dest_path),
        rows_uploaded=len(uploaded_df),
        pipeline_triggered=trigger_pipeline,
        phase1_equity_rows=p1_rows,
        phase2_feature_rows=p2_rows,
        live_signals_scored=live_scored,
        latest_date=latest_date,
        message=(
            f"Ingested {len(uploaded_df):,} '{dataset_type}' rows and refreshed live signals."
            if trigger_pipeline
            else f"Validated and saved {len(uploaded_df):,} '{dataset_type}' rows."
        ),
    )
