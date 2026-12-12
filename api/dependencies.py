"""Data Artifact Service & Live Production Ensemble Inference for FastAPI.

Provides mtime-aware caching over Parquet datasets and executes live latest-date
scoring using the serialized Phase 3 production models (LightGBM, XGBoost,
PyTorch GRU-Attention, FoldPreprocessor, CalibratedMetaEnsemble) + TreeSHAP.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch

from backtest.stock_optimizer import PerStockParameterOptimizer, StockOptimalProfile
from config.settings import Settings, get_settings
from data_pipeline.database import ParquetStore
from features.pipeline import ALL_FEATURE_COLUMNS
from models.meta_ensemble import CalibratedMetaEnsemble
from models.sequence_nn import (
    SECTOR_TO_ID,
    NepseTemporalAttentionNet,
    build_causal_sequence_windows,
    encode_sector_ids,
)
from models.tabular_gbdt import (
    compute_multiclass_tree_shap,
    serialize_top_shap_attributions,
)
from models.validation import FoldPreprocessor


class NepseDataService:
    """Thread-safe artifact loader & live latest-day inference engine."""

    def __init__(
        self,
        settings: Settings | None = None,
        artifacts_dir: Path | str = Path("models/artifacts"),
    ) -> None:
        self.settings = settings or get_settings()
        self.parquet = ParquetStore(self.settings.processed_data_dir)
        self.artifacts_dir = Path(artifacts_dir)

        self._df_cache: dict[str, tuple[float, pd.DataFrame]] = {}
        self._live_signals_cache: tuple[float, pd.DataFrame] | None = None
        self._models_cache: dict[str, Any] | None = None
        self._stock_profiles_cache: tuple[float, dict[str, StockOptimalProfile]] | None = None

    def invalidate_cache(self) -> None:
        """Clear cached Parquet tables and live signals after new CSV ingestion."""
        self._df_cache.clear()
        self._live_signals_cache = None
        self._stock_profiles_cache = None

    def get_stock_optimal_profiles(
        self,
        force_recompute: bool = False,
    ) -> dict[str, StockOptimalProfile]:
        """Load or compute per-stock optimized NEPSE parameters with mtime caching."""
        optimizer = PerStockParameterOptimizer(settings=self.settings)
        params_path = optimizer.output_path()

        if force_recompute or not params_path.exists():
            profiles = optimizer.optimize_all(save=True)
            mtime = params_path.stat().st_mtime
            self._stock_profiles_cache = (mtime, profiles)
            return profiles

        mtime = params_path.stat().st_mtime
        if self._stock_profiles_cache is not None and self._stock_profiles_cache[0] == mtime:
            return self._stock_profiles_cache[1]

        profiles = PerStockParameterOptimizer.load_profiles(self.settings.processed_data_dir)
        self._stock_profiles_cache = (mtime, profiles)
        return profiles

    def read_parquet(self, filename: str) -> pd.DataFrame:
        """Read a Parquet artifact with automatic mtime-based invalidation."""
        path = self.parquet.path_for(filename)
        if not path.exists():
            raise FileNotFoundError(f"Required processed dataset missing: {path}")
        mtime = path.stat().st_mtime
        cached = self._df_cache.get(filename)
        if cached is not None and cached[0] == mtime:
            return cached[1]
        df = self.parquet.read(filename)
        self._df_cache[filename] = (mtime, df)
        return df

    def _load_production_models(self) -> dict[str, Any]:
        """Lazy-load serialized Phase 3 ensemble artifacts from ``models/artifacts/``."""
        if self._models_cache is not None:
            return self._models_cache

        meta_json = json.loads(
            (self.artifacts_dir / "training_metadata.json").read_text(encoding="utf-8")
        )
        lgb_model = joblib.load(self.artifacts_dir / "lgb_model.joblib")
        xgb_model = joblib.load(self.artifacts_dir / "xgb_model.joblib")
        prep: FoldPreprocessor = joblib.load(self.artifacts_dir / "fold_preprocessor.joblib")
        meta_ensemble: CalibratedMetaEnsemble = joblib.load(
            self.artifacts_dir / "meta_ensemble.joblib"
        )

        ckpt = torch.load(
            self.artifacts_dir / "sequence_nn.pt",
            map_location="cpu",
            weights_only=False,
        )
        seq_net = NepseTemporalAttentionNet(
            n_features=int(ckpt["n_features"]),
            n_sectors=len(SECTOR_TO_ID),
            hidden_dim=int(ckpt["hidden_dim"]),
            sector_embed_dim=int(ckpt["sector_embed_dim"]),
            num_heads=int(ckpt["num_heads"]),
            dropout=float(ckpt["dropout"]),
        )
        seq_net.load_state_dict(ckpt["state_dict"])
        seq_net.eval()

        self._models_cache = {
            "metadata": meta_json,
            "lgb": lgb_model,
            "xgb": xgb_model,
            "prep": prep,
            "meta": meta_ensemble,
            "seq_net": seq_net,
            "seq_len": int(ckpt["seq_len"]),
            "feature_columns": list(meta_json.get("feature_columns", ALL_FEATURE_COLUMNS)),
        }
        return self._models_cache

    def get_latest_live_signals(self) -> pd.DataFrame:
        """Score the latest trading date per scrip using production ensemble + TreeSHAP.

        Automatically refreshes whenever ``features_matrix.parquet`` changes on disk.
        """
        fm_path = self.parquet.path_for(ParquetStore.FEATURES_MATRIX)
        mtime = fm_path.stat().st_mtime
        if self._live_signals_cache is not None and self._live_signals_cache[0] == mtime:
            return self._live_signals_cache[1]

        features_df = self.read_parquet(ParquetStore.FEATURES_MATRIX).copy()
        features_df["Date"] = pd.to_datetime(features_df["Date"]).dt.normalize()
        features_df = features_df.sort_values(["Symbol", "Date"]).reset_index(drop=True)

        models = self._load_production_models()
        feature_cols: list[str] = models["feature_columns"]

        # Identify the latest row index for every scrip
        latest_idx = features_df.groupby("Symbol", sort=False).tail(1).index.to_numpy(dtype=np.int64)
        latest_df = features_df.iloc[latest_idx].copy().reset_index(drop=True)

        X_all_raw = features_df[feature_cols].to_numpy(dtype=np.float64)
        X_latest_raw = X_all_raw[latest_idx]

        # Base Learner 1A & 1B: LightGBM + XGBoost
        p_lgb = models["lgb"].predict_proba(X_latest_raw).astype(np.float64)
        p_xgb = models["xgb"].predict_proba(X_latest_raw).astype(np.float64)

        # Base Learner 2: PyTorch Temporal Attention + GRU on causal 20-day windows
        X_all_scaled = models["prep"].transform(X_all_raw)
        symbols_all = features_df["Symbol"].to_numpy(dtype=object)
        sector_ids_latest = encode_sector_ids(latest_df["Sector"])
        X_seq_latest = build_causal_sequence_windows(
            X_all_scaled, symbols_all, latest_idx, seq_len=models["seq_len"]
        )
        with torch.no_grad():
            logits = models["seq_net"](
                torch.tensor(X_seq_latest, dtype=torch.float32),
                torch.tensor(sector_ids_latest, dtype=torch.long),
            )
            p_seq = torch.softmax(logits, dim=-1).cpu().numpy().astype(np.float64)

        # Calibrated Meta-Ensemble + Conviction + Regime-clipped Expected 5D Range
        bundle = models["meta"].predict(p_lgb, p_xgb, p_seq, latest_df)

        # TreeSHAP attributions for live signals
        shap_3d = compute_multiclass_tree_shap(models["lgb"], X_latest_raw)
        shap_json = serialize_top_shap_attributions(
            shap_3d, feature_cols, bundle.predicted_class, top_k=5
        )

        latest_df["Meta_Prob_Bear"] = bundle.probs[:, 0]
        latest_df["Meta_Prob_Neut"] = bundle.probs[:, 1]
        latest_df["Meta_Prob_Bull"] = bundle.probs[:, 2]
        latest_df["Predicted_Class"] = bundle.predicted_class
        latest_df["Predicted_Label"] = bundle.predicted_label
        latest_df["Conviction_Score"] = bundle.conviction_score
        latest_df["Model_Agreement"] = np.round(bundle.model_agreement, 4)
        latest_df["Expected_Ret_Low"] = bundle.expected_ret_low
        latest_df["Expected_Ret_High"] = bundle.expected_ret_high
        latest_df["Top_SHAP_Drivers_JSON"] = shap_json

        self._live_signals_cache = (mtime, latest_df)
        return latest_df


@lru_cache(maxsize=1)
def get_data_service() -> NepseDataService:
    """Return singleton ``NepseDataService`` for FastAPI dependency injection."""
    return NepseDataService()
