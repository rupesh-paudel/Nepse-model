"""Phase 3 Full Walk-Forward Training, Calibration & Artifact Pipeline.

Executes strict expanding-window Purged Walk-Forward Cross-Validation across
``data/processed/features_matrix.parquet`` for:
1. Regularized LightGBM Classifier + out-of-fold TreeSHAP attributions
2. Regularized XGBoost Classifier
3. PyTorch Multi-Head Attention + GRU Sequence Model (20-day rolling windows)
4. Regime-conditioned Calibrated Stacking Meta-Ensemble

Persists:
- ``data/processed/oof_predictions.parquet`` (all out-of-fold predictions,
  probabilities, conviction scores, expected 5D return bounds, and top-5 SHAP
  drivers per prediction)
- ``models/artifacts/`` (fitted production models, scalers, meta-ensemble,
  and evaluation + global SHAP summary JSON)
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, log_loss

from config.nepse_constants import SignalDirection
from config.settings import Settings, get_settings
from data_pipeline.database import ParquetStore
from features.pipeline import ALL_FEATURE_COLUMNS
from models.meta_ensemble import (
    CalibratedMetaEnsemble,
    compute_conviction_score,
    compute_inter_model_agreement,
    compute_regime_clipped_return_range,
)
from models.sequence_nn import (
    TemporalSequenceLearner,
    build_causal_sequence_windows,
    encode_sector_ids,
)
from models.tabular_gbdt import (
    LightGBMBaseLearner,
    XGBoostBaseLearner,
    compute_multiclass_tree_shap,
    serialize_top_shap_attributions,
    summarize_global_shap,
)
from models.validation import FoldPreprocessor, PurgedWalkForwardSplitter


@dataclass(frozen=True)
class ModelMetrics:
    """Standardized multiclass probabilistic & ranking metrics."""

    model_name: str
    n_samples: int
    log_loss: float
    brier_score: float
    macro_f1: float
    accuracy: float
    precision_at_top10_pct: float
    bullish_precision_at_top10_pct: float
    bullish_top10_mean_5d_ret: float


@dataclass(frozen=True)
class Phase3TrainSummary:
    """End-to-end Phase 3 walk-forward evaluation and artifact manifest."""

    oof_predictions_path: Path
    artifacts_dir: Path
    n_folds: int
    oof_rows: int
    meta_oos_rows: int
    metrics: dict[str, ModelMetrics]
    top_shap_features: list[dict[str, float | str]]


def multiclass_brier_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Compute multiclass Brier score: mean over samples of sum_c (p_c - y_c)^2."""
    n = len(y_true)
    one_hot = np.zeros((n, 3), dtype=np.float64)
    one_hot[np.arange(n), y_true.astype(np.int64)] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def evaluate_predictions(
    model_name: str,
    y_true: np.ndarray,
    probs: np.ndarray,
    conviction: np.ndarray,
    fwd_5d_returns: np.ndarray,
) -> ModelMetrics:
    """Compute Log-Loss, Brier Score, Macro-F1, and Precision@Top-10% Conviction."""
    y_int = y_true.astype(np.int64)
    safe_probs = np.clip(probs, 1e-7, 1.0)
    safe_probs = safe_probs / safe_probs.sum(axis=1, keepdims=True)
    preds = np.argmax(safe_probs, axis=1)

    ll = float(log_loss(y_int, safe_probs, labels=[0, 1, 2]))
    brier = multiclass_brier_score(y_int, safe_probs)
    mf1 = float(f1_score(y_int, preds, average="macro", labels=[0, 1, 2], zero_division=0))
    acc = float(np.mean(preds == y_int))

    # Precision@Top-10% highest-conviction predictions across all classes
    top_k = max(10, int(np.ceil(0.10 * len(y_int))))
    top_idx = np.argsort(conviction)[::-1][:top_k]
    prec_top10 = float(np.mean(preds[top_idx] == y_int[top_idx]))

    # Long-only NEPSE metric: Precision & realized 5D return among top-10% P(Bullish) signals
    bull_score = safe_probs[:, 2] * (0.5 + 0.5 * (conviction / 100.0))
    bull_top_idx = np.argsort(bull_score)[::-1][:top_k]
    bull_prec_top10 = float(np.mean(y_int[bull_top_idx] == 2))
    bull_mean_ret = float(np.nanmean(fwd_5d_returns[bull_top_idx]))

    return ModelMetrics(
        model_name=model_name,
        n_samples=len(y_int),
        log_loss=round(ll, 5),
        brier_score=round(brier, 5),
        macro_f1=round(mf1, 5),
        accuracy=round(acc, 5),
        precision_at_top10_pct=round(prec_top10, 5),
        bullish_precision_at_top10_pct=round(bull_prec_top10, 5),
        bullish_top10_mean_5d_ret=round(bull_mean_ret, 5),
    )


class NepseEnsembleTrainer:
    """Orchestrates purged walk-forward training, stacking, SHAP, and artifact persistence."""

    def __init__(
        self,
        settings: Settings | None = None,
        parquet_store: ParquetStore | None = None,
        artifacts_dir: Path | str = Path("models/artifacts"),
        n_splits: int = 6,
        min_train_days: int = 240,
        purge_gap_days: int = 5,
        embargo_days: int = 2,
        seq_len: int = 20,
        seq_max_epochs: int = 18,
        seed: int = 42,
    ) -> None:
        self.settings = settings or get_settings()
        self.parquet = parquet_store or ParquetStore(self.settings.processed_data_dir)
        self.artifacts_dir = Path(artifacts_dir)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)

        self.n_splits = n_splits
        self.min_train_days = min_train_days
        self.purge_gap_days = purge_gap_days
        self.embargo_days = embargo_days
        self.seq_len = seq_len
        self.seq_max_epochs = seq_max_epochs
        self.seed = seed

    def run(self) -> Phase3TrainSummary:
        """Execute full purged walk-forward CV, meta-stacking, and production artifact saving."""
        full_df = self.parquet.read(ParquetStore.FEATURES_MATRIX)
        full_df["Date"] = pd.to_datetime(full_df["Date"]).dt.normalize()
        full_df = full_df.sort_values(["Symbol", "Date"]).reset_index(drop=True)

        feature_cols = [c for c in ALL_FEATURE_COLUMNS if c in full_df.columns]
        X_all_raw = full_df[feature_cols].to_numpy(dtype=np.float64)
        symbols_all = full_df["Symbol"].to_numpy(dtype=object)
        sector_ids_all = encode_sector_ids(full_df["Sector"])

        trainable_mask = full_df["Is_Trainable_Row"].astype(bool).to_numpy()
        trainable_global_idx = np.flatnonzero(trainable_mask)
        train_df = full_df.iloc[trainable_global_idx].reset_index(drop=True)

        unique_train_dates = int(train_df["Date"].nunique())
        total_gap = self.purge_gap_days + self.embargo_days
        eff_min_train = self.min_train_days
        eff_n_splits = self.n_splits
        if unique_train_dates - eff_min_train - total_gap < eff_n_splits * 10:
            eff_min_train = max(45, int(unique_train_dates * 0.42))
            avail = max(20, unique_train_dates - eff_min_train - total_gap)
            eff_n_splits = max(2, min(self.n_splits, avail // 18))

        splitter = PurgedWalkForwardSplitter(
            n_splits=eff_n_splits,
            min_train_days=eff_min_train,
            purge_gap_days=self.purge_gap_days,
            embargo_days=self.embargo_days,
        )
        folds = splitter.split(train_df, date_col="Date")

        # Storage for strictly out-of-fold base learner predictions & TreeSHAP
        oof_records: list[pd.DataFrame] = []
        oof_shap_blocks: list[np.ndarray] = []

        for fold in folds:
            tr_local = fold.train_indices
            va_local = fold.val_indices

            tr_global = trainable_global_idx[tr_local]
            va_global = trainable_global_idx[va_local]

            X_tr_raw = X_all_raw[tr_global]
            X_va_raw = X_all_raw[va_global]
            y_tr = train_df.loc[tr_local, "Target_Class"].to_numpy(dtype=np.int64)
            y_va = train_df.loc[va_local, "Target_Class"].to_numpy(dtype=np.int64)

            # 1. Fit fold-isolated preprocessor strictly on training fold
            prep = FoldPreprocessor(scaler_type="robust")
            prep.fit(X_tr_raw)
            X_all_scaled = prep.transform(X_all_raw)

            # 2. Base Learner 1A: Regularized LightGBM + Out-of-Fold TreeSHAP
            lgb_learner = LightGBMBaseLearner(random_state=self.seed + fold.fold_id)
            lgb_out = lgb_learner.fit(X_tr_raw, y_tr, X_va_raw, y_va)
            p_lgb_va = lgb_out.val_probs

            shap_va = compute_multiclass_tree_shap(lgb_out.model, X_va_raw)
            oof_shap_blocks.append(shap_va)

            # 3. Base Learner 1B: Regularized XGBoost
            xgb_learner = XGBoostBaseLearner(random_state=self.seed + fold.fold_id)
            xgb_out = xgb_learner.fit(X_tr_raw, y_tr, X_va_raw, y_va)
            p_xgb_va = xgb_out.val_probs

            # 4. Base Learner 2: PyTorch Temporal Attention + GRU Sequence Model
            X_seq_tr = build_causal_sequence_windows(
                X_all_scaled, symbols_all, tr_global, seq_len=self.seq_len
            )
            X_seq_va = build_causal_sequence_windows(
                X_all_scaled, symbols_all, va_global, seq_len=self.seq_len
            )
            seq_learner = TemporalSequenceLearner(
                n_features=len(feature_cols),
                seq_len=self.seq_len,
                max_epochs=self.seq_max_epochs,
                seed=self.seed + fold.fold_id,
            )
            seq_out = seq_learner.fit(
                X_seq_tr,
                sector_ids_all[tr_global],
                y_tr,
                X_seq_va,
                sector_ids_all[va_global],
                y_va,
            )
            p_seq_va = seq_out.val_probs

            # Record out-of-fold validation frame
            fold_frame = train_df.iloc[va_local][
                [
                    "Date",
                    "Symbol",
                    "Sector",
                    "Close",
                    "Adj_Close",
                    "Liquidity_Score",
                    "Smart_Money_Status",
                    "Is_Post_2026_Regime",
                    "Norm_ATR_14",
                    "Daily_Circuit_Limit_Pct",
                    "Target_Fwd_5D_Return",
                    "Target_Class",
                    "Target_Label",
                ]
            ].copy()
            fold_frame["Fold_ID"] = fold.fold_id
            fold_frame["Global_Idx"] = va_global
            fold_frame["LGB_Prob_Bear"] = p_lgb_va[:, 0]
            fold_frame["LGB_Prob_Neut"] = p_lgb_va[:, 1]
            fold_frame["LGB_Prob_Bull"] = p_lgb_va[:, 2]
            fold_frame["XGB_Prob_Bear"] = p_xgb_va[:, 0]
            fold_frame["XGB_Prob_Neut"] = p_xgb_va[:, 1]
            fold_frame["XGB_Prob_Bull"] = p_xgb_va[:, 2]
            fold_frame["SEQ_Prob_Bear"] = p_seq_va[:, 0]
            fold_frame["SEQ_Prob_Neut"] = p_seq_va[:, 1]
            fold_frame["SEQ_Prob_Bull"] = p_seq_va[:, 2]
            oof_records.append(fold_frame)

        oof_df = pd.concat(oof_records, ignore_index=True)
        oof_shap_all = np.concatenate(oof_shap_blocks, axis=0)

        # 5. Strictly Out-of-Sample Expanding Meta-Ensemble Stacking across OOF Folds
        # Fold 0 bootstraps base average; Folds 1..K-1 train Meta strictly on prior OOF folds
        # with a purge gap so meta-calibration itself has zero leakage.
        meta_probs_all = np.zeros((len(oof_df), 3), dtype=np.float64)
        meta_conv_all = np.zeros(len(oof_df), dtype=np.float64)
        meta_agree_all = np.zeros(len(oof_df), dtype=np.float64)
        meta_low_all = np.zeros(len(oof_df), dtype=np.float64)
        meta_high_all = np.zeros(len(oof_df), dtype=np.float64)
        meta_is_oos = np.zeros(len(oof_df), dtype=bool)

        lgb_cols = ["LGB_Prob_Bear", "LGB_Prob_Neut", "LGB_Prob_Bull"]
        xgb_cols = ["XGB_Prob_Bear", "XGB_Prob_Neut", "XGB_Prob_Bull"]
        seq_cols = ["SEQ_Prob_Bear", "SEQ_Prob_Neut", "SEQ_Prob_Bull"]

        unique_folds = sorted(oof_df["Fold_ID"].unique())
        for f_id in unique_folds:
            cur_mask = (oof_df["Fold_ID"] == f_id).to_numpy()
            cur_df = oof_df.loc[cur_mask]
            p_l = cur_df[lgb_cols].to_numpy(dtype=np.float64)
            p_x = cur_df[xgb_cols].to_numpy(dtype=np.float64)
            p_s = cur_df[seq_cols].to_numpy(dtype=np.float64)

            if f_id == unique_folds[0]:
                # Initial OOF fold: blended base average (not counted in meta_is_oos)
                avg_p = (0.45 * p_l + 0.35 * p_x + 0.20 * p_s)
                avg_p = avg_p / avg_p.sum(axis=1, keepdims=True)
                agree = compute_inter_model_agreement(p_l, p_x, p_s)
                conv = compute_conviction_score(avg_p, agree)
                low_r, high_r = compute_regime_clipped_return_range(
                    avg_p,
                    cur_df["Norm_ATR_14"].to_numpy(dtype=np.float64),
                    cur_df["Daily_Circuit_Limit_Pct"].to_numpy(dtype=np.float64),
                )
                meta_probs_all[cur_mask] = avg_p
                meta_agree_all[cur_mask] = agree
                meta_conv_all[cur_mask] = conv
                meta_low_all[cur_mask] = low_r
                meta_high_all[cur_mask] = high_r
            else:
                # Train CalibratedMetaEnsemble strictly on earlier OOF folds
                # purging the final (purge + embargo) calendar days before cur_df min date
                cur_start = cur_df["Date"].min()
                prior_mask = (oof_df["Fold_ID"] < f_id).to_numpy()
                prior_dates = np.sort(oof_df.loc[prior_mask, "Date"].unique())
                gap = self.purge_gap_days + self.embargo_days
                if len(prior_dates) > gap:
                    cutoff_dt = pd.Timestamp(prior_dates[-gap - 1])
                    meta_tr_mask = prior_mask & (oof_df["Date"] <= cutoff_dt).to_numpy()
                else:
                    meta_tr_mask = prior_mask

                tr_sub = oof_df.loc[meta_tr_mask]
                meta = CalibratedMetaEnsemble(
                    calibration_method="sigmoid",
                    cv_folds=3,
                    random_state=self.seed + int(f_id),
                )
                meta.fit(
                    tr_sub[lgb_cols].to_numpy(dtype=np.float64),
                    tr_sub[xgb_cols].to_numpy(dtype=np.float64),
                    tr_sub[seq_cols].to_numpy(dtype=np.float64),
                    tr_sub,
                    tr_sub["Target_Class"].to_numpy(dtype=np.int64),
                )
                bundle = meta.predict(p_l, p_x, p_s, cur_df)
                meta_probs_all[cur_mask] = bundle.probs
                meta_agree_all[cur_mask] = bundle.model_agreement
                meta_conv_all[cur_mask] = bundle.conviction_score
                meta_low_all[cur_mask] = bundle.expected_ret_low
                meta_high_all[cur_mask] = bundle.expected_ret_high
                meta_is_oos[cur_mask] = True

        pred_cls_all = np.argmax(meta_probs_all, axis=1).astype(np.int64)
        label_lut = np.array(
            [
                SignalDirection.BEARISH.value,
                SignalDirection.NEUTRAL.value,
                SignalDirection.BULLISH.value,
            ],
            dtype=object,
        )

        oof_df["Meta_Prob_Bear"] = meta_probs_all[:, 0]
        oof_df["Meta_Prob_Neut"] = meta_probs_all[:, 1]
        oof_df["Meta_Prob_Bull"] = meta_probs_all[:, 2]
        oof_df["Predicted_Class"] = pred_cls_all
        oof_df["Predicted_Label"] = label_lut[pred_cls_all]
        oof_df["Conviction_Score"] = meta_conv_all
        oof_df["Model_Agreement"] = np.round(meta_agree_all, 4)
        oof_df["Expected_Ret_Low"] = meta_low_all
        oof_df["Expected_Ret_High"] = meta_high_all
        oof_df["Meta_Is_OOS"] = meta_is_oos
        oof_df["Top_SHAP_Drivers_JSON"] = serialize_top_shap_attributions(
            oof_shap_all, feature_cols, pred_cls_all, top_k=5
        )

        # Save out-of-fold predictions Parquet
        oof_path = self.parquet.write(
            oof_df.drop(columns=["Global_Idx"]),
            ParquetStore.OOF_PREDICTIONS,
            sort_by=["Date", "Symbol"],
            dedup_subset=["Date", "Symbol"],
        )

        # 6. Compute Out-of-Sample Evaluation Metrics (fairly aligned on Meta_Is_OOS rows)
        eval_sub = oof_df.loc[oof_df["Meta_Is_OOS"]].reset_index(drop=True)
        y_eval = eval_sub["Target_Class"].to_numpy(dtype=np.int64)
        ret_eval = eval_sub["Target_Fwd_5D_Return"].to_numpy(dtype=np.float64)

        p_lgb_ev = eval_sub[lgb_cols].to_numpy(dtype=np.float64)
        p_xgb_ev = eval_sub[xgb_cols].to_numpy(dtype=np.float64)
        p_seq_ev = eval_sub[seq_cols].to_numpy(dtype=np.float64)
        p_meta_ev = eval_sub[["Meta_Prob_Bear", "Meta_Prob_Neut", "Meta_Prob_Bull"]].to_numpy(
            dtype=np.float64
        )
        conv_eval = eval_sub["Conviction_Score"].to_numpy(dtype=np.float64)

        metrics_map: dict[str, ModelMetrics] = {
            "lightgbm": evaluate_predictions(
                "LightGBM",
                y_eval,
                p_lgb_ev,
                compute_conviction_score(p_lgb_ev, np.ones(len(y_eval))),
                ret_eval,
            ),
            "xgboost": evaluate_predictions(
                "XGBoost",
                y_eval,
                p_xgb_ev,
                compute_conviction_score(p_xgb_ev, np.ones(len(y_eval))),
                ret_eval,
            ),
            "sequence_nn": evaluate_predictions(
                "PyTorch_GRU_Attention",
                y_eval,
                p_seq_ev,
                compute_conviction_score(p_seq_ev, np.ones(len(y_eval))),
                ret_eval,
            ),
            "meta_ensemble": evaluate_predictions(
                "Calibrated_Meta_Ensemble",
                y_eval,
                p_meta_ev,
                conv_eval,
                ret_eval,
            ),
        }

        top_shap = summarize_global_shap(oof_shap_all, feature_cols, top_k=15)

        # 7. Fit Final Production Artifacts on Full History & Save to models/artifacts/
        self._fit_and_save_production_artifacts(
            full_df=full_df,
            train_df=train_df,
            trainable_global_idx=trainable_global_idx,
            X_all_raw=X_all_raw,
            symbols_all=symbols_all,
            sector_ids_all=sector_ids_all,
            oof_df=oof_df,
            feature_cols=feature_cols,
            metrics_map=metrics_map,
            top_shap=top_shap,
        )

        return Phase3TrainSummary(
            oof_predictions_path=oof_path,
            artifacts_dir=self.artifacts_dir,
            n_folds=len(folds),
            oof_rows=len(oof_df),
            meta_oos_rows=len(eval_sub),
            metrics=metrics_map,
            top_shap_features=top_shap,
        )

    def _fit_and_save_production_artifacts(
        self,
        full_df: pd.DataFrame,
        train_df: pd.DataFrame,
        trainable_global_idx: np.ndarray,
        X_all_raw: np.ndarray,
        symbols_all: np.ndarray,
        sector_ids_all: np.ndarray,
        oof_df: pd.DataFrame,
        feature_cols: list[str],
        metrics_map: dict[str, ModelMetrics],
        top_shap: list[dict[str, float | str]],
    ) -> None:
        """Fit final production models on all labeled data and serialize artifacts."""
        # Chronological 90/10 tail split (with purge gap) purely for early stopping
        unique_dates = np.sort(train_df["Date"].unique())
        es_split_pos = int(len(unique_dates) * 0.90)
        es_val_start = pd.Timestamp(unique_dates[es_split_pos])
        gap = self.purge_gap_days + self.embargo_days
        es_tr_end = pd.Timestamp(unique_dates[max(10, es_split_pos - gap - 1)])

        tr_mask = (train_df["Date"] <= es_tr_end).to_numpy()
        es_mask = (train_df["Date"] >= es_val_start).to_numpy()

        tr_glob = trainable_global_idx[tr_mask]
        es_glob = trainable_global_idx[es_mask]
        y_tr = train_df.loc[tr_mask, "Target_Class"].to_numpy(dtype=np.int64)
        y_es = train_df.loc[es_mask, "Target_Class"].to_numpy(dtype=np.int64)

        prep = FoldPreprocessor(scaler_type="robust").fit(X_all_raw[tr_glob])
        X_all_scaled = prep.transform(X_all_raw)

        lgb_final = LightGBMBaseLearner(random_state=self.seed)
        lgb_final.fit(X_all_raw[tr_glob], y_tr, X_all_raw[es_glob], y_es)

        xgb_final = XGBoostBaseLearner(random_state=self.seed)
        xgb_final.fit(X_all_raw[tr_glob], y_tr, X_all_raw[es_glob], y_es)

        X_seq_tr = build_causal_sequence_windows(X_all_scaled, symbols_all, tr_glob, self.seq_len)
        X_seq_es = build_causal_sequence_windows(X_all_scaled, symbols_all, es_glob, self.seq_len)
        seq_final = TemporalSequenceLearner(
            n_features=len(feature_cols),
            seq_len=self.seq_len,
            max_epochs=self.seq_max_epochs,
            seed=self.seed,
        )
        seq_final.fit(
            X_seq_tr,
            sector_ids_all[tr_glob],
            y_tr,
            X_seq_es,
            sector_ids_all[es_glob],
            y_es,
        )

        # Fit final calibrated meta-ensemble on ALL out-of-fold base predictions
        meta_final = CalibratedMetaEnsemble(
            calibration_method="sigmoid",
            cv_folds=3,
            random_state=self.seed,
        )
        meta_final.fit(
            oof_df[["LGB_Prob_Bear", "LGB_Prob_Neut", "LGB_Prob_Bull"]].to_numpy(dtype=np.float64),
            oof_df[["XGB_Prob_Bear", "XGB_Prob_Neut", "XGB_Prob_Bull"]].to_numpy(dtype=np.float64),
            oof_df[["SEQ_Prob_Bear", "SEQ_Prob_Neut", "SEQ_Prob_Bull"]].to_numpy(dtype=np.float64),
            oof_df,
            oof_df["Target_Class"].to_numpy(dtype=np.int64),
        )

        # Persist serialized artifacts
        joblib.dump(lgb_final.model, self.artifacts_dir / "lgb_model.joblib")
        joblib.dump(xgb_final.model, self.artifacts_dir / "xgb_model.joblib")
        joblib.dump(prep, self.artifacts_dir / "fold_preprocessor.joblib")
        joblib.dump(meta_final, self.artifacts_dir / "meta_ensemble.joblib")
        if seq_final.model is not None:
            torch.save(
                {
                    "state_dict": seq_final.model.state_dict(),
                    "n_features": len(feature_cols),
                    "seq_len": self.seq_len,
                    "hidden_dim": seq_final.hidden_dim,
                    "sector_embed_dim": seq_final.sector_embed_dim,
                    "num_heads": seq_final.num_heads,
                    "dropout": seq_final.dropout,
                },
                self.artifacts_dir / "sequence_nn.pt",
            )

        metadata: dict[str, Any] = {
            "model_version": "nepse_ensemble_v1",
            "feature_columns": feature_cols,
            "seq_len": self.seq_len,
            "n_splits": self.n_splits,
            "purge_gap_days": self.purge_gap_days,
            "embargo_days": self.embargo_days,
            "date_min": pd.Timestamp(full_df["Date"].min()).date().isoformat(),
            "date_max": pd.Timestamp(full_df["Date"].max()).date().isoformat(),
            "metrics": {k: asdict(v) for k, v in metrics_map.items()},
            "top_shap_features": top_shap,
        }
        (self.artifacts_dir / "training_metadata.json").write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )


def run_phase3() -> Phase3TrainSummary:
    """Convenience entry point to execute Phase 3 walk-forward training."""
    return NepseEnsembleTrainer().run()


if __name__ == "__main__":
    summary = run_phase3()
    print(f"Saved OOF predictions: {summary.oof_predictions_path} ({summary.oof_rows:,} rows)")
    print(f"Saved artifacts: {summary.artifacts_dir}")
    for name, m in summary.metrics.items():
        print(
            f"  [{m.model_name}] LogLoss={m.log_loss:.4f} | Brier={m.brier_score:.4f} | "
            f"MacroF1={m.macro_f1:.4f} | Prec@Top10%={m.precision_at_top10_pct:.2%} | "
            f"BullPrec@Top10%={m.bullish_precision_at_top10_pct:.2%} "
            f"(Mean5DRet={m.bullish_top10_mean_5d_ret:+.2%})"
        )
