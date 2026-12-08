"""Regularized Gradient Boosted Decision Tree Base Learners & TreeSHAP Explainer.

Trains regularized multiclass LightGBM and XGBoost classifiers predicting
5-day forward NEPSE directional probabilities ``[Bearish, Neutral, Bullish]``
and extracts out-of-fold TreeSHAP feature attributions for model transparency.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import shap
import xgboost as xgb


@dataclass
class GBDTTrainOutput:
    """Trained GBDT model bundle and validation probabilities."""

    model: Any
    val_probs: np.ndarray
    best_iteration: int


class LightGBMBaseLearner:
    """Heavily regularized multiclass LightGBM classifier for NEPSE tabular alpha."""

    def __init__(
        self,
        n_estimators: int = 800,
        learning_rate: float = 0.03,
        num_leaves: int = 31,
        max_depth: int = 6,
        min_child_samples: int = 60,
        subsample: float = 0.8,
        colsample_bytree: float = 0.7,
        reg_alpha: float = 1.0,
        reg_lambda: float = 5.0,
        random_state: int = 42,
    ) -> None:
        if min_child_samples < 50:
            raise ValueError("min_child_samples must be >= 50 to prevent NEPSE overfitting")
        self.params: dict[str, Any] = {
            "objective": "multiclass",
            "num_class": 3,
            "metric": "multi_logloss",
            "n_estimators": n_estimators,
            "learning_rate": learning_rate,
            "num_leaves": num_leaves,
            "max_depth": max_depth,
            "min_child_samples": min_child_samples,
            "subsample": subsample,
            "subsample_freq": 1,
            "colsample_bytree": colsample_bytree,
            "reg_alpha": reg_alpha,
            "reg_lambda": reg_lambda,
            "class_weight": "balanced",
            "random_state": random_state,
            "n_jobs": -1,
            "verbose": -1,
        }
        self.model: lgb.LGBMClassifier | None = None

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        early_stopping_rounds: int = 40,
    ) -> GBDTTrainOutput:
        """Fit LightGBM strictly on training fold with optional early stopping on val."""
        clf = lgb.LGBMClassifier(**self.params)
        if X_val is not None and y_val is not None and len(X_val) > 0:
            try:
                clf.fit(
                    X_train,
                    y_train,
                    eval_X=X_val,
                    eval_y=y_val,
                    callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
                )
            except TypeError:
                clf.fit(
                    X_train,
                    y_train,
                    eval_set=[(X_val, y_val)],
                    callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
                )
            val_probs = clf.predict_proba(X_val).astype(np.float64)
            best_iter = int(clf.best_iteration_ or self.params["n_estimators"])
        else:
            clf.fit(X_train, y_train)
            val_probs = np.empty((0, 3), dtype=np.float64)
            best_iter = int(self.params["n_estimators"])

        self.model = clf
        return GBDTTrainOutput(model=clf, val_probs=val_probs, best_iteration=best_iter)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return calibrated-scale class probabilities ``[Bearish, Neutral, Bullish]``."""
        if self.model is None:
            raise RuntimeError("LightGBMBaseLearner must be fitted before predict_proba.")
        probs = self.model.predict_proba(X).astype(np.float64)
        return _normalize_probs(probs)


class XGBoostBaseLearner:
    """Regularized multiclass XGBoost classifier for ensemble diversity."""

    def __init__(
        self,
        n_estimators: int = 700,
        learning_rate: float = 0.03,
        max_depth: int = 5,
        min_child_weight: float = 15.0,
        subsample: float = 0.8,
        colsample_bytree: float = 0.7,
        reg_alpha: float = 1.0,
        reg_lambda: float = 5.0,
        random_state: int = 42,
    ) -> None:
        self.params: dict[str, Any] = {
            "objective": "multi:softprob",
            "num_class": 3,
            "eval_metric": "mlogloss",
            "tree_method": "hist",
            "n_estimators": n_estimators,
            "learning_rate": learning_rate,
            "max_depth": max_depth,
            "min_child_weight": min_child_weight,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
            "reg_alpha": reg_alpha,
            "reg_lambda": reg_lambda,
            "random_state": random_state,
            "n_jobs": -1,
            "verbosity": 0,
        }
        self.model: xgb.XGBClassifier | None = None

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        early_stopping_rounds: int = 40,
    ) -> GBDTTrainOutput:
        """Fit XGBoost with balanced inverse-frequency sample weights."""
        sample_weight = _balanced_sample_weights(y_train)
        params = dict(self.params)

        if X_val is not None and y_val is not None and len(X_val) > 0:
            params["early_stopping_rounds"] = early_stopping_rounds
            clf = xgb.XGBClassifier(**params)
            clf.fit(
                X_train,
                y_train,
                sample_weight=sample_weight,
                eval_set=[(X_val, y_val)],
                verbose=False,
            )
            val_probs = clf.predict_proba(X_val).astype(np.float64)
            best_iter = int(getattr(clf, "best_iteration", params["n_estimators"]) or params["n_estimators"])
        else:
            clf = xgb.XGBClassifier(**params)
            clf.fit(X_train, y_train, sample_weight=sample_weight, verbose=False)
            val_probs = np.empty((0, 3), dtype=np.float64)
            best_iter = int(params["n_estimators"])

        self.model = clf
        return GBDTTrainOutput(model=clf, val_probs=val_probs, best_iteration=best_iter)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return multiclass probabilities ``[Bearish, Neutral, Bullish]``."""
        if self.model is None:
            raise RuntimeError("XGBoostBaseLearner must be fitted before predict_proba.")
        probs = self.model.predict_proba(X).astype(np.float64)
        return _normalize_probs(probs)


def compute_multiclass_tree_shap(
    model: lgb.LGBMClassifier | xgb.XGBClassifier,
    X: np.ndarray,
) -> np.ndarray:
    """Compute exact TreeSHAP values normalized to shape ``(n_samples, n_features, 3)``.

    Handles both SHAP ``<=0.44`` (list of 3 arrays of shape ``(N, F)``) and
    SHAP ``>=0.45`` (single ndarray of shape ``(N, F, 3)``).
    """
    explainer = shap.TreeExplainer(model)
    raw_shap = explainer.shap_values(X)

    if isinstance(raw_shap, list):
        # List of length n_classes, each (n_samples, n_features)
        stacked = np.stack([np.asarray(arr, dtype=np.float64) for arr in raw_shap], axis=-1)
    else:
        arr = np.asarray(raw_shap, dtype=np.float64)
        if arr.ndim == 3 and arr.shape[2] == 3:
            stacked = arr
        elif arr.ndim == 3 and arr.shape[0] == 3:
            stacked = np.transpose(arr, (1, 2, 0))
        else:
            raise ValueError(f"Unexpected TreeSHAP output shape: {arr.shape}")

    if stacked.shape != (X.shape[0], X.shape[1], 3):
        raise ValueError(
            f"Normalized TreeSHAP shape {stacked.shape} != expected {(X.shape[0], X.shape[1], 3)}"
        )
    return stacked


def serialize_top_shap_attributions(
    shap_values_3d: np.ndarray,
    feature_names: list[str] | tuple[str, ...],
    predicted_classes: np.ndarray,
    top_k: int = 5,
) -> list[str]:
    """Serialize per-prediction top-K SHAP drivers as compact JSON strings.

    For each prediction ``i``, selects the SHAP vector corresponding to its
    predicted class ``c = predicted_classes[i]`` (or Bullish minus Bearish
    directional contribution) and stores the top ``top_k`` features by
    magnitude so the frontend dashboard can render SHAP waterfalls directly.
    """
    n_samples, _, _ = shap_values_3d.shape
    serialized: list[str] = []

    for i in range(n_samples):
        cls = int(predicted_classes[i])
        # Use predicted class SHAP attribution; directional polarity is explicit
        vec = shap_values_3d[i, :, cls]
        top_idx = np.argsort(np.abs(vec))[::-1][:top_k]
        entries = [
            {
                "feature": str(feature_names[j]),
                "shap_value": round(float(vec[j]), 5),
                "impact": "POSITIVE" if float(vec[j]) >= 0.0 else "NEGATIVE",
            }
            for j in top_idx
        ]
        serialized.append(json.dumps(entries))
    return serialized


def summarize_global_shap(
    shap_values_3d: np.ndarray,
    feature_names: list[str] | tuple[str, ...],
    top_k: int = 15,
) -> list[dict[str, float | str]]:
    """Compute global mean(|SHAP|) importance across all samples and classes."""
    mean_abs = np.mean(np.abs(shap_values_3d), axis=(0, 2))
    bull_mean_abs = np.mean(np.abs(shap_values_3d[:, :, 2]), axis=0)
    order = np.argsort(mean_abs)[::-1][:top_k]
    return [
        {
            "feature": str(feature_names[j]),
            "mean_abs_shap": round(float(mean_abs[j]), 6),
            "bullish_mean_abs_shap": round(float(bull_mean_abs[j]), 6),
        }
        for j in order
    ]


def _balanced_sample_weights(y: np.ndarray) -> np.ndarray:
    classes, counts = np.unique(y, return_counts=True)
    total = float(len(y))
    n_classes = float(len(classes))
    weight_map = {int(c): total / (n_classes * float(cnt)) for c, cnt in zip(classes, counts)}
    return np.array([weight_map[int(label)] for label in y], dtype=np.float64)


def _normalize_probs(probs: np.ndarray) -> np.ndarray:
    clipped = np.clip(probs, 1e-7, 1.0)
    return clipped / clipped.sum(axis=1, keepdims=True)
