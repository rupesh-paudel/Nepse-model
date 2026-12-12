"""Calibrated Stacking Meta-Ensemble & NEPSE Conviction Scoring Engine.

Combines out-of-fold class probabilities from LightGBM, XGBoost, and the
PyTorch Temporal Attention sequence model—conditioned on NEPSE market regime
features (``Is_Post_2026_Regime``, ``Norm_ATR_14``, ``Liquidity_Score``)—using
a regularized multinomial Logistic Regression meta-learner wrapped in
``CalibratedClassifierCV`` (sigmoid or isotonic calibration).

Outputs:
- Strictly calibrated class probabilities summing to 1.0
- Composite **Conviction Score (0–100)** derived from calibrated directional
  probability margin ``|P(Bullish) - P(Bearish)|``, peak confidence above
  uniform prior, and inter-model agreement (Jensen-Shannon consensus)
- Regime-clipped expected 5-day return volatility range
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config.nepse_constants import FORWARD_RETURN_HORIZON_DAYS, SignalDirection

REGIME_CONDITIONING_COLUMNS: tuple[str, ...] = (
    "Is_Post_2026_Regime",
    "Norm_ATR_14",
    "Liquidity_Score",
)


@dataclass(frozen=True)
class MetaPredictionBundle:
    """Calibrated ensemble predictions, conviction scores, and return envelopes."""

    probs: np.ndarray                 # (N, 3): [P_Bearish, P_Neutral, P_Bullish]
    predicted_class: np.ndarray       # (N,) int in {0, 1, 2}
    predicted_label: np.ndarray       # (N,) str in {BEARISH, NEUTRAL, BULLISH}
    conviction_score: np.ndarray      # (N,) float in [0, 100]
    model_agreement: np.ndarray       # (N,) float in [0, 1]
    expected_ret_low: np.ndarray      # (N,) float regime-clipped 5D lower bound
    expected_ret_high: np.ndarray     # (N,) float regime-clipped 5D upper bound


def compute_inter_model_agreement(
    probs_lgb: np.ndarray,
    probs_xgb: np.ndarray,
    probs_seq: np.ndarray,
) -> np.ndarray:
    """Compute per-sample inter-model consensus in ``[0, 1]`` via Jensen-Shannon divergence.

    Equals ``1.0`` when LightGBM, XGBoost, and the PyTorch sequence model output
    identical probability distributions, and decreases smoothly toward ``0.0``
    as models disagree maximally across classes.
    """
    eps = 1e-12
    p1 = np.clip(probs_lgb, eps, 1.0)
    p2 = np.clip(probs_xgb, eps, 1.0)
    p3 = np.clip(probs_seq, eps, 1.0)
    p1 = p1 / p1.sum(axis=1, keepdims=True)
    p2 = p2 / p2.sum(axis=1, keepdims=True)
    p3 = p3 / p3.sum(axis=1, keepdims=True)

    mean_p = (p1 + p2 + p3) / 3.0

    def _entropy(p: np.ndarray) -> np.ndarray:
        return -np.sum(p * np.log(p), axis=1)

    jsd = _entropy(mean_p) - (_entropy(p1) + _entropy(p2) + _entropy(p3)) / 3.0
    max_jsd = np.log(3.0)
    agreement = 1.0 - np.clip(jsd / max_jsd, 0.0, 1.0)
    return agreement.astype(np.float64)


def compute_conviction_score(
    calibrated_probs: np.ndarray,
    model_agreement: np.ndarray,
) -> np.ndarray:
    """Compute composite Conviction Score in ``[0, 100]``.

    Combines:
    - 45% weight: calibrated directional margin ``|P(Bullish) - P(Bearish)|``
    - 30% weight: peak class probability excess above 1/3 uniform baseline
    - 25% weight: inter-model consensus agreement across GBDT & Sequence learners
    """
    p_bear = calibrated_probs[:, 0]
    p_bull = calibrated_probs[:, 2]
    directional_margin = np.abs(p_bull - p_bear)

    max_prob = np.max(calibrated_probs, axis=1)
    peak_edge = np.clip((max_prob - (1.0 / 3.0)) / (2.0 / 3.0), 0.0, 1.0)

    raw_score = 100.0 * (
        0.45 * directional_margin
        + 0.30 * peak_edge
        + 0.25 * np.clip(model_agreement, 0.0, 1.0)
    )
    return np.round(np.clip(raw_score, 0.0, 100.0), 2)


def compute_regime_clipped_return_range(
    calibrated_probs: np.ndarray,
    norm_atr_14: np.ndarray,
    daily_circuit_limit_pct: np.ndarray,
    horizon_days: int = FORWARD_RETURN_HORIZON_DAYS,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate expected 5-day return range clipped to active NEPSE circuit limits."""
    safe_atr = np.where(np.isfinite(norm_atr_14) & (norm_atr_14 > 0.0), norm_atr_14, 0.025)
    horizon_vol = safe_atr * np.sqrt(float(horizon_days))

    # Directional center tilt from calibrated Bullish - Bearish probability edge
    edge = calibrated_probs[:, 2] - calibrated_probs[:, 0]
    expected_center = edge * horizon_vol * 1.15

    # Active compounded circuit bounds (e.g., ±10% pre-Apr 2026 vs ±15% post-Apr 2026)
    daily_lim = np.clip(daily_circuit_limit_pct / 100.0, 0.05, 0.20)
    max_up = np.power(1.0 + daily_lim, horizon_days) - 1.0
    max_dn = np.power(1.0 - daily_lim, horizon_days) - 1.0

    # Cap 5D single-period expected display range conservatively within single-day * sqrt(h)
    low = np.clip(expected_center - 1.25 * horizon_vol, max_dn, max_up)
    high = np.clip(expected_center + 1.25 * horizon_vol, max_dn, max_up)
    high = np.maximum(high, low + 0.005)
    return np.round(low, 4), np.round(high, 4)


class CalibratedMetaEnsemble:
    """Regime-conditioned stacking meta-learner with probability calibration."""

    def __init__(
        self,
        calibration_method: str = "sigmoid",
        cv_folds: int = 3,
        regularization_c: float = 0.01,
        residual_blend_weight: float = 0.50,
        random_state: int = 42,
    ) -> None:
        if calibration_method not in {"sigmoid", "isotonic"}:
            raise ValueError(f"Unsupported calibration_method: {calibration_method!r}")
        if not (0.0 <= residual_blend_weight <= 1.0):
            raise ValueError("residual_blend_weight must be in [0.0, 1.0]")
        self.calibration_method = calibration_method
        self.cv_folds = cv_folds
        self.regularization_c = regularization_c
        self.residual_blend_weight = residual_blend_weight
        self.random_state = random_state
        self.pipeline: Pipeline | None = None

    @staticmethod
    def build_meta_features(
        probs_lgb: np.ndarray,
        probs_xgb: np.ndarray,
        probs_seq: np.ndarray,
        regime_df: pd.DataFrame,
    ) -> np.ndarray:
        """Assemble stacking feature matrix: base probabilities + consensus + regime context."""
        agreement = compute_inter_model_agreement(probs_lgb, probs_xgb, probs_seq).reshape(-1, 1)

        regime_cols = []
        for col in REGIME_CONDITIONING_COLUMNS:
            if col in regime_df.columns:
                vals = pd.to_numeric(regime_df[col], errors="coerce").to_numpy(dtype=np.float64)
            else:
                vals = np.zeros(len(probs_lgb), dtype=np.float64)
            regime_cols.append(vals.reshape(-1, 1))

        return np.hstack(
            [
                probs_lgb,
                probs_xgb,
                probs_seq,
                agreement,
                *regime_cols,
            ]
        ).astype(np.float64)

    def fit(
        self,
        probs_lgb: np.ndarray,
        probs_xgb: np.ndarray,
        probs_seq: np.ndarray,
        regime_df: pd.DataFrame,
        y: np.ndarray,
    ) -> CalibratedMetaEnsemble:
        """Fit calibrated stacking meta-classifier on strictly out-of-fold base predictions."""
        X_meta = self.build_meta_features(probs_lgb, probs_xgb, probs_seq, regime_df)
        y_int = y.astype(np.int64)

        uniq, counts = np.unique(y_int, return_counts=True)
        min_count = int(counts.min()) if len(counts) > 0 else 0
        eff_cv = min(self.cv_folds, min_count)

        if len(uniq) < 2 or eff_cv < 2:
            # Extreme low-diversity slice: rely safely on the base-learner prior
            self.pipeline = None
            self._use_prior_only = True
            return self

        self._use_prior_only = False
        base_lr = LogisticRegression(
            C=self.regularization_c,
            class_weight="balanced",
            max_iter=1000,
            random_state=self.random_state,
        )
        calibrated = CalibratedClassifierCV(
            estimator=base_lr,
            method=self.calibration_method,
            cv=eff_cv,
        )
        pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("calibrated_meta", calibrated),
            ]
        )
        pipe.fit(X_meta, y_int)
        self.pipeline = pipe
        return self

    def predict(
        self,
        probs_lgb: np.ndarray,
        probs_xgb: np.ndarray,
        probs_seq: np.ndarray,
        regime_df: pd.DataFrame,
    ) -> MetaPredictionBundle:
        """Return calibrated ensemble probabilities, conviction scores, and return bounds."""
        base_prior = 0.45 * probs_lgb + 0.40 * probs_xgb + 0.15 * probs_seq

        if getattr(self, "_use_prior_only", False):
            blended = base_prior
        else:
            if self.pipeline is None:
                raise RuntimeError("CalibratedMetaEnsemble must be fitted before predict.")

            X_meta = self.build_meta_features(probs_lgb, probs_xgb, probs_seq, regime_df)
            raw_meta = self.pipeline.predict_proba(X_meta).astype(np.float64)
            classes = getattr(self.pipeline, "classes_", np.arange(raw_meta.shape[1]))
            meta_probs = np.zeros((len(X_meta), 3), dtype=np.float64)
            for col_idx, cls_id in enumerate(classes):
                c = int(cls_id)
                if 0 <= c < 3:
                    meta_probs[:, c] = raw_meta[:, col_idx]

            w = self.residual_blend_weight
            blended = w * meta_probs + (1.0 - w) * base_prior
        probs = np.clip(blended, 1e-7, 1.0)
        probs = probs / probs.sum(axis=1, keepdims=True)

        agreement = compute_inter_model_agreement(probs_lgb, probs_xgb, probs_seq)
        conviction = compute_conviction_score(probs, agreement)

        pred_cls = np.argmax(probs, axis=1).astype(np.int64)
        label_map = np.array(
            [
                SignalDirection.BEARISH.value,
                SignalDirection.NEUTRAL.value,
                SignalDirection.BULLISH.value,
            ],
            dtype=object,
        )
        pred_labels = label_map[pred_cls]

        atr_vals = (
            pd.to_numeric(regime_df["Norm_ATR_14"], errors="coerce").to_numpy(dtype=np.float64)
            if "Norm_ATR_14" in regime_df.columns
            else np.full(len(probs), 0.025, dtype=np.float64)
        )
        circuit_vals = (
            pd.to_numeric(regime_df["Daily_Circuit_Limit_Pct"], errors="coerce").to_numpy(
                dtype=np.float64
            )
            if "Daily_Circuit_Limit_Pct" in regime_df.columns
            else np.full(len(probs), 10.0, dtype=np.float64)
        )
        ret_low, ret_high = compute_regime_clipped_return_range(
            calibrated_probs=probs,
            norm_atr_14=atr_vals,
            daily_circuit_limit_pct=circuit_vals,
        )

        return MetaPredictionBundle(
            probs=probs,
            predicted_class=pred_cls,
            predicted_label=pred_labels,
            conviction_score=conviction,
            model_agreement=agreement,
            expected_ret_low=ret_low,
            expected_ret_high=ret_high,
        )
