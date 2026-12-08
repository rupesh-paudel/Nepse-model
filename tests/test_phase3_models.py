"""Unit tests for Phase 3 Purged Walk-Forward CV, Base Learners, SHAP & Calibration."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from models.meta_ensemble import (
    CalibratedMetaEnsemble,
    compute_conviction_score,
    compute_inter_model_agreement,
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
)
from models.validation import FoldPreprocessor, PurgedWalkForwardSplitter


def test_purged_walk_forward_enforces_exact_purge_and_embargo() -> None:
    # 450 unique trading dates across 3 symbols
    dates = pd.bdate_range("2024-01-01", periods=450)
    rows = []
    for sym in ("NABIL", "SHIVM", "UPPER"):
        for d in dates:
            rows.append({"Date": d, "Symbol": sym})
    df = pd.DataFrame(rows)

    purge_gap = 5
    embargo = 2
    splitter = PurgedWalkForwardSplitter(
        n_splits=4,
        min_train_days=150,
        purge_gap_days=purge_gap,
        embargo_days=embargo,
    )
    folds = splitter.split(df, date_col="Date")
    assert len(folds) == 4

    unique_dates = np.sort(df["Date"].unique())
    date_to_pos = {pd.Timestamp(d): idx for idx, d in enumerate(unique_dates)}

    prev_train_end = None
    for fold in folds:
        tr_dates = df.iloc[fold.train_indices]["Date"]
        va_dates = df.iloc[fold.val_indices]["Date"]

        # Zero date overlap and strictly chronological ordering
        assert tr_dates.max() < va_dates.min()
        assert len(np.intersect1d(fold.train_indices, fold.val_indices)) == 0

        # Exact purge + embargo trading-day gap between last train date and first val date
        tr_end_pos = date_to_pos[fold.train_end]
        va_start_pos = date_to_pos[fold.val_start]
        gap_days = va_start_pos - tr_end_pos - 1
        assert gap_days >= purge_gap + embargo

        # Strictly expanding training window across folds
        if prev_train_end is not None:
            assert fold.train_end > prev_train_end
        prev_train_end = fold.train_end


def test_fold_preprocessor_strict_train_isolation() -> None:
    rng = np.random.default_rng(7)
    X_train = rng.normal(0.0, 1.0, size=(300, 10))
    X_val_clean = rng.normal(0.0, 1.0, size=(100, 10))
    X_val_corrupt = rng.normal(5000.0, 999.0, size=(100, 10))

    prep1 = FoldPreprocessor(scaler_type="robust").fit(X_train)
    prep2 = FoldPreprocessor(scaler_type="robust").fit(X_train)

    tr1 = prep1.transform(X_train)
    _ = prep1.transform(X_val_clean)

    tr2 = prep2.transform(X_train)
    _ = prep2.transform(X_val_corrupt)

    # Validation distribution has zero effect on fitted scaler or train transformation
    np.testing.assert_allclose(tr1, tr2, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(prep1.scaler.center_, prep2.scaler.center_, rtol=1e-12)
    np.testing.assert_allclose(prep1.scaler.scale_, prep2.scaler.scale_, rtol=1e-12)


def test_causal_sequence_windows_no_future_or_cross_symbol_leakage() -> None:
    # Two symbols, 10 bars each; feature 0 = symbol id (100 vs 200), feature 1 = bar step 0..9
    X = np.vstack(
        [
            np.column_stack([np.full(10, 100.0), np.arange(10, dtype=np.float32)]),
            np.column_stack([np.full(10, 200.0), np.arange(10, dtype=np.float32)]),
        ]
    ).astype(np.float32)
    symbols = np.array(["NABIL"] * 10 + ["SHIVM"] * 10, dtype=object)

    # Query index 12 (3rd bar of SHIVM, step=2) with seq_len=5
    wins = build_causal_sequence_windows(X, symbols, np.array([5, 12]), seq_len=5)
    assert wins.shape == (2, 5, 2)

    # Index 5 (NABIL step=5): window must be steps [1, 2, 3, 4, 5], all symbol 100
    np.testing.assert_array_equal(wins[0, :, 0], np.full(5, 100.0))
    np.testing.assert_array_equal(wins[0, :, 1], np.array([1, 2, 3, 4, 5], dtype=np.float32))

    # Index 12 (SHIVM step=2): must NOT bleed into NABIL; edge-pads step 0 -> [0, 0, 0, 1, 2]
    np.testing.assert_array_equal(wins[1, :, 0], np.full(5, 200.0))
    np.testing.assert_array_equal(wins[1, :, 1], np.array([0, 0, 0, 1, 2], dtype=np.float32))


def test_gbdt_and_treeshap_shapes_and_serialization() -> None:
    rng = np.random.default_rng(42)
    n_train, n_val, n_feats = 400, 80, 12
    X_tr = rng.normal(0.0, 1.0, size=(n_train, n_feats))
    X_va = rng.normal(0.0, 1.0, size=(n_val, n_feats))

    score_tr = X_tr[:, 0] - 0.8 * X_tr[:, 1] + rng.normal(0.0, 0.3, n_train)
    y_tr = np.where(score_tr > 0.5, 2, np.where(score_tr < -0.5, 0, 1))
    score_va = X_va[:, 0] - 0.8 * X_va[:, 1] + rng.normal(0.0, 0.3, n_val)
    y_va = np.where(score_va > 0.5, 2, np.where(score_va < -0.5, 0, 1))

    lgb_learner = LightGBMBaseLearner(n_estimators=60, min_child_samples=50)
    lgb_out = lgb_learner.fit(X_tr, y_tr, X_va, y_va)
    assert lgb_out.val_probs.shape == (n_val, 3)
    np.testing.assert_allclose(lgb_out.val_probs.sum(axis=1), 1.0, atol=1e-6)

    xgb_learner = XGBoostBaseLearner(n_estimators=60)
    xgb_out = xgb_learner.fit(X_tr, y_tr, X_va, y_va)
    assert xgb_out.val_probs.shape == (n_val, 3)
    np.testing.assert_allclose(xgb_out.val_probs.sum(axis=1), 1.0, atol=1e-6)

    shap_3d = compute_multiclass_tree_shap(lgb_out.model, X_va)
    assert shap_3d.shape == (n_val, n_feats, 3)
    assert np.all(np.isfinite(shap_3d))

    feat_names = [f"feat_{i}" for i in range(n_feats)]
    preds = np.argmax(lgb_out.val_probs, axis=1)
    serialized = serialize_top_shap_attributions(shap_3d, feat_names, preds, top_k=5)
    assert len(serialized) == n_val
    parsed0 = json.loads(serialized[0])
    assert len(parsed0) == 5
    assert {"feature", "shap_value", "impact"} == set(parsed0[0].keys())


def test_sequence_nn_probs_sum_to_one() -> None:
    rng = np.random.default_rng(11)
    X_tr = rng.normal(0.0, 1.0, size=(120, 10, 8)).astype(np.float32)
    X_va = rng.normal(0.0, 1.0, size=(30, 10, 8)).astype(np.float32)
    sec_tr = encode_sector_ids(pd.Series(["BANKING"] * 60 + ["HYDROPOWER"] * 60))
    sec_va = encode_sector_ids(pd.Series(["BANKING"] * 15 + ["HYDROPOWER"] * 15))
    y_tr = rng.integers(0, 3, size=120)
    y_va = rng.integers(0, 3, size=30)

    learner = TemporalSequenceLearner(
        n_features=8,
        seq_len=10,
        hidden_dim=16,
        num_heads=2,
        max_epochs=3,
        batch_size=32,
        seed=11,
    )
    out = learner.fit(X_tr, sec_tr, y_tr, X_va, sec_va, y_va)
    assert out.val_probs.shape == (30, 3)
    assert np.all(np.isfinite(out.val_probs))
    assert np.all((out.val_probs > 0.0) & (out.val_probs < 1.0))
    np.testing.assert_allclose(out.val_probs.sum(axis=1), 1.0, atol=1e-6)


def test_calibrated_meta_ensemble_calibration_and_conviction() -> None:
    rng = np.random.default_rng(99)
    n = 300
    y = rng.integers(0, 3, size=n)

    def _noisy_probs(noise: float) -> np.ndarray:
        logits = np.zeros((n, 3), dtype=np.float64)
        logits[np.arange(n), y] = 1.6
        logits += rng.normal(0.0, noise, size=(n, 3))
        exps = np.exp(logits - logits.max(axis=1, keepdims=True))
        return exps / exps.sum(axis=1, keepdims=True)

    p_l = _noisy_probs(0.7)
    p_x = _noisy_probs(0.8)
    p_s = _noisy_probs(0.9)

    regime_df = pd.DataFrame(
        {
            "Is_Post_2026_Regime": rng.integers(0, 2, size=n).astype(float),
            "Norm_ATR_14": rng.uniform(0.015, 0.045, size=n),
            "Liquidity_Score": rng.uniform(55.0, 95.0, size=n),
            "Daily_Circuit_Limit_Pct": np.where(np.arange(n) < 150, 10.0, 15.0),
        }
    )

    meta = CalibratedMetaEnsemble(calibration_method="sigmoid", cv_folds=3, random_state=99)
    meta.fit(p_l, p_x, p_s, regime_df, y)
    bundle = meta.predict(p_l, p_x, p_s, regime_df)

    # Strictly valid probabilities summing to 1.0
    assert bundle.probs.shape == (n, 3)
    np.testing.assert_allclose(bundle.probs.sum(axis=1), 1.0, atol=1e-6)
    assert np.all((bundle.probs > 0.0) & (bundle.probs < 1.0))

    # Conviction score strictly in [0, 100] and responsive to agreement
    assert np.all((bundle.conviction_score >= 0.0) & (bundle.conviction_score <= 100.0))
    assert np.all(bundle.expected_ret_high > bundle.expected_ret_low)

    # Unanimous strong bullish agreement yields strictly higher conviction than conflicting models
    p_agree = np.array([[0.05, 0.10, 0.85]])
    p_conflict_a = np.array([[0.80, 0.10, 0.10]])
    p_conflict_b = np.array([[0.10, 0.10, 0.80]])
    agree_high = compute_inter_model_agreement(p_agree, p_agree, p_agree)
    agree_low = compute_inter_model_agreement(p_conflict_a, p_conflict_b, p_agree)
    assert agree_high[0] == pytest.approx(1.0, abs=1e-6)
    assert agree_low[0] < agree_high[0]
    assert compute_conviction_score(p_agree, agree_high)[0] > compute_conviction_score(
        p_agree, agree_low
    )[0]
