"""Purged Expanding-Window Walk-Forward Cross-Validation for NEPSE Time Series.

Prevents look-ahead bias and overlapping-label leakage on multi-day forward
targets (e.g., 5-trading-day horizon) by enforcing:
1. Chronological unique-date ordering across all listed scrips simultaneously.
2. Explicit **purge gap** (default 5 trading days) immediately before each
   validation window so no training label overlaps with validation dates.
3. Explicit **embargo buffer** (default 2 trading days) after the purge gap for
   serial autocorrelation isolation.
4. Fold-isolated feature preprocessing (``FoldPreprocessor``) fitted strictly
   on training fold indices only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, StandardScaler


@dataclass(frozen=True)
class WalkForwardFold:
    """Index & calendar metadata for one purged walk-forward fold."""

    fold_id: int
    train_indices: np.ndarray
    val_indices: np.ndarray
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp
    purge_gap_days: int
    embargo_days: int


class PurgedWalkForwardSplitter:
    """Expanding-window date-grouped Walk-Forward CV with purge gap & embargo.

    Given sorted unique trading dates ``D[0..N-1]``:
    - Each fold ``k`` validates on a contiguous block of ``val_window_days``
      trading dates ``D[v_start : v_end]``.
    - Training ends at ``D[t_end]`` where ``t_end = v_start - purge_gap_days - embargo_days - 1``,
      ensuring at least ``purge_gap_days + embargo_days`` unique NEPSE trading
      sessions separate the last training observation from the first validation
      observation.
    """

    def __init__(
        self,
        n_splits: int = 5,
        min_train_days: int = 240,
        purge_gap_days: int = 5,
        embargo_days: int = 2,
        val_window_days: int | None = None,
    ) -> None:
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2")
        if min_train_days < 30:
            raise ValueError("min_train_days must be >= 30 trading days")
        if purge_gap_days < 0 or embargo_days < 0:
            raise ValueError("purge_gap_days and embargo_days must be non-negative")

        self.n_splits = n_splits
        self.min_train_days = min_train_days
        self.purge_gap_days = purge_gap_days
        self.embargo_days = embargo_days
        self.val_window_days = val_window_days

    def split(
        self,
        df: pd.DataFrame,
        date_col: str = "Date",
    ) -> list[WalkForwardFold]:
        """Generate expanding-window purged walk-forward folds over ``df``.

        Args:
            df: Feature DataFrame (indexed arbitrarily; integer positional
                indices ``0..len(df)-1`` are returned for safe numpy slicing).
            date_col: Name of the trading date column.

        Returns:
            Ordered list of ``WalkForwardFold`` objects.

        Raises:
            ValueError: If insufficient unique trading dates exist for the
                requested splits, minimum training history, and purge/embargo gap.
        """
        dates = pd.to_datetime(df[date_col]).dt.normalize()
        unique_dates = np.sort(dates.unique())
        n_dates = len(unique_dates)
        total_gap = self.purge_gap_days + self.embargo_days

        available_val_days = n_dates - self.min_train_days - total_gap
        if available_val_days < self.n_splits * 10:
            raise ValueError(
                f"Insufficient trading dates ({n_dates}) for n_splits={self.n_splits}, "
                f"min_train_days={self.min_train_days}, total_gap={total_gap}."
            )

        val_size = (
            self.val_window_days
            if self.val_window_days is not None
            else available_val_days // self.n_splits
        )
        if val_size < 10:
            raise ValueError(f"Computed val_window_days={val_size} is too small (< 10).")

        date_values = dates.to_numpy()
        folds: list[WalkForwardFold] = []

        # Anchor splits to cover up to the latest available trading date
        first_val_start = n_dates - self.n_splits * val_size
        if first_val_start < self.min_train_days + total_gap:
            first_val_start = self.min_train_days + total_gap

        for fold_id in range(self.n_splits):
            val_start_pos = first_val_start + fold_id * val_size
            val_end_pos = (
                n_dates
                if fold_id == self.n_splits - 1
                else min(n_dates, val_start_pos + val_size)
            )
            train_end_pos = val_start_pos - total_gap - 1

            if train_end_pos < self.min_train_days - 1 or val_start_pos >= n_dates:
                break

            train_start_dt = pd.Timestamp(unique_dates[0])
            train_end_dt = pd.Timestamp(unique_dates[train_end_pos])
            val_start_dt = pd.Timestamp(unique_dates[val_start_pos])
            val_end_dt = pd.Timestamp(unique_dates[val_end_pos - 1])

            train_mask = date_values <= np.datetime64(train_end_dt)
            val_mask = (date_values >= np.datetime64(val_start_dt)) & (
                date_values <= np.datetime64(val_end_dt)
            )

            train_idx = np.flatnonzero(train_mask)
            val_idx = np.flatnonzero(val_mask)

            if len(train_idx) == 0 or len(val_idx) == 0:
                continue

            folds.append(
                WalkForwardFold(
                    fold_id=fold_id,
                    train_indices=train_idx,
                    val_indices=val_idx,
                    train_start=train_start_dt,
                    train_end=train_end_dt,
                    val_start=val_start_dt,
                    val_end=val_end_dt,
                    purge_gap_days=self.purge_gap_days,
                    embargo_days=self.embargo_days,
                )
            )

        if not folds:
            raise ValueError("PurgedWalkForwardSplitter produced zero valid folds.")
        return folds


class FoldPreprocessor:
    """Leakage-free feature imputer and scaler fitted strictly on training folds."""

    def __init__(
        self,
        scaler_type: str = "robust",
        clip_sigma: float = 8.0,
    ) -> None:
        if scaler_type not in {"robust", "standard"}:
            raise ValueError(f"Unsupported scaler_type: {scaler_type!r}")
        self.scaler_type = scaler_type
        self.clip_sigma = clip_sigma
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = RobustScaler() if scaler_type == "robust" else StandardScaler()
        self._is_fitted = False

    def fit(self, X_train: np.ndarray) -> FoldPreprocessor:
        """Fit median imputer and scaler strictly on ``X_train``."""
        clean = np.where(np.isfinite(X_train), X_train, np.nan).astype(np.float64)
        imputed = self.imputer.fit_transform(clean)
        self.scaler.fit(imputed)
        self._is_fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Transform features using parameters learned strictly on the training fold."""
        if not self._is_fitted:
            raise RuntimeError("FoldPreprocessor must be fitted on training fold first.")
        clean = np.where(np.isfinite(X), X, np.nan).astype(np.float64)
        imputed = self.imputer.transform(clean)
        scaled = self.scaler.transform(imputed)
        if self.clip_sigma > 0.0:
            scaled = np.clip(scaled, -self.clip_sigma, self.clip_sigma)
        return scaled.astype(np.float32)

    def fit_transform(self, X_train: np.ndarray) -> np.ndarray:
        """Fit on ``X_train`` and return scaled array."""
        return self.fit(X_train).transform(X_train)
