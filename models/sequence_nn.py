"""PyTorch Multi-Head Attention + GRU Sequence Classifier for NEPSE Sector Rotation.

Consumes strictly causal 20-trading-day rolling windows per scrip alongside a
learned static NEPSE Sector embedding, trained with label-smoothed cross-entropy
loss, weight decay, and early stopping on validation log-loss.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from config.nepse_constants import NepseSector

SECTOR_TO_ID: dict[str, int] = {
    sector.value: idx for idx, sector in enumerate(NepseSector)
}


def encode_sector_ids(sectors: pd.Series) -> np.ndarray:
    """Map NEPSE sector strings deterministically to integer embedding indices."""
    default_id = SECTOR_TO_ID[NepseSector.OTHERS.value]
    return np.array(
        [SECTOR_TO_ID.get(str(s).strip().upper(), default_id) for s in sectors],
        dtype=np.int64,
    )


def build_causal_sequence_windows(
    X_scaled: np.ndarray,
    symbols: np.ndarray,
    target_indices: np.ndarray,
    seq_len: int = 20,
) -> np.ndarray:
    """Construct strictly causal ``(len(target_indices), seq_len, n_features)`` windows.

    Assumes ``X_scaled`` and ``symbols`` are ordered chronologically by
    ``(Symbol, Date)``. For each index ``idx`` in ``target_indices``, gathers
    only rows ``[idx - seq_len + 1 .. idx]`` belonging to the SAME symbol;
    leading positions before the start of a symbol's history are edge-padded
    with the earliest available observation of that symbol (never peeks forward
    and never crosses symbol boundaries).
    """
    n_rows, n_feats = X_scaled.shape
    out = np.empty((len(target_indices), seq_len, n_feats), dtype=np.float32)

    # Precompute start row of each contiguous symbol block in O(N)
    block_starts = np.zeros(n_rows, dtype=np.int64)
    for i in range(1, n_rows):
        if symbols[i] == symbols[i - 1]:
            block_starts[i] = block_starts[i - 1]
        else:
            block_starts[i] = i

    for pos, idx in enumerate(target_indices):
        sym_start = int(block_starts[idx])
        win_start = idx - seq_len + 1
        if win_start >= sym_start:
            out[pos] = X_scaled[win_start : idx + 1]
        else:
            avail = X_scaled[sym_start : idx + 1]
            pad_len = seq_len - len(avail)
            out[pos, :pad_len] = avail[0]
            out[pos, pad_len:] = avail

    return out


class NepseTemporalAttentionNet(nn.Module):
    """Compact Temporal Fusion / GRU + Multi-Head Self-Attention network.

    Combines:
    - Feature projection + LayerNorm + Dropout
    - 2-layer GRU capturing multi-week price/whale flow momentum
    - Multi-Head Self-Attention identifying breakout & accumulation turning points
    - Attention-weighted temporal summary fused with static NEPSE sector embedding
    """

    def __init__(
        self,
        n_features: int,
        n_sectors: int = len(SECTOR_TO_ID),
        hidden_dim: int = 48,
        sector_embed_dim: int = 8,
        num_heads: int = 4,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(n_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
        )
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attn_norm = nn.LayerNorm(hidden_dim)
        self.pool_weights = nn.Linear(hidden_dim, 1)
        self.sector_embedding = nn.Embedding(n_sectors, sector_embed_dim)

        fused_dim = hidden_dim * 2 + sector_embed_dim
        self.head = nn.Sequential(
            nn.Linear(fused_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, seq_x: torch.Tensor, sector_id: torch.Tensor) -> torch.Tensor:
        """Forward pass returning raw class logits ``(batch, 3)``."""
        h = self.input_proj(seq_x)
        gru_out, _ = self.gru(h)
        attn_out, _ = self.attn(gru_out, gru_out, gru_out, need_weights=False)
        temporal = self.attn_norm(gru_out + attn_out)

        # Learned temporal attention pooling + latest time step representation
        scores = torch.softmax(self.pool_weights(temporal), dim=1)
        pooled = torch.sum(temporal * scores, dim=1)
        last_step = temporal[:, -1, :]

        sec_emb = self.sector_embedding(sector_id)
        fused = torch.cat([pooled, last_step, sec_emb], dim=-1)
        return self.head(fused)


@dataclass
class SequenceTrainOutput:
    """Validation probabilities & best epoch metrics from sequence training."""

    val_probs: np.ndarray
    best_epoch: int
    best_val_loss: float


class TemporalSequenceLearner:
    """Training and inference wrapper for ``NepseTemporalAttentionNet``."""

    def __init__(
        self,
        n_features: int,
        seq_len: int = 20,
        hidden_dim: int = 48,
        sector_embed_dim: int = 8,
        num_heads: int = 4,
        dropout: float = 0.25,
        learning_rate: float = 1.5e-3,
        weight_decay: float = 1e-2,
        label_smoothing: float = 0.05,
        batch_size: int = 128,
        max_epochs: int = 22,
        patience: int = 5,
        seed: int = 42,
    ) -> None:
        self.n_features = n_features
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim
        self.sector_embed_dim = sector_embed_dim
        self.num_heads = num_heads
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.label_smoothing = label_smoothing
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.seed = seed
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: NepseTemporalAttentionNet | None = None

    def _init_model(self) -> NepseTemporalAttentionNet:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        return NepseTemporalAttentionNet(
            n_features=self.n_features,
            n_sectors=len(SECTOR_TO_ID),
            hidden_dim=self.hidden_dim,
            sector_embed_dim=self.sector_embed_dim,
            num_heads=self.num_heads,
            dropout=self.dropout,
        ).to(self.device)

    def fit(
        self,
        X_seq_train: np.ndarray,
        sec_train: np.ndarray,
        y_train: np.ndarray,
        X_seq_val: np.ndarray | None = None,
        sec_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> SequenceTrainOutput:
        """Train the temporal sequence network with early stopping on validation loss."""
        model = self._init_model()

        # Class-balanced weights for label-smoothed CrossEntropyLoss
        counts = np.bincount(y_train.astype(np.int64), minlength=3).astype(np.float64)
        counts = np.maximum(counts, 1.0)
        cls_weights = len(y_train) / (3.0 * counts)
        weight_tensor = torch.tensor(cls_weights, dtype=torch.float32, device=self.device)

        criterion = nn.CrossEntropyLoss(
            weight=weight_tensor,
            label_smoothing=self.label_smoothing,
        )
        eval_criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, self.max_epochs)
        )

        train_ds = TensorDataset(
            torch.tensor(X_seq_train, dtype=torch.float32),
            torch.tensor(sec_train, dtype=torch.long),
            torch.tensor(y_train, dtype=torch.long),
        )
        generator = torch.Generator().manual_seed(self.seed)
        train_loader = DataLoader(
            train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            generator=generator,
        )

        has_val = X_seq_val is not None and sec_val is not None and y_val is not None and len(X_seq_val) > 0
        if has_val:
            val_ds = TensorDataset(
                torch.tensor(X_seq_val, dtype=torch.float32),
                torch.tensor(sec_val, dtype=torch.long),
                torch.tensor(y_val, dtype=torch.long),
            )
            val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)

        best_val_loss = float("inf")
        best_epoch = 0
        best_state: dict[str, torch.Tensor] | None = None
        stale_epochs = 0

        for epoch in range(1, self.max_epochs + 1):
            model.train()
            for bx, bs, by in train_loader:
                bx = bx.to(self.device)
                bs = bs.to(self.device)
                by = by.to(self.device)

                optimizer.zero_grad()
                logits = model(bx, bs)
                loss = criterion(logits, by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            scheduler.step()

            if has_val:
                model.eval()
                val_losses: list[float] = []
                with torch.no_grad():
                    for vx, vs, vy in val_loader:
                        vx = vx.to(self.device)
                        vs = vs.to(self.device)
                        vy = vy.to(self.device)
                        v_logits = model(vx, vs)
                        val_losses.append(float(eval_criterion(v_logits, vy).item()) * len(vy))
                avg_val_loss = sum(val_losses) / float(len(y_val))  # type: ignore[arg-type]

                if avg_val_loss < best_val_loss - 1e-4:
                    best_val_loss = avg_val_loss
                    best_epoch = epoch
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    stale_epochs = 0
                else:
                    stale_epochs += 1
                    if stale_epochs >= self.patience:
                        break
            else:
                best_epoch = epoch

        if best_state is not None:
            model.load_state_dict(best_state)
            model.to(self.device)

        self.model = model
        val_probs = (
            self.predict_proba(X_seq_val, sec_val)
            if has_val and X_seq_val is not None and sec_val is not None
            else np.empty((0, 3), dtype=np.float64)
        )
        return SequenceTrainOutput(
            val_probs=val_probs,
            best_epoch=best_epoch,
            best_val_loss=best_val_loss if has_val else 0.0,
        )

    def predict_proba(self, X_seq: np.ndarray, sec_ids: np.ndarray) -> np.ndarray:
        """Predict multiclass probabilities ``[Bearish, Neutral, Bullish]``."""
        if self.model is None:
            raise RuntimeError("TemporalSequenceLearner must be fitted before predict_proba.")

        self.model.eval()
        ds = TensorDataset(
            torch.tensor(X_seq, dtype=torch.float32),
            torch.tensor(sec_ids, dtype=torch.long),
        )
        loader = DataLoader(ds, batch_size=256, shuffle=False)

        batches: list[np.ndarray] = []
        with torch.no_grad():
            for bx, bs in loader:
                logits = self.model(bx.to(self.device), bs.to(self.device))
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
                batches.append(probs)

        probs_all = np.vstack(batches).astype(np.float64)
        probs_all = np.clip(probs_all, 1e-7, 1.0)
        return probs_all / probs_all.sum(axis=1, keepdims=True)
