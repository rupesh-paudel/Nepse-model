"""Abstract base contract and result objects for NEPSE data ingestors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class IngestionResult:
    """Structured outcome returned by every NEPSE ingestor."""

    stage: str
    data: pd.DataFrame
    rows_ingested: int
    rows_rejected: int = 0
    warnings: list[str] = field(default_factory=list)


class BaseIngestor(ABC):
    """Abstract interface for modular CSV / API NEPSE data ingestors."""

    stage_name: str = "base"

    @abstractmethod
    def load_raw(self, source_path: Path) -> pd.DataFrame:
        """Read raw payload(s) from disk into a DataFrame."""

    @abstractmethod
    def validate_and_clean(self, raw_df: pd.DataFrame) -> IngestionResult:
        """Apply NEPSE domain validation rules, type coercion, and deduplication."""

    def ingest(self, source_path: Path) -> IngestionResult:
        """Execute full load -> validate -> clean pipeline."""
        raw_df = self.load_raw(source_path)
        return self.validate_and_clean(raw_df)
