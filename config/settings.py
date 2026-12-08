"""Application runtime configuration loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from config.nepse_constants import (
    BEARISH_THRESHOLD,
    BULLISH_THRESHOLD,
    DEFAULT_MIN_20D_AVG_TURNOVER_NPR,
    FORWARD_RETURN_HORIZON_DAYS,
)


class Settings(BaseSettings):
    """Typed environment settings for the NEPSE Quantitative Platform.

    Swapping SQLite to PostgreSQL/TimescaleDB requires changing only
    ``DATABASE_URL`` in ``.env``.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = Field(default="development")
    log_level: str = Field(default="INFO")

    # Storage paths & DB URI
    database_url: str = Field(default="sqlite:///./data/nepse.db")
    raw_data_dir: Path = Field(default=Path("data/raw"))
    processed_data_dir: Path = Field(default=Path("data/processed"))

    # Data ingestion mode: mock | csv | api
    nepse_data_mode: str = Field(default="mock")
    nepse_api_base_url: str = Field(default="")
    nepse_api_token: str = Field(default="")
    nrb_macro_api_url: str = Field(default="")

    # NEPSE domain & modeling thresholds
    min_avg_20d_turnover_npr: float = Field(default=DEFAULT_MIN_20D_AVG_TURNOVER_NPR)
    signal_horizon_trading_days: int = Field(default=FORWARD_RETURN_HORIZON_DAYS)
    bullish_return_threshold: float = Field(default=BULLISH_THRESHOLD)
    bearish_return_threshold: float = Field(default=BEARISH_THRESHOLD)

    # API & CORS
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000)
    cors_origins: str = Field(default="http://localhost:3000")

    @property
    def raw_ohlcv_dir(self) -> Path:
        """Directory containing raw daily OHLCV and sector sub-index CSVs."""
        return self.raw_data_dir / "ohlcv"

    @property
    def raw_floorsheet_dir(self) -> Path:
        """Directory containing raw daily floorsheet CSVs."""
        return self.raw_data_dir / "floorsheet"

    @property
    def corporate_actions_csv(self) -> Path:
        """Path to the raw corporate actions & book-closure CSV."""
        return self.raw_data_dir / "corporate_actions.csv"

    @property
    def fundamentals_csv(self) -> Path:
        """Path to the raw quarterly fundamentals CSV."""
        return self.raw_data_dir / "fundamentals.csv"

    @property
    def nrb_macro_csv(self) -> Path:
        """Path to the raw NRB quarterly/monthly monetary policy CSV."""
        return self.raw_data_dir / "nrb_macro.csv"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton Settings instance."""
    return Settings()
