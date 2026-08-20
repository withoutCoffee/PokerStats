"""Application configuration.

Settings come from environment variables and an optional ``.env`` file, never
from literals in the code. Every value has a working default so the project runs
out of the box, and nothing sensitive is required.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

__all__ = ["Settings", "get_settings", "PROJECT_ROOT"]

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime settings, overridable through the environment."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    database_url: str = Field(
        default="sqlite:///data/poker.db",
        description="SQLAlchemy connection string. Swap for PostgreSQL without code changes.",
    )
    default_simulations: int = Field(
        default=100_000, ge=1, description="Iterations used when a scenario omits a count."
    )
    log_level: str = Field(default="INFO", description="DEBUG, INFO, WARNING or ERROR.")
    simulation_logging: bool = Field(
        default=False,
        description="Log every action during a simulation. Very slow; for debugging one hand.",
    )
    export_directory: Path = Field(default=Path("exports"))
    data_directory: Path = Field(default=Path("data"))
    scenario_directory: Path = Field(default=Path("scenarios"))
    #: Store at most this many sample hands per simulation unless overridden.
    default_sample_hands: int = Field(default=0, ge=0)
    echo_sql: bool = Field(default=False)

    @field_validator("log_level")
    @classmethod
    def _normalise_log_level(cls, value: str) -> str:
        level = value.strip().upper()
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if level not in allowed:
            raise ValueError(f"log_level must be one of {sorted(allowed)}, got {value!r}")
        return level

    def resolved(self, path: Path) -> Path:
        """Resolve a configured path against the project root."""
        return path if path.is_absolute() else PROJECT_ROOT / path

    @property
    def exports_path(self) -> Path:
        return self.resolved(self.export_directory)

    @property
    def data_path(self) -> Path:
        return self.resolved(self.data_directory)

    @property
    def scenarios_path(self) -> Path:
        return self.resolved(self.scenario_directory)

    def ensure_directories(self) -> None:
        """Create the working directories if they do not exist yet."""
        for path in (self.exports_path, self.data_path):
            path.mkdir(parents=True, exist_ok=True)

    def sqlalchemy_url(self) -> str:
        """The database URL with any relative SQLite path made absolute."""
        prefix = "sqlite:///"
        if self.database_url.startswith(prefix):
            raw = self.database_url[len(prefix) :]
            if raw and raw != ":memory:" and not Path(raw).is_absolute():
                target = PROJECT_ROOT / raw
                target.parent.mkdir(parents=True, exist_ok=True)
                return f"{prefix}{target}"
        return self.database_url


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """The process-wide settings instance."""
    return Settings()
