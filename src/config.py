"""Configuration loader and project path definitions."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, HttpUrl, field_validator


class ScopeConfig(BaseModel):
    """Geographic and legal-entity scope defined by the case brief."""

    department: str
    department_name: str
    type_dau: Literal["PC", "DP"] = "PC"
    only_legal_entities: bool = True

    @field_validator("department")
    @classmethod
    def validate_department(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if not (2 <= len(cleaned) <= 3):
            raise ValueError(
                f"Invalid French department code '{value}' (expected 2-3 chars, e.g. '78')."
            )
        return cleaned


class SourcesConfig(BaseModel):
    """Official public source URLs (Sitadel / DiDo and Annuaire des Entreprises)."""

    dataset_page: HttpUrl
    sitadel_logements_csv: HttpUrl
    sitadel_locaux_csv: HttpUrl
    ministry_note_pdf: HttpUrl
    dict_logements_xls: HttpUrl
    dict_locaux_xls: HttpUrl
    annuaire_entreprises_api: HttpUrl


class Settings(BaseModel):
    """Top-level validated settings parsed from config/settings.yaml."""

    scope: ScopeConfig
    sources: SourcesConfig


class ProjectPaths:
    """Resolved Medallion directories relative to the repository root."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = (root or Path(__file__).resolve().parent.parent).resolve()
        self.config_file = self.root / "config" / "settings.yaml"
        self.bronze_dir = self.root / "data" / "bronze"
        self.silver_dir = self.root / "data" / "silver"
        self.gold_dir = self.root / "data" / "gold"
        self.docs_dir = self.root / "docs"
        self.reports_dir = self.root / "reports"

    def ensure_dirs(self) -> None:
        """Create standard directories if missing."""
        for directory in (
            self.bronze_dir,
            self.silver_dir,
            self.gold_dir,
            self.docs_dir,
            self.reports_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def load_settings(config_path: Path | None = None) -> Settings:
    """Load and validate config/settings.yaml using Pydantic."""
    path = config_path or ProjectPaths().config_file
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    if not isinstance(raw, dict):
        raise ValueError(f"Expected a YAML mapping in {path}, got {type(raw).__name__}.")

    return Settings.model_validate(raw)
