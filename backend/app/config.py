from __future__ import annotations

import os
import sys
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Neuro Scan AI API"
    app_version: str = "1.0.0"
    model_path: str = str(PROJECT_ROOT / "model_weights" / "best_model.pt")
    hog_svm_model_path: str = str(PROJECT_ROOT / "model_weights" / "hog_pca_svm_model.joblib")
    evaluation_path: str = str(PROJECT_ROOT / "results" / "model_evaluation.json")
    data_dir: str = str(BACKEND_DIR / "data")
    max_upload_mb: int = 50
    max_slices_per_scan: int = 32
    abnormal_threshold: float = 0.5
    low_confidence_threshold: float = 0.55
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    cleanup_uploads: bool = True

    @property
    def uploads_dir(self) -> Path:
        p = Path(self.data_dir) / "uploads"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def results_dir(self) -> Path:
        p = Path(self.data_dir) / "results"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def history_file(self) -> Path:
        p = Path(self.data_dir) / "history.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def allowed_origins(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def resolved_model_path(self) -> Path:
        p = Path(self.model_path)
        return p if p.is_absolute() else (BACKEND_DIR / p).resolve()

    @property
    def resolved_hog_svm_path(self) -> Path:
        p = Path(self.hog_svm_model_path)
        return p if p.is_absolute() else (BACKEND_DIR / p).resolve()

    @property
    def resolved_evaluation_path(self) -> Path:
        p = Path(self.evaluation_path)
        return p if p.is_absolute() else (BACKEND_DIR / p).resolve()


settings = Settings()
os.makedirs(settings.data_dir, exist_ok=True)
