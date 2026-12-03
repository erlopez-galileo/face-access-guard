"""Carga y validación de configuración centralizada desde variables de entorno y `.env`."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(path: Path, override: bool = False) -> None:
        if not path.exists():
            return
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, value = line.split("=", 1)
            if override or name not in os.environ:
                os.environ[name] = value.strip().strip("\"'")


load_dotenv(BASE_DIR / ".env", override=False)


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    return default if value is None or not value.strip() else int(value)


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    return default if value is None or not value.strip() else float(value)


def _env_int_list(name: str, default: tuple[int, ...]) -> tuple[int, ...]:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return tuple(int(item.strip()) for item in value.split(",") if item.strip())


@dataclass(frozen=True)
class Settings:
    """Parámetros inmutables de cámaras, detección, alertas y almacenamiento."""

    base_dir: Path = BASE_DIR
    camera_index: int = _env_int("CAMERA_INDEX", 1)
    camera_indexes: tuple[int, ...] = _env_int_list("CAMERA_INDEXES", (1,))
    frame_width: int = _env_int("FRAME_WIDTH", 640)
    frame_height: int = _env_int("FRAME_HEIGHT", 480)
    process_every_n_frames: int = _env_int("PROCESS_EVERY_N_FRAMES", 3)
    threshold_l2: float = _env_float("THRESHOLD_L2", 0.75)
    debounce_seconds: float = _env_float("DEBOUNCE_SECONDS", 3.0)
    intruder_clear_seconds: float = _env_float("INTRUDER_CLEAR_SECONDS", 2.0)
    cooldown_seconds: float = _env_float("COOLDOWN_SECONDS", 60.0)
    detection_probability: float = _env_float("DETECTION_PROBABILITY", 0.90)
    min_face_size: int = _env_int("MIN_FACE_SIZE", 60)
    blur_threshold: float = _env_float("BLUR_THRESHOLD", 80.0)
    min_enrollment_samples: int = _env_int("MIN_ENROLLMENT_SAMPLES", 8)
    enrollment_min_distance: float = _env_float("ENROLLMENT_MIN_DISTANCE", 0.08)
    alert_retention_days: int = _env_int("ALERT_RETENTION_DAYS", 30)
    telegram_token: str | None = os.getenv("TELEGRAM_TOKEN") or None
    telegram_chat_id: str | None = os.getenv("TELEGRAM_CHAT_ID") or None

    @property
    def database_dir(self) -> Path:
        return self.base_dir / "database"

    @property
    def database_path(self) -> Path:
        return self.database_dir / "embeddings.npz"

    @property
    def alerts_dir(self) -> Path:
        return self.base_dir / "alerts"

    @property
    def authorized_faces_dir(self) -> Path:
        return self.base_dir / "authorized_faces"

    def ensure_directories(self) -> None:
        self.database_dir.mkdir(parents=True, exist_ok=True)
        self.alerts_dir.mkdir(parents=True, exist_ok=True)
