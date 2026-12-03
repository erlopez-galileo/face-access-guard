"""Almacenamiento SQLite para usuarios, sesiones, cámaras, eventos y logs."""
from __future__ import annotations

import os
import sqlite3
import hashlib
import secrets
import time
import zoneinfo
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable

_TZ_NAME = os.getenv("TZ") or os.getenv("TIMEZONE") or "America/Mexico_City"
try:
    _LOCAL_TZ = zoneinfo.ZoneInfo(_TZ_NAME)
except zoneinfo.ZoneInfoNotFoundError:
    _LOCAL_TZ = timezone(timedelta(hours=-6))


class WebStore:
    """Capa de persistencia SQLite usada por la API FastAPI y el worker web."""
    @staticmethod
    def local_timestamp() -> str:
        return datetime.now(_LOCAL_TZ).isoformat(timespec="seconds")

    @staticmethod
    def normalize_timestamp(value: str | None) -> str | None:
        if not value:
            return value
        if "T" in value:
            return value
        try:
            parsed = datetime.strptime(value, "%Y-%m-%d %H:%M:%S").replace(
                tzinfo=timezone.utc
            )
            return parsed.astimezone(_LOCAL_TZ).isoformat(timespec="seconds")
        except ValueError:
            return value

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS cameras (
                    camera_index INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    camera_index INTEGER,
                    event_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    distance REAL,
                    evidence_path TEXT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );

                CREATE INDEX IF NOT EXISTS idx_events_created
                ON events(created_at DESC);

                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'admin',
                    active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    token TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    expires_at REAL NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY(user_id) REFERENCES users(id)
                );

                CREATE TABLE IF NOT EXISTS logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    level TEXT NOT NULL,
                    category TEXT NOT NULL,
                    message TEXT NOT NULL,
                    username TEXT,
                    evidence_path TEXT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS profile_meta (
                    name TEXT PRIMARY KEY,
                    enrollment_method TEXT NOT NULL,
                    camera_index INTEGER,
                    threshold_l2 REAL,
                    min_samples INTEGER,
                    blur_threshold REAL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                """
            )
            columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(logs)").fetchall()
            }
            if "evidence_path" not in columns:
                connection.execute("ALTER TABLE logs ADD COLUMN evidence_path TEXT")

    def save_cameras(self, camera_indexes: Iterable[int]) -> None:
        with self._connect() as connection:
            for index in camera_indexes:
                connection.execute(
                    """
                    INSERT INTO cameras(camera_index, name)
                    VALUES (?, ?)
                    ON CONFLICT(camera_index) DO UPDATE SET
                        updated_at=CURRENT_TIMESTAMP
                    """,
                    (index, f"Cámara {index}"),
                )

    def list_cameras(self) -> list[dict]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT camera_index, name, enabled, updated_at FROM cameras ORDER BY camera_index"
            ).fetchall()
        return [dict(row) for row in rows]

    def set_camera_enabled(self, camera_index: int, enabled: bool) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO cameras(camera_index, name, enabled)
                VALUES (?, ?, ?)
                ON CONFLICT(camera_index) DO UPDATE SET
                    enabled=excluded.enabled,
                    updated_at=CURRENT_TIMESTAMP
                """,
                (camera_index, f"Cámara {camera_index}", int(enabled)),
            )

    def add_event(
        self,
        *,
        camera_index: int | None,
        event_type: str,
        status: str,
        distance: float | None = None,
        evidence_path: str | None = None,
    ) -> dict:
        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO events(camera_index, event_type, status, distance, evidence_path, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    camera_index,
                    event_type,
                    status,
                    distance,
                    evidence_path,
                    self.local_timestamp(),
                ),
            )
            row = connection.execute(
                "SELECT * FROM events WHERE id=?",
                (cursor.lastrowid,),
            ).fetchone()
        event = dict(row)
        event["created_at"] = self.normalize_timestamp(event["created_at"])
        return event

    def list_events(self, limit: int = 100) -> list[dict]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM events ORDER BY id DESC LIMIT ?",
                (max(1, min(limit, 500)),),
            ).fetchall()
        events = [dict(row) for row in rows]
        for event in events:
            event["created_at"] = self.normalize_timestamp(event["created_at"])
        return events

    def get_event(self, event_id: int) -> dict | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM events WHERE id=?",
                (event_id,),
            ).fetchone()
        if row is None:
            return None
        event = dict(row)
        event["created_at"] = self.normalize_timestamp(event["created_at"])
        return event

    @staticmethod
    def hash_password(password: str) -> str:
        salt = secrets.token_hex(16)
        digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 200_000)
        return f"pbkdf2_sha256${salt}${digest.hex()}"

    @staticmethod
    def verify_password(password: str, password_hash: str) -> bool:
        try:
            algorithm, salt, digest_hex = password_hash.split("$", 2)
            if algorithm != "pbkdf2_sha256":
                return False
            digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 200_000)
            return secrets.compare_digest(digest.hex(), digest_hex)
        except (ValueError, TypeError):
            return False

    def change_password(self, user_id: int, current_password: str,
                        new_password: str) -> bool:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT password_hash FROM users WHERE id=? AND active=1",
                (user_id,),
            ).fetchone()
        if row is None or not self.verify_password(current_password, row["password_hash"]):
            return False
        with self._connect() as connection:
            connection.execute(
                "UPDATE users SET password_hash=? WHERE id=?",
                (self.hash_password(new_password), user_id),
            )
        return True

    def ensure_admin(self, username: str, password: str) -> None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT id FROM users WHERE username=?",
                (username,),
            ).fetchone()
            if row is None:
                connection.execute(
                    "INSERT INTO users(username, password_hash, role) VALUES (?, ?, 'admin')",
                    (username, self.hash_password(password)),
                )

    def authenticate(self, username: str, password: str) -> dict | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT id, username, password_hash, role, active FROM users WHERE username=?",
                (username,),
            ).fetchone()
        if row is None or not row["active"]:
            return None
        if not self.verify_password(password, row["password_hash"]):
            return None
        return dict(row)

    def create_session(self, user_id: int, ttl_seconds: int = 43200) -> str:
        token = secrets.token_urlsafe(32)
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO sessions(token, user_id, expires_at) VALUES (?, ?, ?)",
                (token, user_id, time.time() + ttl_seconds),
            )
        return token

    def get_session(self, token: str | None) -> dict | None:
        if not token:
            return None
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT u.id, u.username, u.role
                FROM sessions s
                JOIN users u ON u.id=s.user_id
                WHERE s.token=? AND s.expires_at>? AND u.active=1
                """,
                (token, time.time()),
            ).fetchone()
        return None if row is None else dict(row)

    def delete_session(self, token: str | None) -> None:
        if not token:
            return
        with self._connect() as connection:
            connection.execute("DELETE FROM sessions WHERE token=?", (token,))

    def create_user(self, username: str, password: str, role: str = "operator") -> dict:
        username = username.strip()
        if not username or len(username) < 3:
            raise ValueError("Usuario inválido")
        if len(password) < 8:
            raise ValueError("Contraseña inválida")
        with self._connect() as connection:
            existing = connection.execute(
                "SELECT id FROM users WHERE lower(username)=lower(?)",
                (username,),
            ).fetchone()
            if existing is not None:
                raise ValueError("El usuario ya existe")
            connection.execute(
                "INSERT INTO users(username, password_hash, role) VALUES (?, ?, ?)",
                (username, self.hash_password(password), role),
            )
            row = connection.execute(
                "SELECT id, username, role, active, created_at FROM users WHERE username=?",
                (username,),
            ).fetchone()
        self.add_log("info", "auth", f"Usuario creado: {username}", username)
        return dict(row)

    def list_users(self) -> list[dict]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id, username, role, active, created_at FROM users ORDER BY username"
            ).fetchall()
        return [dict(row) for row in rows]

    def add_log(
        self,
        level: str,
        category: str,
        message: str,
        username: str | None = None,
        evidence_path: str | None = None,
    ) -> dict:
        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO logs(level, category, message, username, evidence_path, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    level,
                    category,
                    message,
                    username,
                    evidence_path,
                    self.local_timestamp(),
                ),
            )
            row = connection.execute(
                "SELECT * FROM logs WHERE id=?",
                (cursor.lastrowid,),
            ).fetchone()
        log = dict(row)
        log["created_at"] = self.normalize_timestamp(log["created_at"])
        return log

    def list_logs(self, limit: int = 300) -> list[dict]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM logs ORDER BY id DESC LIMIT ?",
                (max(1, min(limit, 1000)),),
            ).fetchall()
        logs = [dict(row) for row in rows]
        for log in logs:
            log["created_at"] = self.normalize_timestamp(log["created_at"])
        return logs

    def get_settings(self) -> dict[str, str]:
        with self._connect() as connection:
            rows = connection.execute("SELECT key, value FROM settings").fetchall()
        return {row["key"]: row["value"] for row in rows}

    def set_settings(self, values: dict[str, str]) -> None:
        with self._connect() as connection:
            for key, value in values.items():
                connection.execute(
                    """
                    INSERT INTO settings(key, value) VALUES (?, ?)
                    ON CONFLICT(key) DO UPDATE SET
                        value=excluded.value,
                        updated_at=CURRENT_TIMESTAMP
                    """,
                    (key, str(value)),
                )

    def save_profile_meta(
        self,
        name: str,
        *,
        enrollment_method: str,
        camera_index: int | None,
        threshold_l2: float,
        min_samples: int,
        blur_threshold: float,
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO profile_meta(
                    name, enrollment_method, camera_index, threshold_l2,
                    min_samples, blur_threshold
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    enrollment_method=excluded.enrollment_method,
                    camera_index=excluded.camera_index,
                    threshold_l2=excluded.threshold_l2,
                    min_samples=excluded.min_samples,
                    blur_threshold=excluded.blur_threshold,
                    updated_at=CURRENT_TIMESTAMP
                """,
                (
                    name,
                    enrollment_method,
                    camera_index,
                    threshold_l2,
                    min_samples,
                    blur_threshold,
                ),
            )

    def get_profile_meta(self, name: str) -> dict | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM profile_meta WHERE name=?",
                (name,),
            ).fetchone()
        return None if row is None else dict(row)

    def delete_profile_meta(self, name: str) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM profile_meta WHERE name=?", (name,))
