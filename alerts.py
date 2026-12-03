"""Gestión de evidencias locales y envío asíncrono de alertas a Telegram."""
from __future__ import annotations

import time
import threading
import uuid
from pathlib import Path

import cv2
import requests

from config import Settings


class AlertManager:
    """Guarda evidencias JPG en disco y despacha notificaciones por Telegram."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        settings.ensure_directories()
        self._enabled = True
        self._send_generation = 0
        self._lock = threading.Lock()

    def enable(self) -> None:
        """Habilita el envío de alertas."""
        with self._lock:
            self._enabled = True

    def disable(self) -> None:
        """Deshabilita el envío y cancela hilos pendientes de Telegram."""
        with self._lock:
            self._enabled = False
            self._send_generation += 1

    def is_enabled(self) -> bool:
        """Indica si el servicio de alertas está activo."""
        with self._lock:
            return self._enabled

    def cleanup(self) -> None:
        """Elimina evidencias locales más antiguas que `alert_retention_days`."""
        cutoff = time.time() - self.settings.alert_retention_days * 86400
        for path in self.settings.alerts_dir.glob("intruder_*.jpg"):
            if path.stat().st_mtime < cutoff:
                path.unlink()

    def send(self, frame, distance: float) -> Path:
        """Guarda el frame como evidencia JPG y envía la foto en segundo plano."""
        if not self.is_enabled():
            raise RuntimeError("El servicio de alertas está detenido")
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        filename = f"intruder_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}.jpg"
        path = self.settings.alerts_dir / filename
        if not cv2.imwrite(str(path), frame):
            raise OSError(f"No se pudo guardar la evidencia: {path}")
        if not self.settings.telegram_token or not self.settings.telegram_chat_id:
            print(f"[AVISO] Telegram no configurado. Evidencia: {path}")
            return path

        with self._lock:
            generation = self._send_generation
        threading.Thread(
            target=self._send_telegram,
            args=(path, distance, generation),
            daemon=True,
            name="telegram-alert",
        ).start()
        print(f"[ALERTA] Evidencia guardada: {path} (Telegram en segundo plano)")
        return path

    def _send_telegram(self, path: Path, distance: float, generation: int) -> None:
        with self._lock:
            if not self._enabled or generation != self._send_generation:
                print("[TELEGRAM] Envío cancelado: servicio detenido")
                return
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")

        url = f"https://api.telegram.org/bot{self.settings.telegram_token}/sendPhoto"
        caption = (
            "ALERTA DE SEGURIDAD - FACE-ACCESS GUARD\n"
            f"Evento: Persona NO AUTORIZADA\nDistancia L2: {distance:.2f}\n"
            f"Fecha y hora: {timestamp}"
        )
        try:
            with path.open("rb") as photo:
                response = requests.post(
                    url,
                    data={"chat_id": self.settings.telegram_chat_id, "caption": caption},
                    files={"photo": photo},
                    timeout=10,
                )
            response.raise_for_status()
            print(f"[TELEGRAM] Alerta enviada ({timestamp})")
        except (OSError, requests.RequestException) as error:
            print(f"[AVISO] Evidencia local guardada; Telegram falló: {error}")
