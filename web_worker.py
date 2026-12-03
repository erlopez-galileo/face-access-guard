"""Worker en segundo plano que captura cámaras, ejecuta inferencia y emite alertas."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

from camera import open_camera
from config import Settings
from alerts import AlertManager
from main import IntruderEpisode
from recognition import match
from web_store import WebStore


@dataclass
class CameraState:
    index: int
    jpeg: bytes | None = None
    status: str = "detenido"
    last_frame_at: float = 0.0
    recognition_status: str = "iniciando"


class WebCameraWorker:
    """Gestiona el ciclo de vida de cámaras, streams MJPEG y reconocimiento para la web."""

    def __init__(self, settings: Settings, store: WebStore) -> None:
        self.settings = settings
        self.store = store
        self.states = {
            index: CameraState(index=index)
            for index in settings.camera_indexes
        }
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._database: dict[str, np.ndarray] | None = None
        self._pipeline = None
        self._frame_counters: dict[int, int] = {}
        self._last_unauthorized_event: dict[int, float] = {}
        self._episodes: dict[int, IntruderEpisode] = {}
        self._active_cameras: dict[int, cv2.VideoCapture] = {}
        self._cameras_lock = threading.Lock()
        self._disabled_cameras: set[int] = set()
        self.alerts = AlertManager(settings)

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._disabled_cameras.clear()
        self.alerts.enable()
        self._thread = threading.Thread(
            target=self._run,
            daemon=True,
            name="web-camera-worker",
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self.alerts.disable()
        if self._thread:
            self._thread.join(timeout=3)
        with self._cameras_lock:
            active_cameras = list(self._active_cameras.values())
            self._active_cameras.clear()
        for camera in active_cameras:
            camera.release()
        for state in self.states.values():
            state.status = "detenido"
            state.jpeg = None
            state.recognition_status = "detenido"

    def is_running(self) -> bool:
        return not self._stop.is_set() and self._thread is not None and self._thread.is_alive()

    def update_settings(self, settings: Settings) -> None:
        self.settings = settings
        self.alerts.settings = settings
        for index in settings.camera_indexes:
            self.states.setdefault(index, CameraState(index=index))

    def get_status(self) -> list[dict]:
        enabled_by_index = {
            camera["camera_index"]: bool(camera["enabled"])
            for camera in self.store.list_cameras()
        }
        return [
            {
                "camera_index": state.index,
                "status": state.status,
                "last_frame_at": state.last_frame_at,
                "stream_available": state.jpeg is not None,
                "recognition_status": state.recognition_status,
                "enabled": enabled_by_index.get(state.index, True),
            }
            for state in self.states.values()
        ]

    def get_jpeg(self, camera_index: int) -> bytes | None:
        state = self.states.get(camera_index)
        return None if state is None else state.jpeg

    def invalidate_database(self) -> None:
        self._database = None

    def set_camera_enabled(self, camera_index: int, enabled: bool) -> bool:
        state = self.states.get(camera_index)
        if state is None:
            return False
        if enabled:
            self._disabled_cameras.discard(camera_index)
            if state.status not in ("activa", "conectada"):
                try:
                    with self._cameras_lock:
                        if self.is_running() and camera_index not in self._active_cameras:
                            camera = open_camera(self.settings, camera_index)
                            self._active_cameras[camera_index] = camera
                    state.status = "conectada"
                    state.jpeg = None
                    state.recognition_status = "activo" if self._pipeline is not None else "iniciando"
                    return True
                except RuntimeError as error:
                    state.status = "error"
                    state.jpeg = None
                    print(f"[WEB CAMERA] Cámara {camera_index}: {error}")
                    return False
        else:
            self._disabled_cameras.add(camera_index)
            with self._cameras_lock:
                camera = self._active_cameras.pop(camera_index, None)
            if camera is not None:
                camera.release()
            state.status = "desactivada"
            state.jpeg = None
            state.recognition_status = "desactivada"
        return True

    def _run(self) -> None:
        try:
            enabled_by_index = {
                camera["camera_index"]: bool(camera["enabled"])
                for camera in self.store.list_cameras()
            }
            for index in self.settings.camera_indexes:
                if not enabled_by_index.get(index, True):
                    self.states[index].status = "desactivada"
                    self.states[index].jpeg = None
                    self.states[index].recognition_status = "desactivada"
                    continue
                try:
                    camera = open_camera(self.settings, index)
                    with self._cameras_lock:
                        self._active_cameras[index] = camera
                    self.states[index].status = "conectada"
                    self.store.add_event(
                        camera_index=index,
                        event_type="camera",
                        status="connected",
                    )
                except RuntimeError as error:
                    self.states[index].status = "error"
                    self.store.add_event(
                        camera_index=index,
                        event_type="camera",
                        status="error",
                    )
                    print(f"[WEB CAMERA] Cámara {index}: {error}")

            pipeline = None
            try:
                from face_pipeline import FacePipeline
                pipeline = FacePipeline(self.settings)
                self._pipeline = pipeline
                for state in self.states.values():
                    if state.status not in ("desactivada", "detenido", "error"):
                        state.recognition_status = "activo"
                print("[WEB CAMERA] Reconocimiento facial activo")
            except Exception as error:
                for state in self.states.values():
                    state.recognition_status = "error"
                print(f"[WEB CAMERA] Inferencia no disponible: {error}")

            while not self._stop.is_set():
                with self._cameras_lock:
                    active_snapshot = list(self._active_cameras.items())

                if not active_snapshot:
                    self._stop.wait(0.1)
                    continue

                for index, camera in active_snapshot:
                    if self._stop.is_set():
                        break
                    if index in self._disabled_cameras:
                        with self._cameras_lock:
                            self._active_cameras.pop(index, None)
                        camera.release()
                        self.states[index].status = "desactivada"
                        self.states[index].jpeg = None
                        continue
                    ok, frame = camera.read()
                    if not ok:
                        with self._cameras_lock:
                            self._active_cameras.pop(index, None)
                        camera.release()
                        self.states[index].status = "desconectada"
                        continue

                    frame_counter = self._frame_counters.get(index, 0) + 1
                    self._frame_counters[index] = frame_counter
                    if pipeline is not None and frame_counter % self.settings.process_every_n_frames == 0:
                        detections = pipeline.detect(frame)
                        any_unauthorized = False
                        worst_distance = float("inf")
                        worst_frame = frame
                        for detection in detections:
                            name, distance = self._match(detection.embedding)
                            if name is None:
                                any_unauthorized = True
                                if distance < worst_distance:
                                    worst_distance = distance
                                    worst_frame = frame.copy()
                            else:
                                self.states[index].recognition_status = f"autorizado: {name}"
                            color = (0, 255, 0) if name else (0, 0, 255)
                            label = name or "NO AUTORIZADO"
                            x1, y1, x2, y2 = detection.box
                            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                            cv2.putText(
                                frame,
                                f"{label}",
                                (x1, max(y1 - 10, 20)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.6,
                                color,
                                2,
                            )

                        # Debounce por cámara
                        episode = self._episodes.setdefault(index, IntruderEpisode())
                        now = time.time()
                        confirmed, _, _ = episode.update(
                            any_unauthorized,
                            now,
                            self.settings.debounce_seconds,
                            self.settings.intruder_clear_seconds,
                        )
                        if any_unauthorized:
                            self.states[index].recognition_status = "no autorizado"
                        if (
                            confirmed
                            and not episode.alert_sent
                            and not self._stop.is_set()
                            and self.alerts.is_enabled()
                            and now - self._last_unauthorized_event.get(index, 0)
                                >= self.settings.cooldown_seconds
                        ):
                            try:
                                evidence_path = self.alerts.send(worst_frame, worst_distance)
                            except RuntimeError:
                                pass
                            else:
                                episode.alert_sent = True
                                self._last_unauthorized_event[index] = now
                                self.store.add_event(
                                    camera_index=index,
                                    event_type="unauthorized",
                                    status="alert_sent",
                                    distance=worst_distance,
                                    evidence_path=str(evidence_path),
                                )
                                self.store.add_log(
                                    "warning",
                                    "unauthorized",
                                    (
                                        f"Persona no autorizada en cámara {index}; "
                                        f"distancia L2 {worst_distance:.3f}; "
                                        f"evidencia: {evidence_path.name}"
                                    ),
                                    evidence_path=str(evidence_path),
                                )

                    encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    if encoded[0]:
                        self.states[index].jpeg = encoded[1].tobytes()
                        self.states[index].status = "activa"
                        self.states[index].last_frame_at = time.time()

                time.sleep(0.001)  # cede el GIL brevemente; la cámara controla el FPS real
        finally:
            with self._cameras_lock:
                remaining = list(self._active_cameras.values())
                self._active_cameras.clear()
            for camera in remaining:
                camera.release()
            for state in self.states.values():
                if state.status != "error":
                    state.status = "detenido"

    def _match(self, embedding: np.ndarray) -> tuple[str | None, float]:
        try:
            if self._database is None:
                from database import load_database
                self._database = load_database(self.settings.database_path)
            database = self._database
        except FileNotFoundError:
            # Base de datos aún no creada (normal antes del primer enrolamiento)
            return None, float("inf")
        except Exception as exc:
            self.store.add_log(
                "error", "database",
                f"Error al leer embeddings: {exc}",
            )
            return None, float("inf")

        return match(embedding, database, self.settings.threshold_l2)
