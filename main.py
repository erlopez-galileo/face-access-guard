"""Punto de entrada CLI para enrolamiento y monitoreo multicámara."""
from __future__ import annotations

import argparse
import time
from dataclasses import replace

import cv2
import numpy as np

from alerts import AlertManager
from camera import frames, open_camera
from config import Settings
from database import load_database, save_database
from recognition import match


class IntruderEpisode:
    """Máquina de estados temporal con debounce y periodo de gracia para alertas."""

    def __init__(self) -> None:
        self.started_at: float | None = None
        self.clear_started_at: float | None = None
        self.alert_sent = False

    def update(self, unauthorized: bool, now: float, debounce_seconds: float,
               clear_seconds: float) -> tuple[bool, float, str]:
        if unauthorized:
            self.clear_started_at = None
            if self.started_at is None:
                self.started_at = now
            elapsed = now - self.started_at
            confirmed = elapsed >= debounce_seconds
            state = "CONFIRMADO" if confirmed else f"DEBOUNCE {elapsed:.1f}/{debounce_seconds:.1f}s"
            return confirmed, elapsed, state

        if self.started_at is None:
            return False, 0.0, "NORMAL"
        if self.clear_started_at is None:
            self.clear_started_at = now
        clear_elapsed = now - self.clear_started_at
        if clear_elapsed >= clear_seconds:
            self.started_at = None
            self.clear_started_at = None
            self.alert_sent = False
            return False, 0.0, "NORMAL"

        elapsed = now - self.started_at
        remaining = clear_seconds - clear_elapsed
        return False, elapsed, f"GRACIA {remaining:.1f}s"

    def reset_alert(self) -> None:
        self.alert_sent = False


def embedding_is_diverse(embedding: np.ndarray, collected: list[np.ndarray],
                         minimum_distance: float) -> bool:
    if not collected:
        return True
    distance = min(
        float(np.linalg.norm(embedding - previous))
        for previous in collected
    )
    return distance >= minimum_distance


def enroll(settings: Settings, employee: str, samples: int) -> None:
    from face_pipeline import FacePipeline

    settings.ensure_directories()
    pipeline = FacePipeline(settings)
    database = load_database(settings.database_path) if settings.database_path.exists() else {}
    if employee in database and input(f"¿Reemplazar el perfil de {employee}? [s/N] ").lower() != "s":
        print("Enrolamiento cancelado.")
        return

    collected: list[np.ndarray] = []
    camera = open_camera(settings)
    pose_prompts = [
        "Mira al frente",
        "Gira ligeramente a la izquierda",
        "Gira ligeramente a la derecha",
        "Inclina la cabeza hacia arriba",
        "Inclina la cabeza hacia abajo",
        "Sonríe y cambia ligeramente la expresión",
    ]
    print("Capture diferentes ángulos, expresiones y distancias. ESPACIO captura; q cancela.")
    try:
        for frame in frames(camera):
            detections = pipeline.detect(frame)
            display = frame.copy()
            for detection in detections:
                x1, y1, x2, y2 = detection.box
                cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(display, f"Muestras: {len(collected)}/{samples}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            pose_index = min(len(collected) * len(pose_prompts) // max(samples, 1),
                             len(pose_prompts) - 1)
            cv2.putText(display, f"Pose: {pose_prompts[pose_index]}",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            cv2.imshow("Enrolamiento", display)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or cv2.getWindowProperty("Enrolamiento", cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord(" "):
                if len(detections) != 1:
                    print("[AVISO] Debe haber exactamente un rostro.")
                elif pipeline.quality_score(frame) < settings.blur_threshold:
                    print("[AVISO] Imagen borrosa; repita la captura.")
                else:
                    embedding = detections[0].embedding
                    if not embedding_is_diverse(
                        embedding,
                        collected,
                        settings.enrollment_min_distance,
                    ):
                        print("[AVISO] Captura demasiado similar a una anterior.")
                        continue
                    collected.append(embedding)
                    print(f"[OK] Muestra {len(collected)}/{samples}")
            if len(collected) >= samples:
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()

    if len(collected) < samples:
        print("[AVISO] Enrolamiento incompleto; no se modificó la base.")
        return
    database[employee] = np.asarray(collected, dtype=np.float32)
    save_database(settings.database_path, database)
    print(f"[OK] Perfil guardado en {settings.database_path}")


def monitor(settings: Settings) -> None:
    from face_pipeline import FacePipeline

    database = load_database(settings.database_path)
    pipeline = FacePipeline(settings)
    alerts = AlertManager(settings)
    cameras: dict[int, cv2.VideoCapture] = {}
    for camera_index in settings.camera_indexes:
        try:
            cameras[camera_index] = open_camera(settings, camera_index)
        except RuntimeError as error:
            print(f"[AVISO] {error}")
    if not cameras:
        raise RuntimeError("No se pudo abrir ninguna cámara configurada.")

    episode = IntruderEpisode()
    last_alert = 0.0
    frame_number = 0
    detections: dict[int, list] = {index: [] for index in cameras}
    render_detections: dict[int, list] = {index: [] for index in cameras}
    unauthorized_logged = False
    unauthorized_current = False

    print(f"[MONITOR] Iniciado en cámaras: {sorted(cameras)}. Presiona q o cierra una ventana para salir.")
    alerts.cleanup()
    try:
        while True:
            camera_frames: dict[int, np.ndarray] = {}
            for camera_index, camera in list(cameras.items()):
                ok, frame = camera.read()
                if not ok:
                    print(f"[AVISO] Cámara {camera_index} dejó de entregar frames.")
                    camera.release()
                    del cameras[camera_index]
                    continue
                camera_frames[camera_index] = frame

            if not cameras:
                break
            frame_number += 1
            if frame_number % settings.process_every_n_frames == 0:
                unauthorized_faces = []
                alert_frame = None
                for camera_index, frame in camera_frames.items():
                    detections[camera_index] = pipeline.detect(frame)
                    unauthorized = []
                    render_detections[camera_index] = []
                    for detection in detections[camera_index]:
                        name, distance = match(detection.embedding, database, settings.threshold_l2)
                        color = (0, 255, 0) if name else (0, 0, 255)
                        label = f"{name or 'NO AUTORIZADO'} ({distance:.2f})"
                        unauthorized.append((detection, name, distance, color, label))
                        render_detections[camera_index].append((detection, color, label))
                    unauthorized_faces.extend(
                        item for item in unauthorized if item[1] is None
                    )
                    if any(item[1] is None for item in unauthorized):
                        alert_frame = frame.copy()
                now = time.time()
                if unauthorized_faces:
                    unauthorized_current = True
                    distance = max(item[2] for item in unauthorized_faces)
                    confirmed, elapsed, _ = episode.update(
                        True,
                        now,
                        settings.debounce_seconds,
                        settings.intruder_clear_seconds,
                    )
                    if not unauthorized_logged:
                        print(f"[INTRUSO] Persona no autorizada detectada | distancia L2={distance:.3f}")
                        unauthorized_logged = True
                    if confirmed and not episode.alert_sent:
                        if now - last_alert >= settings.cooldown_seconds:
                            print(f"[ALERTA] Confirmada tras {elapsed:.1f}s | distancia L2={distance:.3f}")
                            if alert_frame is not None:
                                alerts.send(alert_frame, distance)
                            last_alert = now
                            episode.alert_sent = True
                else:
                    unauthorized_current = False
                    _, _, episode_state = episode.update(
                        False,
                        now,
                        settings.debounce_seconds,
                        settings.intruder_clear_seconds,
                    )
                    if episode_state == "NORMAL" and unauthorized_logged:
                        print("[MONITOR] Estado normal: rostro autorizado")
                        unauthorized_logged = False

            for camera_index, frame in camera_frames.items():
                for detection, color, label in render_detections[camera_index]:
                    x1, y1, x2, y2 = detection.box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, label, (x1, max(y1 - 10, 20)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                now = time.time()
                if unauthorized_current:
                    _, _, state = episode.update(
                        True,
                        now,
                        settings.debounce_seconds,
                        settings.intruder_clear_seconds,
                    )
                else:
                    _, _, state = episode.update(
                        False,
                        now,
                        settings.debounce_seconds,
                        settings.intruder_clear_seconds,
                    )
                cv2.putText(frame, f"Camara {camera_index} | {state}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
                window_name = f"Face-Access Guard - Camara {camera_index}"
                cv2.imshow(window_name, frame)
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    print(f"[MONITOR] Ventana cerrada: cámara {camera_index}.")
                    cameras[camera_index].release()
                    del cameras[camera_index]

            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("[MONITOR] Cierre solicitado.")
                break
            if not cameras:
                break
    finally:
        for camera in cameras.values():
            camera.release()
        cv2.destroyAllWindows()
        print("[MONITOR] Cámara liberada.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Face-Access Guard")
    parser.add_argument("--camera", type=int, help="Índice de cámara")
    parser.add_argument("--cameras", help="Índices separados por coma, por ejemplo: 0,2")
    parser.add_argument("--threshold", type=float, help="Umbral de distancia L2")
    subparsers = parser.add_subparsers(dest="command", required=True)
    enroll_parser = subparsers.add_parser("enroll")
    enroll_parser.add_argument("--employee", required=True)
    enroll_parser.add_argument("--samples", type=int)
    enroll_parser.add_argument("--camera", type=int, default=argparse.SUPPRESS)
    enroll_parser.add_argument("--threshold", type=float, default=argparse.SUPPRESS)
    monitor_parser = subparsers.add_parser("monitor")
    monitor_parser.add_argument("--camera", type=int, default=argparse.SUPPRESS)
    monitor_parser.add_argument("--cameras", default=argparse.SUPPRESS)
    monitor_parser.add_argument("--threshold", type=float, default=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = Settings()
    if getattr(args, "camera", None) is not None:
        settings = replace(
            settings,
            camera_index=args.camera,
            camera_indexes=(args.camera,),
        )
    if getattr(args, "cameras", None):
        indexes = tuple(
            int(item.strip())
            for item in args.cameras.split(",")
            if item.strip()
        )
        if indexes:
            settings = replace(
                settings,
                camera_index=indexes[0],
                camera_indexes=indexes,
            )
    if getattr(args, "threshold", None) is not None:
        settings = replace(settings, threshold_l2=args.threshold)
    if args.command == "enroll":
        enroll(settings, args.employee, args.samples or settings.min_enrollment_samples)
    elif args.command == "monitor":
        monitor(settings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
