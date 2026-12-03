"""Utilidades de captura de video con OpenCV para cámaras locales."""
from __future__ import annotations

from collections.abc import Iterator

import cv2
import numpy as np

from config import Settings


def open_camera(settings: Settings, camera_index: int | None = None) -> cv2.VideoCapture:
    """Abre la cámara indicada aplicando resolución MJPG y buffer mínimo."""
    index = settings.camera_index if camera_index is None else camera_index
    camera = cv2.VideoCapture(index)
    if not camera.isOpened():
        raise RuntimeError(
            f"No se pudo acceder a la cámara {index}. "
            "Usa --camera para probar otro índice."
        )
    camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, settings.frame_width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, settings.frame_height)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return camera


def frames(camera: cv2.VideoCapture) -> Iterator[np.ndarray]:
    """Itera continuamente sobre los frames capturados por *camera*."""
    while True:
        ok, frame = camera.read()
        if not ok:
            raise RuntimeError("La cámara dejó de entregar frames.")
        yield frame
