"""Módulo compartido de reconocimiento facial.

Centraliza la función ``match`` para evitar duplicación entre el modo CLI
(``main.py``) y el worker web (``web_worker.py``).
"""
from __future__ import annotations

import numpy as np


def match(
    embedding: np.ndarray,
    database: dict[str, np.ndarray],
    threshold: float,
) -> tuple[str | None, float]:
    """Compara *embedding* contra todos los perfiles en *database*.

    Devuelve ``(nombre, distancia_mínima)``. Si la distancia mínima supera
    *threshold*, el primer elemento es ``None`` (no autorizado).
    """
    best_name: str | None = None
    best_distance = float("inf")
    for name, matrix in database.items():
        distance = float(np.min(np.linalg.norm(matrix - embedding, axis=1)))
        if distance < best_distance:
            best_name, best_distance = name, distance
    return (best_name if best_distance < threshold else None), best_distance
