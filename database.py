"""Persistencia y normalización de la base de embeddings faciales (.npz)."""
from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np

EmbeddingDatabase = dict[str, np.ndarray]
EMBEDDING_SIZE = 512


def _normalize_matrix(value: np.ndarray, name: str) -> np.ndarray:
    matrix = np.asarray(value, dtype=np.float32)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    if matrix.ndim != 2 or matrix.shape[1] != EMBEDDING_SIZE:
        raise ValueError(f"Embedding inválido para {name}: forma {matrix.shape}")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(norms <= 1e-10):
        raise ValueError(f"Embedding nulo para {name}")
    return matrix / norms


def normalize_database(database: Mapping[str, np.ndarray]) -> EmbeddingDatabase:
    """Valida y normaliza a norma unitaria L2 todas las matrices de embeddings."""
    return {
        str(name): _normalize_matrix(value, str(name))
        for name, value in database.items()
    }


def save_database(path: Path, database: Mapping[str, np.ndarray]) -> None:
    """Guarda la base de embeddings de forma atómica en un archivo `.npz`."""
    normalized = normalize_database(database)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary_path, **normalized)
    temporary_path.replace(path)


def load_database(path: Path) -> EmbeddingDatabase:
    """Carga y normaliza los perfiles almacenados en *path*."""
    if not path.exists():
        raise FileNotFoundError(f"No existe la base de embeddings: {path}")
    with np.load(path, allow_pickle=False) as archive:
        return normalize_database({name: archive[name] for name in archive.files})


def delete_profile(path: Path, name: str) -> bool:
    """Elimina un perfil por nombre de la base `.npz` y devuelve si existía."""
    database = load_database(path)
    if name not in database:
        return False
    del database[name]
    if database:
        save_database(path, database)
    else:
        path.unlink(missing_ok=True)
    return True


