"""Script de evaluación cuantitativa para Face-Access Guard.

Permite medir Accuracy, Precision, Recall, F1-Score, FAR (False Acceptance Rate),
FRR (False Rejection Rate) y latencia de inferencia variando `THRESHOLD_L2` y
`PROCESS_EVERY_N_FRAMES`.

Modos de uso:
    python evaluate.py --dataset ruta/dataset
    python evaluate.py --from-database database/embeddings.npz --impostor-dir alerts
    python evaluate.py --synthetic
"""
from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from config import Settings
from database import EMBEDDING_SIZE, EmbeddingDatabase, load_database
from recognition import match

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMPOSTOR_DIR_NAMES = {"unknown", "impostor", "impostors", "intruder", "intruders", "no_autorizados"}
DEFAULT_THRESHOLDS = (0.55, 0.65, 0.75, 0.85, 0.95)


@dataclass(frozen=True)
class ProbeSample:
    """Muestra etiquetada para evaluación (`true_name=None` indica impostor)."""

    true_name: str | None
    embedding: np.ndarray


@dataclass(frozen=True)
class ThresholdMetrics:
    """Métricas de clasificación y tasas biométricas para un umbral L2."""

    threshold: float
    total_probes: int
    tp: int
    fp: int
    tn: int
    fn: int
    accuracy: float
    precision: float
    recall: float
    f1: float
    far: float
    frr: float


def evaluate_threshold(
    database: EmbeddingDatabase,
    probes: list[ProbeSample],
    threshold: float,
) -> ThresholdMetrics:
    """Evalúa un conjunto de muestras de prueba contra *database* bajo *threshold*."""
    tp = fp = tn = fn = 0
    total_authorized = 0
    authorized_rejected = 0
    total_impostors = 0
    impostors_accepted = 0

    for probe in probes:
        predicted, _ = match(probe.embedding, database, threshold)
        if probe.true_name is None:
            total_impostors += 1
            if predicted is None:
                tn += 1
            else:
                fp += 1
                impostors_accepted += 1
        else:
            total_authorized += 1
            if predicted == probe.true_name:
                tp += 1
            elif predicted is None:
                fn += 1
                authorized_rejected += 1
            else:
                fp += 1
                authorized_rejected += 1

    total = len(probes)
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    far = impostors_accepted / total_impostors if total_impostors else 0.0
    frr = authorized_rejected / total_authorized if total_authorized else 0.0

    return ThresholdMetrics(
        threshold=threshold,
        total_probes=total,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        f1=f1,
        far=far,
        frr=frr,
    )


def evaluate_thresholds(
    database: EmbeddingDatabase,
    probes: list[ProbeSample],
    thresholds: tuple[float, ...] | list[float] = DEFAULT_THRESHOLDS,
) -> list[ThresholdMetrics]:
    """Ejecuta un barrido de métricas sobre todos los umbrales indicados."""
    return [evaluate_threshold(database, probes, float(t)) for t in thresholds]


def leave_one_out_authorized_metrics(
    database: EmbeddingDatabase,
    thresholds: tuple[float, ...] | list[float] = DEFAULT_THRESHOLDS,
) -> dict[float, float]:
    """Calcula FRR leave-one-out sobre los perfiles ya enrolados en *database*."""
    results: dict[float, float] = {}
    for threshold in thresholds:
        total = 0
        rejected = 0
        for name, matrix in database.items():
            if len(matrix) < 2:
                continue
            for idx in range(len(matrix)):
                probe = matrix[idx]
                remaining = np.delete(matrix, idx, axis=0)
                reduced_db = {**database, name: remaining}
                predicted, _ = match(probe, reduced_db, float(threshold))
                total += 1
                if predicted != name:
                    rejected += 1
        results[float(threshold)] = (rejected / total) if total else 0.0
    return results


def _iter_images(directory: Path) -> list[Path]:
    return sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def _extract_dir_embeddings(
    directory: Path,
    pipeline,
    latencies_ms: list[float],
) -> list[np.ndarray]:
    embeddings: list[np.ndarray] = []
    for image_path in _iter_images(directory):
        frame = cv2.imread(str(image_path))
        if frame is None:
            continue
        start = time.perf_counter()
        detections = pipeline.detect(frame)
        latencies_ms.append((time.perf_counter() - start) * 1000.0)
        if len(detections) == 1:
            embeddings.append(detections[0].embedding)
    return embeddings


def build_synthetic_benchmark(
    seed: int = 42,
    num_identities: int = 4,
    enroll_samples: int = 12,
    probe_samples_per_id: int = 8,
    impostor_samples: int = 20,
) -> tuple[EmbeddingDatabase, list[ProbeSample]]:
    """Genera embeddings normalizados sintéticos para validar el pipeline de métricas."""
    rng = np.random.default_rng(seed)
    database: EmbeddingDatabase = {}
    probes: list[ProbeSample] = []

    centers = rng.normal(size=(num_identities, EMBEDDING_SIZE)).astype(np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)

    for idx in range(num_identities):
        name = f"usuario_{idx + 1}"
        enroll_noise = rng.normal(scale=0.025, size=(enroll_samples, EMBEDDING_SIZE)).astype(np.float32)
        matrix = centers[idx] + enroll_noise
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
        database[name] = matrix

        probe_noise = rng.normal(scale=0.03, size=(probe_samples_per_id, EMBEDDING_SIZE)).astype(np.float32)
        probe_vecs = centers[idx] + probe_noise
        probe_vecs /= np.linalg.norm(probe_vecs, axis=1, keepdims=True)
        for vec in probe_vecs:
            probes.append(ProbeSample(true_name=name, embedding=vec))

    for _ in range(impostor_samples):
        vec = rng.normal(size=(EMBEDDING_SIZE,)).astype(np.float32)
        vec /= np.linalg.norm(vec)
        probes.append(ProbeSample(true_name=None, embedding=vec))

    return database, probes


def format_markdown_report(
    metrics_list: list[ThresholdMetrics],
    latencies_ms: list[float] | None = None,
    title: str = "Resultados de Evaluación — Face-Access Guard",
) -> str:
    """Formatea los resultados de evaluación como tablas Markdown listas para informe."""
    lines = [
        f"# {title}",
        "",
        "## Barrido de umbral (`THRESHOLD_L2`)",
        "",
        "| Umbral L2 | Muestras | TP | FP | TN | FN | Accuracy | Precision | Recall | F1 | FAR | FRR |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in metrics_list:
        lines.append(
            f"| {item.threshold:.2f} | {item.total_probes} | {item.tp} | {item.fp} | "
            f"{item.tn} | {item.fn} | {item.accuracy:.3f} | {item.precision:.3f} | "
            f"{item.recall:.3f} | {item.f1:.3f} | {item.far:.3f} | {item.frr:.3f} |"
        )

    if latencies_ms:
        arr = np.asarray(latencies_ms, dtype=np.float64)
        mean_ms = float(np.mean(arr))
        p95_ms = float(np.percentile(arr, 95))
        lines.extend([
            "",
            "## Latencia de inferencia (MTCNN + InceptionResnetV1)",
            "",
            f"- Imágenes procesadas: **{len(arr)}**",
            f"- Latencia media por frame analizado: **{mean_ms:.1f} ms**",
            f"- Percentil 95 (p95): **{p95_ms:.1f} ms**",
            "",
            "| `PROCESS_EVERY_N_FRAMES` | Tiempo medio efectivo / frame de video | FPS teóricos máx. (límite CPU/GPU) |",
            "|---:|---:|---:|",
        ])
        for n in (1, 3, 5):
            eff_ms = mean_ms / n
            fps = 1000.0 / eff_ms if eff_ms > 0 else 0.0
            lines.append(f"| {n} | {eff_ms:.1f} ms | {fps:.1f} FPS |")

    return "\n".join(lines) + "\n"


def _run_dataset_mode(
    dataset_dir: Path,
    enroll_ratio: float,
    thresholds: tuple[float, ...],
) -> tuple[list[ThresholdMetrics], list[float]]:
    from face_pipeline import FacePipeline

    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"No existe el directorio de dataset: {dataset_dir}")

    pipeline = FacePipeline(Settings())
    database: EmbeddingDatabase = {}
    probes: list[ProbeSample] = []
    latencies_ms: list[float] = []

    for subdir in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
        embeddings = _extract_dir_embeddings(subdir, pipeline, latencies_ms)
        if not embeddings:
            continue
        if subdir.name.lower() in IMPOSTOR_DIR_NAMES:
            for vec in embeddings:
                probes.append(ProbeSample(true_name=None, embedding=vec))
            continue

        if len(embeddings) < 2:
            print(f"[AVISO] Se omite '{subdir.name}': requiere al menos 2 imágenes con rostro.")
            continue
        split_idx = max(1, min(len(embeddings) - 1, int(len(embeddings) * enroll_ratio)))
        database[subdir.name] = np.asarray(embeddings[:split_idx], dtype=np.float32)
        for vec in embeddings[split_idx:]:
            probes.append(ProbeSample(true_name=subdir.name, embedding=vec))

    if not database or not probes:
        raise RuntimeError(
            "No hubo suficientes perfiles/muestras válidas para evaluar el dataset."
        )
    return evaluate_thresholds(database, probes, thresholds), latencies_ms


def _run_database_mode(
    db_path: Path,
    impostor_dir: Path | None,
    thresholds: tuple[float, ...],
) -> tuple[list[ThresholdMetrics], list[float]]:
    database = load_database(db_path)
    probes: list[ProbeSample] = []
    latencies_ms: list[float] = []

    # Muestras autorizadas mediante validación leave-one-out
    for name, matrix in database.items():
        if len(matrix) < 2:
            continue
        for idx in range(len(matrix)):
            probes.append(ProbeSample(true_name=name, embedding=matrix[idx]))

    # Si se provee un directorio de impostores (por ejemplo, alerts/), extraer embeddings
    if impostor_dir is not None and impostor_dir.is_dir():
        from face_pipeline import FacePipeline

        pipeline = FacePipeline(Settings())
        for vec in _extract_dir_embeddings(impostor_dir, pipeline, latencies_ms):
            probes.append(ProbeSample(true_name=None, embedding=vec))

    # Evaluar usando matrices reducidas para cada muestra autorizada
    metrics: list[ThresholdMetrics] = []
    for threshold in thresholds:
        tp = fp = tn = fn = 0
        total_auth = rejected_auth = 0
        total_imp = accepted_imp = 0

        for name, matrix in database.items():
            if len(matrix) < 2:
                continue
            for idx in range(len(matrix)):
                reduced_db = {**database, name: np.delete(matrix, idx, axis=0)}
                predicted, _ = match(matrix[idx], reduced_db, float(threshold))
                total_auth += 1
                if predicted == name:
                    tp += 1
                elif predicted is None:
                    fn += 1
                    rejected_auth += 1
                else:
                    fp += 1
                    rejected_auth += 1

        for probe in probes:
            if probe.true_name is not None:
                continue
            predicted, _ = match(probe.embedding, database, float(threshold))
            total_imp += 1
            if predicted is None:
                tn += 1
            else:
                fp += 1
                accepted_imp += 1

        total = total_auth + total_imp
        accuracy = (tp + tn) / total if total else 0.0
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        far = accepted_imp / total_imp if total_imp else 0.0
        frr = rejected_auth / total_auth if total_auth else 0.0
        metrics.append(
            ThresholdMetrics(
                threshold=float(threshold),
                total_probes=total,
                tp=tp,
                fp=fp,
                tn=tn,
                fn=fn,
                accuracy=accuracy,
                precision=precision,
                recall=recall,
                f1=f1,
                far=far,
                frr=frr,
            )
        )

    return metrics, latencies_ms


def build_parser() -> argparse.ArgumentParser:
    """Construye el parser de argumentos CLI para `evaluate.py`."""
    parser = argparse.ArgumentParser(description="Evaluación de métricas de Face-Access Guard")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dataset", type=Path, help="Directorio con subcarpetas por identidad y/o 'unknown/'")
    group.add_argument("--from-database", type=Path, help="Ruta a embeddings.npz para evaluación leave-one-out")
    group.add_argument("--synthetic", action="store_true", help="Ejecuta prueba con embeddings sintéticos")
    parser.add_argument("--impostor-dir", type=Path, help="Carpeta opcional de imágenes de no autorizados")
    parser.add_argument("--enroll-ratio", type=float, default=0.5, help="Proporción de imágenes por identidad para enrolar")
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=list(DEFAULT_THRESHOLDS),
        help="Lista de umbrales L2 a evaluar",
    )
    parser.add_argument("--markdown-out", type=Path, help="Archivo donde guardar la tabla Markdown")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Punto de entrada CLI del script de evaluación."""
    args = build_parser().parse_args(argv)
    thresholds = tuple(args.thresholds)

    if args.synthetic:
        database, probes = build_synthetic_benchmark()
        metrics = evaluate_thresholds(database, probes, thresholds)
        latencies_ms: list[float] = []
        title = "Resultados de Evaluación (Benchmark Sintético)"
    elif args.dataset is not None:
        metrics, latencies_ms = _run_dataset_mode(args.dataset, args.enroll_ratio, thresholds)
        title = f"Resultados de Evaluación — {args.dataset.name}"
    else:
        metrics, latencies_ms = _run_database_mode(args.from_database, args.impostor_dir, thresholds)
        title = f"Resultados de Evaluación — {args.from_database.name}"

    report = format_markdown_report(metrics, latencies_ms or None, title=title)
    print(report)
    if args.markdown_out is not None:
        args.markdown_out.write_text(report, encoding="utf-8")
        print(f"[OK] Reporte guardado en {args.markdown_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
