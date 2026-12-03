"""Pipeline de detección facial (MTCNN) y extracción de embeddings (FaceNet)."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch
from PIL import Image
from facenet_pytorch import InceptionResnetV1, MTCNN, extract_face

from config import Settings


@dataclass(frozen=True)
class Detection:
    """Resultado de detección para un rostro: caja, confianza y embedding L2."""

    box: tuple[int, int, int, int]
    probability: float
    embedding: np.ndarray


class FacePipeline:
    """Encapsula MTCNN e InceptionResnetV1 (VGGFace2) para inferencia facial."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.mtcnn = MTCNN(
            image_size=160,
            margin=20,
            min_face_size=settings.min_face_size,
            keep_all=True,
            device=self.device,
        )
        self.resnet = InceptionResnetV1(pretrained="vggface2").eval().to(self.device)

    @staticmethod
    def quality_score(frame: np.ndarray) -> float:
        """Calcula una métrica de nitidez mediante la varianza del Laplaciano."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Detecta rostros en un frame BGR y devuelve sus embeddings normalizados."""
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        boxes, probabilities = self.mtcnn.detect(image)
        if boxes is None or probabilities is None:
            return []

        tensors = []
        valid_boxes: list[tuple[int, int, int, int]] = []
        valid_probabilities: list[float] = []
        for box, probability in zip(boxes, probabilities):
            if probability is None or probability < self.settings.detection_probability:
                continue
            tensor = extract_face(image, box, image_size=160, margin=20)
            tensors.append((tensor - 127.5) / 128.0)
            valid_boxes.append(tuple(int(value) for value in box))
            valid_probabilities.append(float(probability))

        if not tensors:
            return []
        with torch.inference_mode():
            embeddings = self.resnet(torch.stack(tensors).to(self.device)).cpu().numpy()
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / np.maximum(norms, 1e-10)
        return [
            Detection(box, probability, embedding)
            for box, probability, embedding in zip(
                valid_boxes, valid_probabilities, embeddings
            )
        ]
