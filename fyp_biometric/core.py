"""Shared primitives for face embeddings, enrollment templates, and JSON output."""

from __future__ import annotations

import json
import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import numpy as np

RESEARCH_REFERENCE_THRESHOLD = 0.431831

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}

SCENARIOS = {'genuine', 'impostor', 'photo', 'replay', 'deepfake'}

def validate_identity_name(identity: str) -> None:
    """Identity label can vary across datasets (including spaces), but must be safe."""
    if (not isinstance(identity,str) or not (1 <= len(identity) <= 64)
            or identity in {'.','..'}
            or any(ord(ch) < 32 or ch in '/\\' for ch in identity)):
        raise ValueError('Identity label must have 1-64 characters with no slashes or control characters')


def save_json(path: str | Path, data: dict) -> None:
    """Create parent folders and write strict, human-readable UTF-8 JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def unit_vector(value: np.ndarray) -> np.ndarray:
    """Validate an embedding and return its normalized float32 representation."""
    arr = np.asarray(value, dtype=np.float32).reshape(-1)
    if not np.isfinite(arr).all() or np.linalg.norm(arr) <= 1e-12:
        raise ValueError('Invalid or zero embedding')
    return arr / np.linalg.norm(arr)


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    """Calculate bounded cosine similarity after validating both vectors."""
    a, b = unit_vector(left), unit_vector(right)
    if a.shape != b.shape:
        raise ValueError(f'Dimension mismatch: {a.shape} vs {b.shape}')
    return float(np.clip(a @ b, -1.0, 1.0))


@dataclass
class FaceSample:
    """Bundle one detected face's embedding, geometry, landmarks, and crop."""

    embedding: np.ndarray
    bbox: tuple[int, int, int, int]
    keypoints: np.ndarray | None
    crop_bgr: np.ndarray


class FaceEngine:
    """InsightFace buffalo_l: detects face and extracts 512-D identity embedding.

    Select CUDA or DirectML only when the matching ONNX Runtime execution provider
    is installed and compatible with the local GPU.
    """
    def __init__(self, use_gpu: bool = False, det_size: int = 640,
                 use_directml: bool = False):
        """Initialize InsightFace once and verify requested execution providers."""
        try:
            import onnxruntime as ort
            from insightface.app import FaceAnalysis
        except ImportError as exc:
            raise RuntimeError('Install the base extra with `python -m pip install -e ".[base]"` and a matching ONNX runtime; see README') from exc
        if use_gpu and use_directml:
            raise ValueError('Choose either CUDA or DirectML, not both')
        provider = (
            'CUDAExecutionProvider' if use_gpu else
            'DmlExecutionProvider' if use_directml else
            'CPUExecutionProvider'
        )
        if use_gpu and hasattr(ort, 'preload_dlls'):
            try:
                ort.preload_dlls()
            except Exception:
                pass
        available = ort.get_available_providers()
        if provider not in available:
            if use_directml:
                raise RuntimeError(
                    'DirectML provider missing. On Windows, install the project '
                    'DirectML extra and verify the DirectX 12 GPU driver.'
                )
            if use_gpu:
                raise RuntimeError('CUDA provider missing. Use CPU or install compatible onnxruntime-gpu.')
            raise RuntimeError('CPUExecutionProvider is unavailable in this ONNX Runtime installation.')
        providers = ([provider, 'CPUExecutionProvider']
                     if provider != 'CPUExecutionProvider' else [provider])
        session_options = None
        if use_directml:
            session_options = ort.SessionOptions()
            session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            session_options.enable_mem_pattern = False
        self.app = FaceAnalysis(
            name='buffalo_l',
            providers=providers,
            allowed_modules=['detection', 'recognition'],
            sess_options=session_options,
        )
        self.app.prepare(
            ctx_id=0 if provider != 'CPUExecutionProvider' else -1,
            det_size=(det_size, det_size),
        )
        active = {name: model.session.get_providers() for name, model in self.app.models.items()
                  if hasattr(model, 'session')}
        if provider != 'CPUExecutionProvider' and active:
            missing = [name for name, model_providers in active.items()
                       if provider not in model_providers]
            if missing:
                raise RuntimeError(
                    f'{provider} was not registered on all loaded face models: '
                    f'{missing}. Active providers: {active}'
                )
        self.active_providers = active
        self.device = (
            'CUDA' if use_gpu else
            'DirectML' if use_directml else
            'CPU'
        )

    def analyze(self, bgr_image: np.ndarray) -> FaceSample:
        """Require one face, then extract its normalized embedding and crop."""
        if bgr_image is None or bgr_image.size == 0:
            raise ValueError('Image is empty/unreadable')
        detections = self.app.get(bgr_image)
        if len(detections) != 1:
            raise ValueError(f'Exactly one face required; found {len(detections)}')
        face = detections[0]
        embedding = getattr(face, 'normed_embedding', None)
        if embedding is None:
            embedding = getattr(face, 'embedding', None)
        if embedding is None:
            raise ValueError('No embedding returned by model')
        h, w = bgr_image.shape[:2]
        x0, y0, x1, y1 = np.round(face.bbox).astype(int)
        x0 = max(0, min(w-1, x0)); x1 = max(x0+1, min(w, x1))
        y0 = max(0, min(h-1, y0)); y1 = max(y0+1, min(h, y1))
        keypoints = getattr(face, 'kps', None)
        return FaceSample(unit_vector(embedding), (x0,y0,x1,y1),
                          np.asarray(keypoints, dtype=np.float32) if keypoints is not None else None,
                          bgr_image[y0:y1, x0:x1].copy())

    def analyze_file(self, image_path: str | Path) -> FaceSample:
        """Read an image from disk and pass the decoded pixels to analyze()."""
        import cv2
        image_path = Path(image_path)
        image = cv2.imread(str(image_path)) if image_path.exists() else None
        if image is None:
            raise FileNotFoundError(f'Unreadable or missing image: {image_path}')
        return self.analyze(image)


class EnrollmentDB:
    """Stores face templates, not raw face photographs. No pickle is used."""
    def __init__(self, path: str | Path):
        """Load the portable NPZ template store without enabling pickle."""
        self.path = Path(path)
        self.entries: dict[str, list[np.ndarray]] = defaultdict(list)
        if self.path.exists():
            with np.load(self.path, allow_pickle=False) as values:
                labels, vectors = values['labels'], values['vectors']
                if len(labels) != len(vectors):
                    raise ValueError('Corrupted database: lengths differ')
                for label, vector in zip(labels, vectors):
                    self.entries[str(label)].append(unit_vector(vector))

    def enroll(self, identity: str, embeddings: list[np.ndarray]) -> None:
        """Validate and append normalized templates for one identity."""
        validate_identity_name(identity)
        vectors = [unit_vector(v) for v in embeddings]
        if not vectors:
            raise ValueError('At least one face is required')
        existing = next((x for xs in self.entries.values() for x in xs), None)
        if existing is not None and any(v.shape != existing.shape for v in vectors):
            raise ValueError('Face embedding dimension mismatch')
        self.entries[identity].extend(vectors)
        self.save()

    def save(self) -> None:
        """Atomically replace the compressed template file with current entries."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = [(identity, vec) for identity, vectors in sorted(self.entries.items()) for vec in vectors]
        if not data:
            raise ValueError('Database contains no enrolled users')
        labels = np.asarray([label for label, _ in data], dtype='U64')
        vectors = np.stack([emb for _, emb in data]).astype(np.float32)
        tmp = self.path.with_name(self.path.name + '.temp.npz')
        np.savez_compressed(tmp, labels=labels, vectors=vectors)
        # Replace atomically so an interrupted write cannot corrupt the active templates.
        os.replace(tmp, self.path)

    def verify(self, identity: str, embedding: np.ndarray, threshold: float) -> dict:
        """Compare a query to one claimed identity and return an explicit reason."""
        validate_threshold(threshold)
        if identity not in self.entries:
            return {'identity': identity, 'accepted': False, 'similarity': None,
                    'threshold': threshold, 'reason': 'identity_not_enrolled'}
        score = max(cosine_similarity(embedding, v) for v in self.entries[identity])
        return {'identity': identity, 'accepted': bool(score >= threshold),
                'similarity': round(score, 6), 'threshold': threshold,
                'reason': 'match' if score >= threshold else 'non_match'}

    def identify(self, embedding: np.ndarray, threshold: float) -> dict:
        """Return the closest enrolled identity or an unknown-person result."""
        validate_threshold(threshold)
        if not self.entries:
            raise ValueError('Enrollment database is empty')
        identity, score = max(((key, max(cosine_similarity(embedding, v) for v in vs))
                               for key, vs in self.entries.items()), key=lambda item: item[1])
        accepted = score >= threshold
        return {'identity': identity if accepted else 'unknown', 'closest_identity': identity,
                'accepted': bool(accepted), 'similarity': round(score, 6), 'threshold': threshold}


def validate_threshold(threshold: float):
    """Reject cosine cutoffs outside the valid inclusive range [-1, 1]."""
    if not -1 <= float(threshold) <= 1:
        raise ValueError('Cosine threshold must be between -1 and 1')
