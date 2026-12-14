"""Central runtime configuration for the local biometric research framework."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os


@dataclass(frozen=True)
class ProjectConfig:
    """Resolved project paths and security thresholds."""

    root: Path
    registry_db: Path
    recognition_db: Path
    pad_checkpoint: Path | None
    deepfake_checkpoint: Path | None
    recognition_threshold: float
    detector_threshold: float

    @classmethod
    def from_env(cls, root: str | Path = '.') -> 'ProjectConfig':
        base = Path(root).resolve()
        pad = os.getenv('FYP_PAD_CHECKPOINT')
        deepfake = os.getenv('FYP_DEEPFAKE_CHECKPOINT')
        return cls(
            root=base,
            registry_db=base / os.getenv('FYP_REGISTRY_DB', 'outputs/biometric.sqlite3'),
            recognition_db=base / os.getenv('FYP_DB', 'outputs/enrollment.npz'),
            pad_checkpoint=base / pad if pad else None,
            deepfake_checkpoint=base / deepfake if deepfake else None,
            recognition_threshold=float(os.getenv('FYP_THRESHOLD', '0.431831')),
            detector_threshold=float(os.getenv('FYP_DETECTOR_THRESHOLD', '0.5')),
        )
