"""Lightweight one-class anomaly detection using Isolation Forest."""

from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np


class IsolationForestAnomalyDetector:
    """Train and apply a one-class or Isolation Forest anomaly model."""

    def __init__(self, contamination: float = 0.05, random_state: int = 42):
        from sklearn.ensemble import IsolationForest
        self.model = IsolationForest(
            contamination=contamination,
            random_state=random_state,
            n_estimators=200,
        )

    def fit(self, genuine_features: list[list[float] | np.ndarray]) -> dict:
        x = np.asarray(genuine_features, dtype=np.float32)
        if x.ndim != 2 or len(x) < 2:
            raise ValueError('At least two genuine feature rows are required')
        self.model.fit(x)
        scores = -self.model.score_samples(x)
        return {
            'samples': len(x),
            'feature_count': x.shape[1],
            'genuine_anomaly_score_mean': round(float(scores.mean()), 6),
        }

    def predict(self, features: list[float] | np.ndarray) -> dict:
        x = np.asarray(features, dtype=np.float32).reshape(1, -1)
        label = int(self.model.predict(x)[0])
        anomaly_score = float(-self.model.score_samples(x)[0])
        return {
            'passed': bool(label == 1),
            'state': 'genuine_pattern' if label == 1 else 'anomaly_detected',
            'anomaly_score': round(anomaly_score, 6),
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, path)

    def load(self, path: str | Path) -> None:
        self.model = joblib.load(path)
