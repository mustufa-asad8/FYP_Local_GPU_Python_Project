"""Verify ArcFace preparation can preserve all usable images as training-only data."""

from types import SimpleNamespace

import cv2
import numpy as np


def test_arcface_train_only_prepare_uses_all_source_images(tmp_path, monkeypatch):
    """Retain usable samples, report failures, and create no validation/test splits."""
    import fyp_biometric.arcface as train_arcface

    class FakeFaceEngine:
        """Provide deterministic face crops and one controlled failure case."""

        def __init__(self, use_gpu=False):
            """Match the production engine constructor without initializing a model."""
            pass

        def analyze(self, image):
            """Return an image crop or simulate a face-detection error."""
            if image[0, 0, 0] == 255:
                raise ValueError('synthetic face detection failure')
            return SimpleNamespace(keypoints=None, crop_bgr=image)

    monkeypatch.setattr(train_arcface, 'FaceEngine', FakeFaceEngine)
    source = tmp_path / 'all_train'
    for identity, image_count in {'person_a': 1, 'person_b': 2, 'person_failed': 1}.items():
        folder = source / identity
        folder.mkdir(parents=True)
        for index in range(image_count):
            fill = 255 if identity == 'person_failed' else index * 30
            image = np.full((16, 16, 3), fill, dtype=np.uint8)
            assert cv2.imwrite(str(folder / f'{index}.png'), image)

    result = train_arcface.prepare(source, tmp_path / 'aligned', train_only=True)

    assert result['training_only'] is True
    assert result['saved'] == {'enroll': 3, 'validation': 0, 'test': 0}
    assert len(result['errors']) == 1
    assert len(list((tmp_path / 'aligned' / 'enroll').rglob('*.jpg'))) == 3
    assert not (tmp_path / 'aligned' / 'enroll' / 'person_failed').exists()
    assert not (tmp_path / 'aligned' / 'validation').exists()
    assert not (tmp_path / 'aligned' / 'test').exists()