"""Unit tests for shared pipeline, risk, and anomaly modules."""

import numpy as np

from fyp_biometric.pipeline import decide_authentication
from fyp_biometric.risk import calculate_risk


def test_fail_closed_pipeline_rejects_attack_before_identity():
    result = decide_authentication({'pad': {'passed': False}, 'deepfake': {'passed': True}})
    assert result['status'] == 'REJECTED'
    assert 'pad' in result['reason']


def test_pipeline_returns_inconclusive_when_model_missing():
    result = decide_authentication({'pad': {'passed': None}, 'deepfake': {'passed': True}})
    assert result['status'] == 'INCONCLUSIVE'
    assert result['missing_checks'] == ['pad']


def test_pipeline_authenticates_only_with_recognized_identity():
    result = decide_authentication(
        {'pad': {'passed': True}, 'deepfake': {'passed': True}},
        {'accepted': True, 'reason': 'match'},
    )
    assert result['status'] == 'AUTHENTICATED'


def test_risk_score_is_transparent_and_bounded():
    result = calculate_risk({
        'pad': {'passed': False, 'attack_probability': 0.9},
        'deepfake': {'passed': True, 'attack_probability': 0.1},
        'motion_proxy': {'passed': True},
        'face_match': {'accepted': True},
    })
    assert 0 <= result['risk_score'] <= 100
    assert set(result['contributions']) == {'pad', 'deepfake', 'liveness', 'identity', 'quality'}
