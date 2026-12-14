"""Tests for shared authentication decisions and transparent risk scoring."""

from fyp_biometric.pipeline import decide_authentication
from fyp_biometric.risk import calculate_risk


def test_pipeline_rejects_failed_attack_check_before_recognition():
    checks = {
        'pad': {'passed': False},
        'deepfake': {'passed': True},
        'motion_proxy': {'passed': True},
    }
    result = decide_authentication(checks, {'accepted': True})
    assert result['status'] == 'REJECTED'
    assert 'pad' in result['reason']


def test_pipeline_is_inconclusive_when_model_is_missing():
    checks = {
        'pad': {'passed': None, 'state': 'unavailable'},
        'deepfake': {'passed': True},
        'motion_proxy': {'passed': True},
    }
    result = decide_authentication(checks)
    assert result['status'] == 'INCONCLUSIVE'
    assert 'pad' in result['missing_checks']


def test_unknown_person_is_rejected_after_authenticity_checks():
    checks = {
        'pad': {'passed': True},
        'deepfake': {'passed': True},
        'motion_proxy': {'passed': True},
    }
    result = decide_authentication(checks, {'accepted': False, 'reason': 'unknown_person'})
    assert result['status'] == 'REJECTED'
    assert result['reason'] == 'unknown_person'


def test_risk_score_exposes_missing_evidence_and_is_bounded():
    risk = calculate_risk({
        'pad': {'passed': False, 'attack_probability': 0.9},
        'deepfake': {'passed': None, 'state': 'unavailable'},
        'motion_proxy': {'passed': True},
    })
    assert 0 <= risk['risk_score'] <= 100
    assert 'deepfake' in risk['missing_evidence']
    assert risk['contributions']['pad'] > 0
    assert risk['method'].startswith('preliminary heuristic')
