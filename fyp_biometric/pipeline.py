"""Shared security-gated authentication decision engine."""

from __future__ import annotations


def decide_authentication(checks: dict, recognition: dict | None = None) -> dict:
    """Apply fail-closed policy and return a standardized decision result."""
    failed = [name for name, evidence in checks.items() if evidence.get('passed') is False]
    missing = [name for name, evidence in checks.items() if evidence.get('passed') is None]

    if failed:
        return {
            'status': 'REJECTED',
            'reason': 'failed_checks:' + ','.join(sorted(failed)),
            'failed_checks': sorted(failed),
            'missing_checks': sorted(missing),
        }
    if missing:
        return {
            'status': 'INCONCLUSIVE',
            'reason': 'unavailable_checks:' + ','.join(sorted(missing)),
            'failed_checks': [],
            'missing_checks': sorted(missing),
        }
    if recognition is None:
        return {
            'status': 'INCONCLUSIVE',
            'reason': 'identity_evidence_not_available',
            'failed_checks': [],
            'missing_checks': [],
        }
    if not recognition.get('accepted'):
        return {
            'status': 'REJECTED',
            'reason': recognition.get('reason', 'unknown_person'),
            'failed_checks': [],
            'missing_checks': [],
        }
    return {
        'status': 'AUTHENTICATED',
        'reason': 'match',
        'failed_checks': [],
        'missing_checks': [],
    }
