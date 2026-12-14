"""Transparent preliminary risk scoring for biometric authentication evidence."""

from __future__ import annotations


DEFAULT_WEIGHTS = {
    'pad': 35.0,
    'deepfake': 25.0,
    'liveness': 20.0,
    'identity': 10.0,
    'quality': 10.0,
}


def calculate_risk(checks: dict, weights: dict | None = None) -> dict:
    """Calculate a 0-100 heuristic risk score; missing evidence remains explicit."""
    weights = dict(DEFAULT_WEIGHTS if weights is None else weights)
    contributions = {}
    missing = []

    mapping = {
        'pad': ('pad',),
        'deepfake': ('deepfake',),
        'liveness': ('motion_proxy', 'liveness'),
        'identity': ('face_match',),
        'quality': ('quality',),
    }

    for factor, names in mapping.items():
        evidence = next((checks.get(name) for name in names if checks.get(name) is not None), None)
        if evidence is None:
            missing.append(factor)
            contributions[factor] = 0.0
            continue
        if isinstance(evidence, dict):
            passed = evidence.get('passed')
            if passed is False:
                normalized = 1.0
            elif passed is True:
                normalized = 0.0
            else:
                normalized = 0.5
                missing.append(factor)
            if 'attack_probability' in evidence:
                normalized = float(evidence['attack_probability'])
        else:
            normalized = 0.0 if evidence else 1.0
        contribution = weights.get(factor, 0.0) * normalized
        contributions[factor] = round(contribution, 3)

    score = max(0.0, min(100.0, sum(contributions.values())))
    category = 'low' if score < 25 else 'medium' if score < 60 else 'high'
    return {
        'risk_score': round(score, 3),
        'risk_category': category,
        'contributions': contributions,
        'missing_evidence': missing,
        'method': 'preliminary heuristic; weights are not calibrated probabilities',
    }
