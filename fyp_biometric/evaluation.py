"""Controlled research audits and validation-only threshold calibration."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from .core import (FaceEngine, EnrollmentDB, RESEARCH_REFERENCE_THRESHOLD,
                   SCENARIOS, save_json)
from .data import read_manifest, resolve_manifest_image

def binary_verification_metrics(scenarios: dict) -> dict:
    """Calculate binary verification metrics from genuine and impostor outcomes."""
    genuine = scenarios.get('genuine', {})
    impostor = scenarios.get('impostor', {})
    tp = int(genuine.get('accepted', 0))
    fn = max(int(genuine.get('evaluated', 0)) - tp, 0)
    fp = int(impostor.get('accepted', 0))
    tn = max(int(impostor.get('evaluated', 0)) - fp, 0)

    def ratio(numerator: int, denominator: int) -> float | None:
        return round(numerator / denominator, 5) if denominator else None

    precision = ratio(tp, tp + fp)
    recall = ratio(tp, tp + fn)
    specificity = ratio(tn, tn + fp)
    f1 = ratio(2 * tp, 2 * tp + fp + fn)
    balanced_accuracy = (
        round((recall + specificity) / 2, 5)
        if recall is not None and specificity is not None
        else None
    )
    return {
        'counts': {
            'true_positive': tp,
            'false_negative': fn,
            'false_positive': fp,
            'true_negative': tn,
        },
        'confusion_matrix': {
            'actual_labels': ['genuine', 'impostor'],
            'predicted_labels': ['accepted', 'rejected'],
            'counts': [[tp, fn], [fp, tn]],
        },
        'accuracy': ratio(tp + tn, tp + fn + fp + tn),
        'precision': precision,
        'recall': recall,
        'sensitivity': recall,
        'specificity': specificity,
        'f1_score': f1,
        'balanced_accuracy': balanced_accuracy,
        'false_acceptance_rate': ratio(fp, fp + tn),
        'false_rejection_rate': ratio(fn, fn + tp),
    }


def summarize_attack_rows(rows: list[dict], threshold: float) -> dict:
    """Summarize evaluated and failed samples without inventing missing metrics."""
    result = {}
    for scenario in sorted(SCENARIOS):
        group = [r for r in rows if r['scenario'] == scenario]
        valid = [r for r in group if r.get('accepted') in (True, False)]
        accepted = sum(bool(r['accepted']) for r in valid)
        result[scenario] = {'total': len(group), 'evaluated': len(valid),
                            'errors': len(group)-len(valid), 'accepted': accepted,
                            'acceptance_rate': round(accepted/len(valid), 5) if valid else None}
    genuine = result['genuine']
    impostor = result['impostor']
    evaluation_metrics = binary_verification_metrics(result)
    attack_scenarios = {name: result[name] for name in ('photo','replay','deepfake')
                        if result[name]['evaluated'] > 0}
    total_attempts = sum(group['evaluated'] for group in attack_scenarios.values())
    total_successes = sum(group['accepted'] for group in attack_scenarios.values())
    experimental_attack_acceptance = (round(total_successes/total_attempts,5) if total_attempts else None)
    return {'threshold': threshold, 'created_utc': datetime.now(timezone.utc).isoformat(),
            'total_rows': len(rows), 'scenarios': result,
            'evaluation_metrics': evaluation_metrics,
            'confusion_matrix': evaluation_metrics['confusion_matrix'],
            'genuine_acceptance_rate': genuine['acceptance_rate'],
            'false_rejection_rate': evaluation_metrics['false_rejection_rate'],
            'false_acceptance_rate': evaluation_metrics['false_acceptance_rate'],
            'verification_precision': evaluation_metrics['precision'],
            'verification_recall': evaluation_metrics['recall'],
            'verification_f1': evaluation_metrics['f1_score'],
            'controlled_attack_acceptance_percent': round(100*experimental_attack_acceptance,2) if experimental_attack_acceptance is not None else None,
            'attack_risk_assessment': {
                'observed_attack_acceptance_index_0_to_100':round(100*experimental_attack_acceptance,2) if experimental_attack_acceptance is not None else None,
                'attack_trials':total_attempts,
                'interpretation':'Observed fraction of accepted attack samples in *this* test only; not a calibrated global security score.',
                'evidence_strength':'insufficient' if total_attempts<20 else 'still dataset-limited',
            },
            'note': 'Photo/replay acceptance measures only this controlled recognition-only baseline. '
                    'Detector errors are excluded from rate denominators and reported separately.'}


def attack_audit(manifest_path: str | Path, db: EnrollmentDB, engine: FaceEngine,
                 threshold: float, output: str | Path) -> dict:
    """Evaluate labeled samples and write per-sample CSV plus aggregate JSON."""
    manifest = Path(manifest_path)
    rows = []
    for source in read_manifest(manifest):
        path = resolve_manifest_image(manifest, source['sample_path'])
        row = {'sample_path': str(path), 'claimed_identity': source['claimed_identity'],
               'scenario': source['scenario'], 'similarity': '', 'accepted': None,
               'error': ''}
        try:
            match = db.verify(row['claimed_identity'], engine.analyze_file(path).embedding, threshold)
            if match['similarity'] is None:
                raise ValueError('Person is not enrolled: '+row['claimed_identity'])
            row['similarity'] = match['similarity']
            row['accepted'] = match['accepted']
        except (OSError, ValueError, RuntimeError) as exc:
            row['error'] = str(exc)
        rows.append(row)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    report = summarize_attack_rows(rows, threshold)
    save_json(output.with_suffix('.json'), report)
    return report


def calibrate_threshold(manifest_path: str | Path, db: EnrollmentDB, engine: FaceEngine,
                        output: str | Path, target_far: float = 0.01) -> dict:
    """Choose threshold on *validation-only* genuine/impostor images. Never use attack/test set."""
    if not 0 <= target_far <= 1:
        raise ValueError('Target FAR must be [0,1]')
    manifest = Path(manifest_path)
    scores, labels = [], []
    for row in read_manifest(manifest):
        if row['scenario'] not in {'genuine', 'impostor'}:
            raise ValueError('Calibration manifest must contain ONLY genuine and impostor rows')
        sample = engine.analyze_file(resolve_manifest_image(manifest, row['sample_path']))
        out = db.verify(row['claimed_identity'], sample.embedding, RESEARCH_REFERENCE_THRESHOLD)
        if out['similarity'] is None:
            raise ValueError(f'Calibration identity not enrolled: {row["claimed_identity"]}')
        scores.append(out['similarity']); labels.append(row['scenario'] == 'genuine')
    if sum(labels) < 2 or sum(not label for label in labels) < 2:
        raise ValueError('Need >= 2 genuine and >= 2 impostor validation comparisons')
    candidates = sorted(set([-1.0, 1.0] + [float(s) for s in scores] +
                            [min(1.0,float(np.nextafter(np.float64(s), np.float64(2)))) for s in scores]))
    ranked = []
    for threshold in candidates:
        truth = np.asarray(labels, dtype=bool)
        predicted = np.asarray(scores) >= threshold
        far = float(np.mean(predicted[~truth])); tar = float(np.mean(predicted[truth]))
        ranked.append({'threshold': threshold, 'far': far, 'tar': tar})
    satisfying = [x for x in ranked if x['far'] <= target_far]
    if not satisfying:
        raise ValueError('No threshold satisfies target FAR on this validation set')
    chosen = max(satisfying, key=lambda item: (item['tar'], item['threshold']))
    result = {'validation_genuine': sum(labels), 'validation_impostor': sum(not x for x in labels),
              'target_far': target_far, 'selected_threshold': chosen['threshold'],
              'observed_validation_far': chosen['far'], 'observed_validation_tar': chosen['tar'],
              'warning': 'This threshold is exploratory; lock it before unseen test data.'}
    save_json(output, result)
    return result


def select_threshold_from_validation(genuine_scores: list[float],
                                     impostor_scores: list[float],
                                     target_far: float=0.01) -> dict:
    """Calibrate only from validation scores; explicit fallback if insufficient."""
    if not 0 <= target_far <= 1:
        raise ValueError('target_far must be between 0 and 1')
    if len(genuine_scores) < 2 or len(impostor_scores) < 2:
        return {'selected_threshold': RESEARCH_REFERENCE_THRESHOLD,
                'source':'unvalidated_reference_fallback',
                'validation_genuine':len(genuine_scores),
                'validation_impostor':len(impostor_scores),
                'warning':'Insufficient validation pairs for threshold calibration; reference threshold is NOT security-validated.'}
    scores = genuine_scores + impostor_scores
    candidates = sorted(set([-1., 1.] + [float(v) for v in scores] +
                            [min(1.,float(np.nextafter(np.float64(v), np.float64(2)))) for v in scores]))
    ranked=[]
    for cutoff in candidates:
        far=sum(v >= cutoff for v in impostor_scores)/len(impostor_scores)
        tar=sum(v >= cutoff for v in genuine_scores)/len(genuine_scores)
        if far <= target_far:
            ranked.append((tar, cutoff, far))
    if not ranked:
        return {'selected_threshold':1.0, 'source':'unmet_far_target',
                'validation_genuine':len(genuine_scores),'validation_impostor':len(impostor_scores),
                'target_far':target_far,'observed_validation_far':sum(s>=1.0 for s in impostor_scores)/len(impostor_scores),
                'warning':'No threshold in [-1,1] meets requested FAR. Do NOT claim target achieved.'}
    best=max(ranked, key=lambda item: (item[0],item[1]))
    return {'selected_threshold':float(best[1]),'source':'validation_tuned',
            'validation_genuine':len(genuine_scores),'validation_impostor':len(impostor_scores),
            'target_far':target_far,'observed_validation_far':best[2],
            'observed_validation_tar':best[0],
            'warning':'Small datasets can yield unstable thresholds. Test set must remain unseen until final evaluation.'}
