"""Dataset-level recognition runs and closed-set identity-head training."""

from __future__ import annotations

import csv
import os
from pathlib import Path
import numpy as np
from .core import FaceEngine, EnrollmentDB, save_json, unit_vector
from .data import discover_identity_dataset, split_person_images
from .evaluation import select_threshold_from_validation, summarize_attack_rows

def run_dynamic_recognition(dataset_root: str | Path, out_dir: str | Path,
                            engine: FaceEngine, seed: int=42,
                            validation_fraction: float=0.2,
                            test_fraction: float=0.2,
                            target_far: float=0.01,
                            overwrite: bool=False) -> dict:
    """One-command variable-identity baseline, no incoming CSV or fixed images/person.

    Creates NEW enrollment DB for each run; never silently appends identities from old dataset.
    Threshold calibrated only on validation; reports all test errors separately.
    """
    root=Path(dataset_root).resolve()
    out=Path(out_dir).resolve()
    if out == root or out.is_relative_to(root):
        raise ValueError('Output directory must be outside the input dataset directory')
    db_path=out/'enrollment.npz'
    if db_path.exists() and not overwrite:
        raise FileExistsError(f'{db_path} already exists. Choose new --out or use --overwrite')
    identities=discover_identity_dataset(root)
    out.mkdir(parents=True,exist_ok=True)
    splits={person:split_person_images(images,seed,validation_fraction,test_fraction,person)
            for person,images in identities.items()}
    inventory={'dataset_root':str(root),'seed':seed,'identity_count_discovered':len(identities),
               'images_total_discovered':sum(len(v) for v in identities.values()),
               'identities':{person:{part:len(items) for part,items in sub.items()}
                             for person,sub in splits.items()},
               'note':'Image-level random split; photos from same capture session may leak. For rigorous research use session-disjoint splits.'}
    save_json(out/'dataset_inventory.json',inventory)
    save_json(out/'dataset_splits.json',{
        'seed':seed,
        'splits':{person:{part:[str(x) for x in items] for part,items in sub.items()}
                  for person,sub in splits.items()}})
    errors=[]
    db=EnrollmentDB(db_path)
    db.entries.clear()
    for identity, group in splits.items():
        embeddings=[]
        for image_path in group['enroll']:
            try:
                embeddings.append(engine.analyze_file(image_path).embedding)
            except (OSError, ValueError, RuntimeError) as ex:
                errors.append({'phase':'enroll','identity':identity,'image':str(image_path),'error':str(ex)})
        if embeddings:
            db.enroll(identity,embeddings)
    if not db.entries:
        raise ValueError('No usable enrollment images; inspect outputs/dataset_inventory.json and input faces')
    identities_enrolled=sorted(db.entries)
    def score_part(part: str):
        """Score one split against genuine and impostor identity claims."""
        genuine_scores=[]; impostor_scores=[]; records=[]
        for identity,group in splits.items():
            if identity not in db.entries:
                continue
            for image_path in group[part]:
                try:
                    embedding=engine.analyze_file(image_path).embedding
                    g=db.verify(identity,embedding,-1.)
                    genuine_scores.append(g['similarity'])
                    records.append({'split':part,'scenario':'genuine','image_path':str(image_path),
                                    'claimed_identity':identity,'actual_identity':identity,
                                    'similarity':g['similarity'],'error':''})
                    if len(identities_enrolled)>1:
                        for other in identities_enrolled:
                            if other == identity:
                                continue
                            i=db.verify(other,embedding,-1.)
                            impostor_scores.append(i['similarity'])
                            records.append({'split':part,'scenario':'impostor','image_path':str(image_path),
                                            'claimed_identity':other,'actual_identity':identity,
                                            'similarity':i['similarity'],'error':''})
                except (OSError,ValueError,RuntimeError) as ex:
                    errors.append({'phase':part,'identity':identity,'image':str(image_path),'error':str(ex)})
        return genuine_scores, impostor_scores, records
    vg,vi,_=score_part('validation')
    calibration=select_threshold_from_validation(vg,vi,target_far)
    threshold=calibration['selected_threshold']
    save_json(out/'calibration.json',calibration)
    _,_,test_rows=score_part('test')
    eval_rows=[{**r,'accepted':bool(r['similarity'] >= threshold)} for r in test_rows]
    with (out/'recognition_test_results.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['split','scenario','image_path','claimed_identity',
                                           'actual_identity','similarity','error','accepted'])
        writer.writeheader();writer.writerows(eval_rows)
    summary=summarize_attack_rows(eval_rows,threshold)
    summary.update({'model':'InsightFace buffalo_l pretrained embeddings, identity template enrollment',
                    'dataset_identity_count':len(identities),'enrolled_identity_count':len(db.entries),
                    'dataset_images_count':inventory['images_total_discovered'],
                    'processed_test_images':len([r for r in eval_rows if r['scenario']=='genuine']),
                    'calibration':calibration,
                    'errors':errors,
                    'warning':'Identity enrollment is not backbone training. FAR/FRR depend on data and sample counts. No spoof/deepfake attacks were present unless separately collected.'})
    save_json(out/'recognition_summary.json',summary)
    return summary


def train_identity_head(dataset_root: str | Path, checkpoint: str | Path,
                        engine: FaceEngine, overwrite: bool=False) -> dict:
    """Train a variable-class sklearn logistic regression on 512-D face embeddings.

    Every *new dataset* gets its own checkpoint. Labels and image counts are discovered;
    no CSV and no fixed 10/20/100-class output layer. Requires >=2 identities.
    """
    try:
        from sklearn.linear_model import LogisticRegression
    except ImportError as ex:
        raise RuntimeError('Install scikit-learn with the project base extra: `python -m pip install -e ".[base]"`') from ex
    root=Path(dataset_root)
    checkpoint=Path(checkpoint)
    if checkpoint.exists() and not overwrite:
        raise FileExistsError(f'{checkpoint} exists; use different --checkpoint or --overwrite')
    mapping=discover_identity_dataset(root)
    features=[]; labels=[]; errors=[]
    for identity, paths in mapping.items():
        for path in paths:
            try:
                features.append(engine.analyze_file(path).embedding)
                labels.append(identity)
            except (ValueError, OSError, RuntimeError) as ex:
                errors.append({'identity':identity,'image':str(path),'error':str(ex)})
    unique=sorted(set(labels))
    if len(unique)<2:
        raise ValueError('At least 2 identities with usable images are required to train an identity head')
    learner=LogisticRegression(max_iter=1000, class_weight='balanced')
    learner.fit(np.asarray(features,dtype=np.float32),np.asarray(labels))
    checkpoint.parent.mkdir(parents=True,exist_ok=True)
    weights=np.asarray(learner.coef_, dtype=np.float32)
    bias=np.asarray(learner.intercept_,dtype=np.float32)
    labels_array=np.asarray(learner.classes_,dtype='U64')
    temp=checkpoint.with_name(checkpoint.name+'.temp.npz')
    np.savez_compressed(temp,classes=labels_array,coefficients=weights,intercept=bias)
    os.replace(temp,checkpoint)
    report={'dataset_root':str(root.resolve()),'checkpoint':str(checkpoint.resolve()),
            'class_count':len(unique),'images_processed':len(labels),
            'images_failed':len(errors),'images_per_identity':{x:labels.count(x) for x in unique},
            'errors':errors,'model':'closed-set LogisticRegression on pretrained InsightFace embeddings',
            'warning':'This is a TRAINED classifier head, NOT fine-tuning the ArcFace feature extractor. '
                      'Train data accuracy not reported as independent generalization. '
                      'Use held-out, session-disjoint datasets for valid evaluation; unknown identity rejection is not calibrated.'}
    save_json(checkpoint.with_suffix('.training.json'),report)
    return report


def predict_identity_head(checkpoint: str | Path, embedding: np.ndarray) -> dict:
    """Load a saved linear identity head and classify one normalized embedding."""
    """Predict with numeric saved identity head, with no sklearn/pickle at inference."""
    with np.load(checkpoint,allow_pickle=False) as f:
        labels=f['classes'].astype(str).tolist()
        weights=f['coefficients']
        bias=f['intercept']
    x=unit_vector(embedding)
    if x.shape[0]!=weights.shape[1]:
        raise ValueError('Embedding dimensions differ from trained identity head')
    logits=np.asarray(weights @ x + bias,dtype=np.float64)
    if len(labels)==2 and len(logits)==1:
        logits=np.asarray([0.,logits[0]])
    if len(logits)!=len(labels):
        raise ValueError('Malformed checkpoint: class/weight mismatch')
    probs=np.exp(logits-np.max(logits))
    probs=probs/np.sum(probs)
    index=int(np.argmax(probs))
    return {'predicted_identity':labels[index],
            'classifier_probability':round(float(probs[index]),6),
            'class_count':len(labels),
            'warning':'Closed-set classifier. Probability is NOT a liveness check or calibrated unknown-person threshold.'}
