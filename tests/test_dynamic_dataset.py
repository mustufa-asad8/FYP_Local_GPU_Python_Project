"""Offline logic tests: create empty images; use fake deterministic embeddings (no image data)."""
from pathlib import Path
import numpy as np
import pytest
from FYP_End_to_End import (discover_identity_dataset, split_person_images,
                            select_threshold_from_validation, run_dynamic_recognition,
                            train_identity_head, predict_identity_head, FaceSample)


class FakeEngine:
    """Provide deterministic embeddings without requiring an installed face model."""

    def analyze_file(self, filename):
        """Return a stable synthetic embedding based on the parent identity folder."""
        identity=Path(filename).parent.name
        mapping={'alice':np.array([1.,0.,0.]),'bob':np.array([0.,1.,0.]),
                 'charlie':np.array([0.,0.,1.]),'dana':np.array([0.5,0.5,0.7071])}
        if identity not in mapping:
            raise ValueError('not a recognized synthetic label')
        return FaceSample(mapping[identity], (0,0,1,1), None, np.zeros((1,1,3),np.uint8))


def create_dataset(tmp_path, counts):
    """Create synthetic identity folders containing distinguishable images."""
    p=tmp_path/'my_dataset'
    for identity,n in counts.items():
        sub=p/identity
        sub.mkdir(parents=True)
        for j in range(n):
            (sub/f'angle_{j:03d}.jpg').touch()
    return p


def test_discovery_and_splits_unequal_identity_counts(tmp_path):
    """Discover uneven identities and produce deterministic, disjoint image splits."""
    root=create_dataset(tmp_path, {'alice':1,'bob':2,'charlie':5,'dana':11})
    labels=discover_identity_dataset(root)
    assert set(labels)=={'alice','bob','charlie','dana'}
    for identity,paths in labels.items():
        splits=split_person_images(paths,identity=identity)
        assert sum(len(xs) for xs in splits.values())==len(paths)
        assert len(set(sum(splits.values(),[])))==len(paths)
        assert len(splits['enroll'])>=1
        if len(paths)>=3:
            assert len(splits['validation'])>=1 and len(splits['test'])>=1
        assert splits == split_person_images(paths,identity=identity)


def test_no_fixed_identity_count_and_fresh_per_dataset(tmp_path):
    """Support varying class counts and refuse to reuse an existing output store."""
    root=create_dataset(tmp_path,{'alice':4,'bob':5,'charlie':6})
    out=tmp_path/'output1'
    report=run_dynamic_recognition(root,out,FakeEngine())
    assert report['dataset_identity_count']==3
    assert report['dataset_images_count']==15
    assert report['enrolled_identity_count']==3
    assert report['calibration']['source']=='validation_tuned'
    assert report['scenarios']['genuine']['evaluated']>=3
    assert (out/'dataset_splits.json').exists()
    assert (out/'recognition_test_results.csv').exists()
    with pytest.raises(FileExistsError):
        run_dynamic_recognition(root,out,FakeEngine())
    second=create_dataset(tmp_path/'another',{'alice':1,'bob':4})
    report2=run_dynamic_recognition(second,tmp_path/'output2',FakeEngine())
    assert report2['dataset_images_count']==5
    assert report2['enrolled_identity_count']==2
    assert report2['calibration']['source']=='unvalidated_reference_fallback'


def test_validator_rejects_unlabeled_images(tmp_path):
    """Reject dataset images that cannot be assigned an identity label."""
    root=tmp_path/'people'
    root.mkdir()
    (root/'photo.jpg').touch()
    with pytest.raises(ValueError,match='inside per-person'):
        discover_identity_dataset(root)


def test_calibration_honesty_when_no_threshold_possible():
    """Expose the reference fallback when observed validation scores cannot calibrate."""
    result=select_threshold_from_validation([1.,1.],[1.,1.],target_far=0)
    assert result['source']=='unmet_far_target'
    assert result['observed_validation_far']==1


def test_trained_head_works_with_variable_classes(tmp_path):
    """Train and predict a lightweight identity head with a non-fixed class count."""
    for dataset_label, identities in [('setA',{'alice':3,'bob':3}),
                                      ('setB',{'alice':3,'bob':4,'charlie':5})]:
        root=create_dataset(tmp_path/dataset_label,identities)
        out=tmp_path/f'{dataset_label}.npz'
        trained=train_identity_head(root,out,FakeEngine())
        assert trained['class_count']==len(identities)
        assert out.exists()
        sample=root/'alice'/'angle_000.jpg'
        pred=predict_identity_head(out,FakeEngine().analyze_file(sample).embedding)
        assert pred['class_count']==len(identities)
        assert pred['predicted_identity']=='alice'
