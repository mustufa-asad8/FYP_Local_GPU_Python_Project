"""Pure logic tests do NOT require model downloads or user facial images."""
from pathlib import Path
import numpy as np
import pytest

from FYP_End_to_End import (unit_vector, cosine_similarity, EnrollmentDB,
                            summarize_attack_rows, calibrate_threshold,
                            attack_audit, head_turn_proxy, layered_verification,
                            FaceSample)


def test_similarity():
    """Measure cosine similarity and reject incompatible embedding dimensions."""
    assert cosine_similarity(np.array([1., 0.]),np.array([2.,0.])) == pytest.approx(1.)
    assert cosine_similarity(np.array([1.,0.]),np.array([-1.,0.])) == pytest.approx(-1.)
    with pytest.raises(ValueError): unit_vector(np.zeros(2))


def test_database_enroll_verify_identify(tmp_path):
    """Persist templates and verify both known and unknown identity outcomes."""
    db=EnrollmentDB(tmp_path/'people.npz')
    db.enroll('personA',[np.array([1.,0.,0.])])
    db.enroll('personB',[np.array([0.,1.,0.])])
    assert db.verify('personA',np.array([1.,0.,0.]),0.5)['accepted']
    assert not db.verify('personA',np.array([0.,1.,0.]),0.5)['accepted']
    assert db.identify(np.array([1.,0.,0.]),0.5)['identity']=='personA'
    assert db.identify(np.array([0.,0.,1.]),0.5)['identity']=='unknown'
    assert EnrollmentDB(tmp_path/'people.npz').verify('personB',np.array([0.,1.,0.]),0.5)['accepted']
    assert not db.verify('not_known',np.array([1.,0.,0.]),0.5)['accepted']


def test_audit_summary_no_attack_values_are_invented():
    """Leave attack rates undefined when no labeled attack samples were evaluated."""
    rows=[{'scenario':'genuine','accepted':True}, {'scenario':'impostor','accepted':False},
          {'scenario':'photo','accepted':True}, {'scenario':'replay','accepted':None}]
    summary=summarize_attack_rows(rows,0.4)
    assert summary['genuine_acceptance_rate']==1.
    assert summary['false_acceptance_rate']==0.
    assert summary['controlled_attack_acceptance_percent']==100.
    assert summary['scenarios']['replay']['acceptance_rate'] is None
    assert summary['attack_risk_assessment']['attack_trials']==1
    assert summary['attack_risk_assessment']['evidence_strength']=='insufficient'
    assert summary['confusion_matrix']['counts']==[[1,0],[0,1]]
    assert summary['evaluation_metrics']['accuracy']==1.0
    assert summary['evaluation_metrics']['specificity']==1.0


def test_binary_verification_metrics_report_all_confusion_counts():
    """Calculate standard metrics from genuine/impostor accepted decisions."""
    rows=[
        {'scenario':'genuine','accepted':True},
        {'scenario':'genuine','accepted':False},
        {'scenario':'impostor','accepted':True},
        {'scenario':'impostor','accepted':False},
        {'scenario':'photo','accepted':None},
    ]
    summary=summarize_attack_rows(rows,0.5)

    assert summary['confusion_matrix']['counts']==[[1,1],[1,1]]
    assert summary['evaluation_metrics']['counts']=={
        'true_positive':1,'false_negative':1,'false_positive':1,'true_negative':1,
    }
    assert summary['evaluation_metrics']['accuracy']==0.5
    assert summary['evaluation_metrics']['precision']==0.5
    assert summary['evaluation_metrics']['recall']==0.5
    assert summary['evaluation_metrics']['specificity']==0.5
    assert summary['evaluation_metrics']['f1_score']==0.5
    assert summary['evaluation_metrics']['balanced_accuracy']==0.5
    assert summary['evaluation_metrics']['false_acceptance_rate']==0.5
    assert summary['evaluation_metrics']['false_rejection_rate']==0.5


def test_binary_verification_metrics_leave_undefined_rates_unreported():
    """Do not invent negative-class metrics when no impostor trials exist."""
    summary=summarize_attack_rows([{'scenario':'genuine','accepted':True}],0.5)

    assert summary['evaluation_metrics']['counts']=={
        'true_positive':1,'false_negative':0,'false_positive':0,'true_negative':0,
    }
    assert summary['evaluation_metrics']['accuracy']==1.0
    assert summary['evaluation_metrics']['specificity'] is None
    assert summary['evaluation_metrics']['false_acceptance_rate'] is None


class DummyFaceEngine:
    """Return known test vectors in place of expensive model inference."""

    def analyze_file(self, filename):
        """Return a deterministic synthetic face sample selected by filename."""
        name=Path(filename).name
        em=np.array([1.,0.]) if 'positive' in name or 'photo' in name else np.array([0.,1.])
        return FaceSample(unit_vector(em), (0,0,10,10), None,np.zeros((10,10,3),dtype=np.uint8))


def test_attack_audit_reports_denominators(tmp_path):
    """Report exact scenario totals and exclude errored samples from evaluated rates."""
    database=EnrollmentDB(tmp_path/'registered.npz')
    database.enroll('a',[np.array([1.,0.])])
    manifest=tmp_path/'samples.csv'
    manifest.write_text('sample_path,claimed_identity,scenario\npositive.jpg,a,genuine\nnegative.jpg,a,impostor\nphoto.jpg,a,photo\n',encoding='utf-8')
    result=attack_audit(manifest,database,DummyFaceEngine(),0.7,tmp_path/'out.csv')
    assert result['total_rows']==3
    assert result['scenarios']['photo']['acceptance_rate']==1.
    assert result['false_acceptance_rate']==0.
    assert (tmp_path/'out.json').exists()


def test_calibration_uses_validation_only(tmp_path):
    """Calibrate thresholds from genuine/impostor validation data only."""
    database=EnrollmentDB(tmp_path/'people.npz')
    database.enroll('a',[np.array([1.,0.])])
    manifest=tmp_path/'val.csv'
    manifest.write_text('sample_path,claimed_identity,scenario\npositive1.jpg,a,genuine\npositive2.jpg,a,genuine\nnegative1.jpg,a,impostor\nnegative2.jpg,a,impostor\n',encoding='utf-8')
    result=calibrate_threshold(manifest,database,DummyFaceEngine(),tmp_path/'c.json',0.)
    assert result['observed_validation_far']==0
    assert result['observed_validation_tar']==1


def test_head_motion_proxy():
    """Validate the normalized landmark movement cue and its input checks."""
    kps=np.array([[1.,2.],[3.,2.],[2.5,3.],[1.3,4.],[2.7,4.]])
    assert head_turn_proxy(kps)>0
    with pytest.raises(ValueError): head_turn_proxy(np.zeros((5,2)))
    kps[2,0]=np.nan
    with pytest.raises(ValueError): head_turn_proxy(kps)


def test_webcam_capture_without_saved_frames_is_an_error(tmp_path, monkeypatch):
    """Raise an explicit error and release resources when no frame was captured."""
    import sys
    from types import SimpleNamespace
    from fyp_biometric.liveness import capture_webcam

    calls = []

    class Camera:
        """Mock a camera that supplies a frame but receives no capture key."""

        def isOpened(self):
            """Report that the mocked camera opened successfully."""
            return True

        def read(self):
            """Return one synthetic frame to exercise the cleanup path."""
            return True, np.zeros((8, 8, 3), dtype=np.uint8)

        def release(self):
            """Record that the camera resource was released."""
            calls.append('release')

    fake_cv2 = SimpleNamespace(
        VideoCapture=lambda _index: Camera(),
        getTickCount=lambda: 0,
        getTickFrequency=lambda: 1,
        imshow=lambda *_args: None,
        waitKey=lambda _delay: 27,
        destroyAllWindows=lambda: calls.append('destroy'),
    )
    monkeypatch.setitem(sys.modules, 'cv2', fake_cv2)

    with pytest.raises(RuntimeError, match='No webcam capture was saved'):
        capture_webcam(tmp_path / 'empty.jpg')
    assert calls == ['release', 'destroy']


def test_missing_detectors_never_auto_approve(tmp_path):
    """Keep absent PAD or deepfake models inconclusive rather than approving."""
    database=EnrollmentDB(tmp_path/'people.npz')
    database.enroll('a',[np.array([1.,0.])])
    result=layered_verification(DummyFaceEngine(),database,'a','positive.jpg',0.5)
    assert result['status']=='INCONCLUSIVE'
    assert result['checks']['pad'] is None


def test_rejects_invalid_name(tmp_path):
    """Reject unsafe identity labels before they can become stored records."""
    db=EnrollmentDB(tmp_path/'x.npz')
    with pytest.raises(ValueError): db.enroll('../bob',[np.array([1,0])])


def test_folder_only_images_no_csv_for_audit(tmp_path):
    """Build an audit manifest from the supported labeled folder layout."""
    from FYP_End_to_End import read_manifest
    db=EnrollmentDB(tmp_path/'people.npz')
    db.enroll('person01',[np.array([1.,0.])])
    root=tmp_path/'audit'
    for scenario, name in [('genuine','positive.jpg'), ('impostor','negative.jpg'),
                            ('photo','photo.jpg'),('replay','negative_replay.PNG')]:
        folder=root/scenario/'person01'
        folder.mkdir(parents=True, exist_ok=True)
        (folder/name).touch()
    rows=read_manifest(root)
    assert len(rows)==4
    assert {r['scenario'] for r in rows}=={'genuine','impostor','photo','replay'}
    assert all(Path(r['sample_path']).is_absolute() for r in rows)
    result=attack_audit(root,db,DummyFaceEngine(),0.7,tmp_path/'audit.csv')
    assert result['total_rows']==4
    assert result['scenarios']['photo']['accepted']==1


def test_folder_only_validation_no_csv(tmp_path):
    """Calibrate from labeled validation folders without an external CSV."""
    db=EnrollmentDB(tmp_path/'people.npz')
    db.enroll('person01',[np.array([1.,0.])])
    root=tmp_path/'validation'
    for scenario, prefix in [('genuine','positive'),('impostor','negative')]:
        folder=root/scenario/'person01'
        folder.mkdir(parents=True,exist_ok=True)
        for k in [1,2]: (folder/f'{prefix}{k}.jpg').touch()
    result=calibrate_threshold(root,db,DummyFaceEngine(),tmp_path/'cal.json',target_far=0.0)
    assert result['validation_genuine']==2
    assert result['validation_impostor']==2
    assert result['observed_validation_far']==0


def test_folder_layout_requires_labels(tmp_path):
    """Require sufficient folder labels to distinguish genuine and impostor samples."""
    from FYP_End_to_End import read_manifest
    root=tmp_path/'audit'
    (root/'genuine').mkdir(parents=True)
    (root/'genuine'/'image.jpg').touch()
    with pytest.raises(ValueError,match='identity folder'):
        read_manifest(root)


def test_enroll_folder_arg_accepts_image_dataset():
    """Confirm the enrollment CLI accepts an identity-folder dataset argument."""
    from FYP_End_to_End import make_parser
    parser=make_parser()
    assert parser.parse_args(['enroll-dataset','--db','people.npz','--folder','enroll']).command=='enroll-dataset'
    assert parser.parse_args(['audit','--db','people.npz','--folder','audit']).manifest=='audit'
    assert parser.parse_args(['calibrate','--db','people.npz','--folder','validation']).manifest=='validation'


def test_eye_aspect_ratio_and_blink_detector():
    from fyp_biometric.liveness import eye_aspect_ratio, BlinkDetector
    open_eye = np.array([[0, 2], [1, 3], [2, 3], [3, 2], [2, 1], [1, 1]], dtype=np.float32)
    ear = eye_aspect_ratio(open_eye)
    assert ear > 0
    detector = BlinkDetector(ear_threshold=0.2, consecutive_frames=2)
    assert detector.update(0.1)['blink_count'] == 0
    assert detector.update(0.1)['blink_count'] == 0
    assert detector.update(0.25)['blink_count'] == 1


def test_liveness_session_isolated_and_challenge_stateful():
    from fyp_biometric.liveness import LivenessSession
    session = LivenessSession(timeout_seconds=30, movement_threshold=0.14, challenge='turn_right')
    for proxy in [0.0, 0.0, 0.0, 0.0, 0.0]:
        result = session.update(True, proxy)
    assert result['state'] in {'CHALLENGE_PENDING', 'COLLECTING_EVIDENCE'}
    result = session.update(True, 0.30)
    assert result['state'] == 'LIVENESS_PASSED'


def test_task_style_cli_commands_are_parsed():
    """Expose the requested train/evaluate task interface through the primary parser."""
    from FYP_End_to_End import make_parser
    parser = make_parser()
    assert parser.parse_args(['train', '--task', 'pad', '--data', 'datasets/pad']).task == 'pad'
    assert parser.parse_args(['evaluate', '--task', 'deepfake', '--checkpoint', 'checkpoints/deepfake.pt']).task == 'deepfake'
