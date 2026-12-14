"""Command-line parser and dispatch for the research pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from .core import FaceEngine, EnrollmentDB, RESEARCH_REFERENCE_THRESHOLD, save_json
from .data import image_files
from .evaluation import attack_audit, calibrate_threshold
from .recognition import predict_identity_head, run_dynamic_recognition, train_identity_head
from .detectors import train_binary_detector, evaluate_binary_detector
from .liveness import capture_webcam, video_motion_check, layered_verification

def doctor() -> dict:
    """Report environment, GPU, webcam, datasets, database, and checkpoint state."""
    import importlib.util
    import json
    import sqlite3
    import sys

    packages = ['cv2', 'numpy', 'insightface', 'onnxruntime', 'torch', 'torchvision', 'fastapi']
    report = {
        'python': sys.version.split()[0],
        'platform': sys.platform,
        'packages_installed': {name: importlib.util.find_spec(name) is not None for name in packages},
        'model_weights_bundled': False,
        'note': 'First model initialization may download buffalo_l; datasets/checkpoints are not bundled.',
    }

    if report['packages_installed']['onnxruntime']:
        import onnxruntime as ort
        report['onnxruntime_version'] = ort.__version__
        report['onnx_providers'] = ort.get_available_providers()

    if report['packages_installed']['torch']:
        torch = importlib.import_module('torch')
        report['torch_version'] = torch.__version__
        report['torch_cuda_available'] = bool(torch.cuda.is_available())
        report['torch_cuda_version'] = torch.version.cuda
        if torch.cuda.is_available():
            report['gpu_name'] = torch.cuda.get_device_name(0)
            report['gpu_memory_bytes'] = torch.cuda.get_device_properties(0).total_memory
    else:
        report['torch_cuda_available'] = False

    report['onnx_gpu_providers'] = [
        provider for provider in report.get('onnx_providers', [])
        if provider in {'CUDAExecutionProvider', 'DmlExecutionProvider'}
    ]
    report['gpu_available'] = bool(
        report.get('torch_cuda_available') or report['onnx_gpu_providers']
    )

    if report['packages_installed']['cv2']:
        import cv2
        camera = cv2.VideoCapture(0)
        report['webcam_available'] = bool(camera.isOpened())
        camera.release()

    report['dataset_inventory'] = {}
    for name in ('train', 'casia_webface', 'pad', 'deepfake', 'attack_audit'):
        path = Path('datasets') / name
        report['dataset_inventory'][name] = {
            'exists': path.is_dir(),
            'image_count': sum(1 for p in path.rglob('*') if p.is_file() and
                               p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.webp'})
            if path.is_dir() else 0,
        }

    db_path = Path('outputs/biometric.sqlite3')
    report['database_status'] = {
        'configured_path': str(db_path),
        'exists': db_path.is_file(),
        'usable': False,
    }
    if db_path.is_file():
        try:
            with sqlite3.connect(db_path) as connection:
                connection.execute('SELECT 1').fetchone()
            report['database_status']['usable'] = True
        except sqlite3.Error as exc:
            report['database_status']['error'] = str(exc)

    checkpoint_path = Path('checkpoints')
    checkpoints = sorted(str(p) for p in checkpoint_path.rglob('*') if p.is_file() and p.suffix != '.gitkeep')
    report['checkpoint_availability'] = {
        'pad': any(p.endswith('.pt') and 'pad' in Path(p).name.lower() for p in checkpoints),
        'deepfake': any(p.endswith('.pt') and 'deepfake' in Path(p).name.lower() for p in checkpoints),
        'recognition': any(p.endswith(('.npz', '.pt')) for p in checkpoints),
        'checkpoint_files': checkpoints,
    }

    print(json.dumps(report, indent=2))
    return report


def make_parser():
    """Define the supported setup, enrollment, inference, and evaluation commands."""
    """Build the main research CLI parser without initializing vision models."""
    p = argparse.ArgumentParser(description='FYP Face Recognition & Controlled Attack Audit')
    # Keep argument parsing separate from model construction so --help is fast.
    sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('doctor')
    capture=sub.add_parser('capture')
    capture.add_argument('--out',required=True);capture.add_argument('--seconds',type=float,default=0)
    capture.add_argument('--camera-index',type=int,default=0)
    enroll=sub.add_parser('enroll');enroll.add_argument('--db',required=True)
    enroll.add_argument('--person',required=True)
    enroll_source=enroll.add_mutually_exclusive_group(required=True)
    enroll_source.add_argument('--images',nargs='+')
    enroll_source.add_argument('--folder',help='Folder containing one person\'s images')
    enroll_dataset=sub.add_parser('enroll-dataset',help='Enroll all identities under folder/<identity>/*.jpg')
    enroll_dataset.add_argument('--db',required=True);enroll_dataset.add_argument('--folder',required=True)
    dynamic=sub.add_parser('run-dynamic',help='Auto-scan ROOT/<person>/*.jpg, split, enroll, calibrate, test; no CSV')
    dynamic.add_argument('--dataset',required=True,help='Root with any number of person folders/images')
    dynamic.add_argument('--out',required=True,help='New output directory for this dataset run')
    dynamic.add_argument('--seed',type=int,default=42)
    dynamic.add_argument('--val-fraction',type=float,default=0.2)
    dynamic.add_argument('--test-fraction',type=float,default=0.2)
    dynamic.add_argument('--target-far',type=float,default=0.01)
    dynamic.add_argument('--overwrite',action='store_true')
    trhead=sub.add_parser('train-head',help='Train a dynamic number-of-identities classifier on image folders')
    trhead.add_argument('--dataset',required=True)
    trhead.add_argument('--checkpoint',required=True)
    trhead.add_argument('--overwrite',action='store_true')
    prhead=sub.add_parser('predict-head',help='Predict enrolled class with optional trained classifier head')
    prhead.add_argument('--checkpoint',required=True)
    prhead.add_argument('--image',required=True)
    verify=sub.add_parser('verify');verify.add_argument('--db',required=True)
    verify.add_argument('--person',required=True);verify.add_argument('--image',required=True)
    identify=sub.add_parser('identify');identify.add_argument('--db',required=True)
    identify.add_argument('--image',required=True)
    audit=sub.add_parser('audit');audit.add_argument('--db',required=True)
    audit_source=audit.add_mutually_exclusive_group(required=True)
    audit_source.add_argument('--manifest');audit_source.add_argument('--folder',dest='manifest',help='Scenario/person image folders (no CSV)')
    audit.add_argument('--out',default='outputs/audit.csv')
    cal=sub.add_parser('calibrate');cal.add_argument('--db',required=True)
    cal_source=cal.add_mutually_exclusive_group(required=True)
    cal_source.add_argument('--manifest');cal_source.add_argument('--folder',dest='manifest',help='Validation genuine/impostor image folders (no CSV)')
    cal.add_argument('--out',default='outputs/calibration.json')
    cal.add_argument('--target-far',type=float,default=0.01)
    motion=sub.add_parser('motion');motion.add_argument('--video',required=True)
    train=sub.add_parser('train-detector');train.add_argument('--kind',choices=['pad','deepfake'],required=True)
    train.add_argument('--data',required=True);train.add_argument('--checkpoint',required=True)
    train.add_argument('--epochs',type=int,default=3);train.add_argument('--batch-size',type=int,default=8)
    test=sub.add_parser('test-detector');test.add_argument('--checkpoint',required=True)
    test.add_argument('--data',required=True);test.add_argument('--out',required=True)
    layered=sub.add_parser('layered-verify');layered.add_argument('--db',required=True)
    layered.add_argument('--person',required=True);layered.add_argument('--image',required=True)
    layered.add_argument('--pad-checkpoint');layered.add_argument('--deepfake-checkpoint')
    layered.add_argument('--motion-video')
    prepare = sub.add_parser('prepare-data')
    prepare.add_argument('--task', choices=['recognition', 'pad', 'deepfake'], required=True)
    prepare.add_argument('--dataset', default=None)
    prepare.add_argument('--out', default='outputs/prepared_data')
    report = sub.add_parser('report')
    report.add_argument('--out', default='outputs/reports')

    train_task = sub.add_parser('train')
    train_task.add_argument('--task', choices=['recognition', 'pad', 'deepfake', 'anomaly'], required=True)
    train_task.add_argument('--dataset', '--data', dest='data', default=None)
    train_task.add_argument('--checkpoint', default=None)
    train_task.add_argument('--epochs', type=int, default=3)
    train_task.add_argument('--batch-size', type=int, default=8)
    train_task.add_argument('--gpu', action='store_true')
    train_task.add_argument('--overwrite', action='store_true')
    train_task.add_argument('--out', default='outputs/training')

    evaluate_task = sub.add_parser('evaluate')
    evaluate_task.add_argument('--task', choices=['recognition', 'pad', 'deepfake', 'authentication'], required=True)
    evaluate_task.add_argument('--dataset', '--data', dest='data', default=None)
    evaluate_task.add_argument('--checkpoint', default=None)
    evaluate_task.add_argument('--db', default=None)
    evaluate_task.add_argument('--out', default='outputs/evaluation')
    evaluate_task.add_argument('--gpu', action='store_true')
    for command in (enroll,enroll_dataset,verify,identify,audit,cal,motion,layered,dynamic,trhead,prhead):
        command.add_argument('--gpu',action='store_true', help='Use ONNX CUDA (not Intel UHD)')
    for command in (verify,identify,audit,layered):
        command.add_argument('--threshold',type=float,default=RESEARCH_REFERENCE_THRESHOLD)
    return p


def main(argv: list[str] | None = None):
    """Dispatch one requested pipeline command and emit its JSON result."""
    a=make_parser().parse_args(argv)
    # Commands that only need setup, capture, or detector training do not build FaceEngine.
    if a.command=='doctor': doctor(); return
    if a.command=='prepare-data':
        from .data import discover_identity_dataset
        root = Path(a.dataset or ('datasets/train' if a.task == 'recognition' else f'datasets/{a.task}'))
        if not root.is_dir():
            raise FileNotFoundError(f'Dataset directory does not exist: {root}')
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        if a.task == 'recognition':
            inventory = discover_identity_dataset(root)
            evidence = {
                'task': 'recognition',
                'dataset': str(root.resolve()),
                'identity_count': len(inventory),
                'image_count': sum(len(paths) for paths in inventory.values()),
                'session_disjoint_split': False,
                'images_per_identity': {identity: len(paths) for identity, paths in inventory.items()},
            }
        else:
            image_count = sum(1 for path in root.rglob('*') if path.is_file() and
                              path.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.webp'})
            evidence = {
                'task': a.task,
                'dataset': str(root.resolve()),
                'image_count': image_count,
                'trainable': image_count > 0,
                'note': 'Real labeled data and subject/video-disjoint partitions are required.',
            }
        report_path = out / f'{a.task}_inventory.json'
        from .core import save_json
        save_json(report_path, evidence)
        print(json.dumps({'inventory': str(report_path), **evidence}, indent=2))
        return
    if a.command=='report':
        from .reporting import generate_system_report
        print(json.dumps(generate_system_report(a.out), indent=2))
        return
    if a.command=='capture':
        print(capture_webcam(a.out,a.seconds,a.camera_index));return
    if a.command=='train-detector':
        print(json.dumps(train_binary_detector(a.kind,a.data,a.checkpoint,a.epochs,a.batch_size),indent=2));return
    if a.command=='test-detector':
        print(json.dumps(evaluate_binary_detector(a.checkpoint,a.data,a.out),indent=2));return
    if a.command=='train':
        if a.task == 'recognition':
            dataset = Path(a.data or 'datasets/train')
            if not dataset.is_dir():
                raise FileNotFoundError(f'Recognition dataset directory missing: {dataset}')
            out = Path(a.out) / 'recognition'
            engine = FaceEngine(use_gpu=a.gpu)
            result = run_dynamic_recognition(dataset, out, engine, target_far=0.01, overwrite=a.overwrite)
            print(json.dumps(result, indent=2)); return
        if a.task in ('pad', 'deepfake'):
            dataset = Path(a.data or f'datasets/{a.task}')
            checkpoint = Path(a.checkpoint or f'checkpoints/{a.task}.pt')
            if not dataset.is_dir():
                raise FileNotFoundError(f'{a.task.upper()} dataset directory missing: {dataset}')
            if not (dataset/'train').is_dir() or not (dataset/'val').is_dir():
                raise ValueError(f'{a.task.upper()} requires train/ and val/ labeled directories')
            result = train_binary_detector(a.task, dataset, checkpoint, a.epochs, a.batch_size)
            print(json.dumps(result, indent=2)); return
        raise NotImplementedError('Anomaly training requires genuine feature data and a held-out anomaly protocol')
    if a.command=='evaluate':
        if a.task in ('pad', 'deepfake'):
            data = Path(a.data or f'datasets/{a.task}')
            checkpoint = Path(a.checkpoint or f'checkpoints/{a.task}.pt')
            if not checkpoint.is_file():
                raise FileNotFoundError(f'{a.task.upper()} checkpoint missing: {checkpoint}')
            if not (data/'test').is_dir():
                raise FileNotFoundError(f'{a.task.upper()} test directory missing: {data / "test"}')
            out = Path(a.out) / f'{a.task}_test.json'
            result = evaluate_binary_detector(checkpoint, data/'test', out)
            print(json.dumps(result, indent=2)); return
        if a.task == 'recognition':
            if not a.data:
                raise ValueError('Recognition evaluation requires --data ROOT/<person>/*.jpg')
            dataset = Path(a.data)
            out = Path(a.out)
            engine = FaceEngine(use_gpu=a.gpu)
            result = run_dynamic_recognition(dataset, out, engine, overwrite=True)
            print(json.dumps(result, indent=2)); return
        raise NotImplementedError('End-to-end authentication evaluation requires recorded real scenarios')
    engine=FaceEngine(use_gpu=a.gpu)
    # Recognition commands share one initialized face model for the full invocation.
    if a.command=='train-head':
        print(json.dumps(train_identity_head(a.dataset,a.checkpoint,engine,a.overwrite),indent=2));return
    if a.command=='predict-head':
        print(json.dumps(predict_identity_head(a.checkpoint,engine.analyze_file(a.image).embedding),indent=2));return
    if a.command=='run-dynamic':
        result=run_dynamic_recognition(a.dataset,a.out,engine,a.seed,a.val_fraction,
                                       a.test_fraction,a.target_far,a.overwrite)
        print(json.dumps(result,indent=2));return
    if a.command=='motion':
        print(json.dumps(video_motion_check(a.video,engine),indent=2));return
    db=EnrollmentDB(a.db)
    if a.command=='enroll':
        sample_paths=image_files(a.folder) if a.folder else [Path(v) for v in a.images]
        if not sample_paths:
            raise ValueError('No images found to enroll')
        db.enroll(a.person,[engine.analyze_file(path).embedding for path in sample_paths])
        print(json.dumps({'enrolled':a.person,'templates_added':len(sample_paths),'database':a.db},indent=2));return
    if a.command=='enroll-dataset':
        root=Path(a.folder)
        if not root.is_dir(): raise NotADirectoryError(f'Enrollment root does not exist: {root}')
        enrolled=[];skipped=[]
        for person_dir in sorted(root.iterdir()):
            if not person_dir.is_dir(): continue
            identity=person_dir.name
            if identity in db.entries:
                skipped.append({'identity':identity,'reason':'already_enrolled'}); continue
            sample_paths=image_files(person_dir)
            if not sample_paths:
                skipped.append({'identity':identity,'reason':'no_images'}); continue
            db.enroll(identity,[engine.analyze_file(path).embedding for path in sample_paths])
            enrolled.append({'identity':identity,'images':len(sample_paths)})
        if not enrolled and not skipped:
            raise ValueError('No person subfolders found: expected ROOT/person01/*.jpg')
        print(json.dumps({'enrolled':enrolled,'skipped':skipped,'database':a.db},indent=2));return
    if a.command=='verify':
        result=db.verify(a.person,engine.analyze_file(a.image).embedding,a.threshold)
    elif a.command=='identify':
        result=db.identify(engine.analyze_file(a.image).embedding,a.threshold)
    elif a.command=='audit':
        result=attack_audit(a.manifest,db,engine,a.threshold,a.out)
    elif a.command=='calibrate':
        result=calibrate_threshold(a.manifest,db,engine,a.out,a.target_far)
    elif a.command=='layered-verify':
        result=layered_verification(engine,db,a.person,a.image,a.threshold,
                                    a.pad_checkpoint,a.deepfake_checkpoint,a.motion_video)
    print(json.dumps(result,indent=2))


if __name__ == '__main__' and 'ipykernel' not in sys.modules:
    main()
