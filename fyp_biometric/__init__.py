"""Public research APIs; heavier vision and training dependencies load on demand."""

from .core import (
    EnrollmentDB, FaceEngine, FaceSample, IMAGE_EXTENSIONS, RESEARCH_REFERENCE_THRESHOLD,
    SCENARIOS, cosine_similarity, save_json, unit_vector, validate_identity_name,
    validate_threshold,
)
from .data import (
    discover_identity_dataset, image_files, read_folder_samples, read_manifest,
    resolve_manifest_image, split_person_images,
)
from .evaluation import (
    attack_audit, calibrate_threshold, select_threshold_from_validation,
    summarize_attack_rows,
)
from .recognition import predict_identity_head, run_dynamic_recognition, train_identity_head
from .detectors import BinaryDetector, build_binary_model, evaluate_binary_detector, train_binary_detector
from .liveness import capture_webcam, head_turn_proxy, layered_verification, video_motion_check
from .registry import SQLiteEnrollmentDB
from .config import ProjectConfig
from .pipeline import decide_authentication
from .risk import calculate_risk, DEFAULT_WEIGHTS
from .anomaly import IsolationForestAnomalyDetector
from .cli import doctor, main, make_parser

__version__ = '1.0.0'

__all__ = [
    'BinaryDetector', 'EnrollmentDB', 'FaceEngine', 'FaceSample', 'IMAGE_EXTENSIONS',
    'RESEARCH_REFERENCE_THRESHOLD', 'SCENARIOS', 'attack_audit', 'build_binary_model',
    'calibrate_threshold', 'capture_webcam', 'cosine_similarity', 'discover_identity_dataset',
    'doctor', 'evaluate_binary_detector', 'head_turn_proxy', 'image_files',
    'layered_verification', 'main', 'make_parser', 'predict_identity_head',
    'read_folder_samples', 'read_manifest', 'resolve_manifest_image',
    'run_dynamic_recognition', 'save_json', 'select_threshold_from_validation',
    'SQLiteEnrollmentDB', 'ProjectConfig', 'decide_authentication', 'calculate_risk',
    'DEFAULT_WEIGHTS', 'IsolationForestAnomalyDetector',
    'split_person_images', 'summarize_attack_rows', 'train_binary_detector',
    'train_identity_head', 'unit_vector', 'validate_identity_name', 'validate_threshold',
    'video_motion_check',
]
