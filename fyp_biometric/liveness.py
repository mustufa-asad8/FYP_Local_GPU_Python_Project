"""Webcam motion cues and layered research-only verification."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np
from .core import FaceEngine, EnrollmentDB
from .detectors import BinaryDetector

def capture_webcam(out: str | Path, seconds: float=0, camera_index: int=0) -> str:
    """Capture one image or a timed video and always release camera resources."""
    import cv2
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True)
    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError('Could not access webcam; check camera permissions')
    is_video = out.suffix.lower() in {'.mp4', '.avi'}
    writer = None
    saved_frames = 0
    start = cv2.getTickCount()/cv2.getTickFrequency()
    try:
        while True:
            success, frame = camera.read()
            if not success: raise RuntimeError('Webcam frame read failed')
            if is_video and writer is None:
                fourcc = cv2.VideoWriter_fourcc(*('mp4v' if out.suffix.lower()=='.mp4' else 'MJPG'))
                fps=15.0; h,w=frame.shape[:2]
                writer=cv2.VideoWriter(str(out),fourcc,fps,(w,h))
                if not writer.isOpened(): raise RuntimeError('Cannot initialize video writer')
            if writer is not None:
                writer.write(frame)
                saved_frames += 1
            cv2.imshow('Authorized FYP Webcam Demo - press SPACE to capture, ESC to stop',frame)
            key = cv2.waitKey(1) & 0xff
            if key == 27: break
            if key == 32 and not is_video:
                if not cv2.imwrite(str(out), frame):
                    raise OSError(f'Could not save webcam capture: {out}')
                saved_frames += 1
                break
            if is_video and seconds > 0 and cv2.getTickCount()/cv2.getTickFrequency()-start >= seconds:
                break
        if saved_frames == 0 or not out.is_file() or out.stat().st_size == 0:
            raise RuntimeError(f'No webcam capture was saved to {out}')
        return str(out)
    finally:
        camera.release()
        if writer is not None: writer.release()
        cv2.destroyAllWindows()


def head_turn_proxy(kps: np.ndarray) -> float:
    """Simple 5-keypoint motion proxy; NOT 3D yaw or proof of a live person."""
    landmarks = np.asarray(kps, dtype=float)
    if (landmarks.ndim != 2 or landmarks.shape[0] < 3 or landmarks.shape[1] < 2
            or not np.isfinite(landmarks[:, :2]).all()):
        raise ValueError('Invalid face landmarks')
    eyes = landmarks[:2, :2]
    nose = landmarks[2, :2]
    dist = float(np.linalg.norm(eyes[1]-eyes[0]))
    if dist < 1: raise ValueError('Unstable eye landmarks')
    return float((nose[0] - (eyes[0,0]+eyes[1,0])/2)/dist)


def eye_aspect_ratio(points: np.ndarray) -> float:
    """Calculate EAR from six ordered eye landmarks: 2 outer/inner + 4 vertical."""
    eye = np.asarray(points, dtype=np.float32)
    if eye.shape != (6, 2) or not np.isfinite(eye).all():
        raise ValueError('Eye landmarks must contain 6 finite 2-D points')
    vertical_a = float(np.linalg.norm(eye[1] - eye[5]))
    vertical_b = float(np.linalg.norm(eye[2] - eye[4]))
    horizontal = float(np.linalg.norm(eye[0] - eye[3]))
    if horizontal < 1e-6:
        raise ValueError('Eye landmark width is too small')
    return (vertical_a + vertical_b) / (2.0 * horizontal)


class BlinkDetector:
    """Temporal blink counter using configurable EAR thresholds."""

    def __init__(self, ear_threshold: float = 0.20, consecutive_frames: int = 2):
        if not 0 < ear_threshold < 1:
            raise ValueError('EAR threshold must be between 0 and 1')
        if consecutive_frames < 1:
            raise ValueError('consecutive_frames must be positive')
        self.ear_threshold = ear_threshold
        self.consecutive_frames = consecutive_frames
        self.closed_frames = 0
        self.blinks = 0

    def update(self, ear: float) -> dict:
        if not np.isfinite(ear):
            raise ValueError('EAR must be finite')
        if ear < self.ear_threshold:
            self.closed_frames += 1
        elif self.closed_frames >= self.consecutive_frames:
            self.blinks += 1
            self.closed_frames = 0
        else:
            self.closed_frames = 0
        return {'blink_count': self.blinks, 'closed_frames': self.closed_frames,
                'ear': round(float(ear), 5)}


class LivenessSession:
    """Isolated challenge-response state machine using temporal head-keypoint evidence."""

    def __init__(self, timeout_seconds: float = 15.0,
                 movement_threshold: float = 0.14, challenge: str | None = None):
        if timeout_seconds <= 0:
            raise ValueError('timeout_seconds must be positive')
        if challenge not in (None, 'turn_left', 'turn_right'):
            raise ValueError('challenge must be turn_left, turn_right, or None')
        import secrets
        import time
        self.session_id = secrets.token_hex(12)
        self.timeout_seconds = timeout_seconds
        self.movement_threshold = movement_threshold
        self.challenge = challenge or ('turn_left' if secrets.randbelow(2) == 0 else 'turn_right')
        self.state = 'WAITING_FOR_FACE'
        self.proxy_history: list[float] = []
        self.frames_seen = 0
        self.started_at = float(time.monotonic())

    def update(self, face_present: bool, proxy: float | None = None) -> dict:
        import time
        now = float(time.monotonic())
        self.frames_seen += 1
        if now - self.started_at >= self.timeout_seconds:
            self.state = 'INSUFFICIENT_EVIDENCE'
            return self.result()
        if not face_present:
            self.state = 'WAITING_FOR_FACE'
            return self.result()
        if proxy is None:
            self.state = 'COLLECTING_EVIDENCE'
            return self.result()

        value = float(proxy)
        if not np.isfinite(value):
            raise ValueError('Head movement proxy must be finite')
        self.proxy_history.append(value)
        if len(self.proxy_history) < 5:
            self.state = 'CHALLENGE_PENDING'
            return self.result()

        baseline = float(np.mean(self.proxy_history[:2]))
        recent_left = float(np.min(self.proxy_history[-3:]))
        recent_right = float(np.max(self.proxy_history[-3:]))
        left_delta = recent_left - baseline
        right_delta = recent_right - baseline
        if self.challenge == 'turn_left' and left_delta <= -self.movement_threshold:
            self.state = 'LIVENESS_PASSED'
        elif self.challenge == 'turn_right' and right_delta >= self.movement_threshold:
            self.state = 'LIVENESS_PASSED'
        elif len(self.proxy_history) >= 12:
            self.state = 'INSUFFICIENT_EVIDENCE'
        else:
            self.state = 'COLLECTING_EVIDENCE'
        return self.result()

    def result(self) -> dict:
        return {
            'session_id': self.session_id,
            'state': self.state,
            'challenge': self.challenge,
            'frames_seen': self.frames_seen,
            'movement_range': round(float(np.ptp(self.proxy_history)), 5) if self.proxy_history else 0.0,
            'note': 'Temporal head-challenge evidence only; not certified liveness and replay may pass.',
        }


def video_motion_check(video_path: str | Path, engine: FaceEngine, every_n: int=5,
                       min_proxy_range: float=0.14) -> dict:
    """Measure head-keypoint movement across sampled video frames."""
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened(): raise FileNotFoundError(f'Cannot open video: {video_path}')
    movement = []
    count=0; skipped=0
    try:
        while True:
            ok, frame = cap.read()
            if not ok: break
            count += 1
            if count % max(1,every_n): continue
            try:
                face = engine.analyze(frame)
                if face.keypoints is None: continue
                movement.append(head_turn_proxy(face.keypoints))
            except (ValueError, IndexError):
                skipped+=1
    finally: cap.release()
    measured = float(np.ptp(movement)) if movement else 0
    enough = len(movement)>=5
    result = {'frames_read':count, 'valid_landmark_frames':len(movement),'skipped_frames':skipped,
              'motion_proxy_range':round(measured,5), 'minimum_range':min_proxy_range,
              'challenge_observed':bool(enough and measured>=min_proxy_range),
              'security_note':'Weak head-movement cue only. Pre-recorded video can pass; '
                              'not a certified liveness/anti-spoofing result.'}
    return result


def layered_verification(engine: FaceEngine, db: EnrollmentDB, person: str, image_path: str | Path,
                         threshold: float, pad_checkpoint: str | None = None,
                         deepfake_checkpoint: str | None = None, motion_video: str | None = None,
                         detector_threshold: float=0.5) -> dict:
    """Combine identity, optional PAD/deepfake, and video-motion checks."""
    face = engine.analyze_file(image_path)
    identity = db.verify(person, face.embedding, threshold)
    checks: dict[str, Any] = {'recognition':identity, 'pad':None,'deepfake':None, 'motion':None}
    if pad_checkpoint:
        result=BinaryDetector(pad_checkpoint).predict_crop(face.crop_bgr)
        checks['pad']={**result,'passed':result['attack_probability']<detector_threshold}
    if deepfake_checkpoint:
        result=BinaryDetector(deepfake_checkpoint).predict_crop(face.crop_bgr)
        checks['deepfake']={**result,'passed':result['attack_probability']<detector_threshold}
    if motion_video:
        result=video_motion_check(motion_video,engine)
        checks['motion']={**result,'passed':result['challenge_observed']}
    if not identity['accepted'] or any(x is not None and not x['passed'] for k,x in checks.items() if k!='recognition'):
        status='REJECTED'
    elif any(checks[name] is None for name in ('pad','deepfake','motion')):
        status='INCONCLUSIVE'
    else:
        status='PASSED_TEST_POLICY'
    return {'status':status, 'checks':checks,
            'disclaimer':'Research-only demo. Classifier probabilities are not calibrated security risk scores.'}
