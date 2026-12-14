"""Exercise registration, authenticity gating, identity lookup, and audit logging."""

import asyncio
import json
from types import SimpleNamespace

import cv2
import numpy as np

from fyp_biometric.dashboard import Settings, create_app
from fyp_biometric.registry import SQLiteEnrollmentDB


def request(app, method, path, headers=None, body=b''):
    """Issue a direct ASGI request and decode its JSON response."""
    scope = {
        'type': 'http', 'asgi': {'version': '3.0'}, 'http_version': '1.1',
        'method': method, 'scheme': 'http', 'path': path,
        'raw_path': path.encode(), 'query_string': b'',
        'headers': list((headers or {}).items()),
        'client': ('127.0.0.1', 12345), 'server': ('testserver', 80),
    }
    messages = []
    sent_body = False

    async def receive():
        """Provide the request body once, then signal that the client disconnected."""
        nonlocal sent_body
        if sent_body:
            return {'type': 'http.disconnect'}
        sent_body = True
        return {'type': 'http.request', 'body': body, 'more_body': False}

    async def send(message):
        """Collect ASGI response messages for the test assertions."""
        messages.append(message)

    asyncio.run(app(scope, receive, send))
    start = next(message for message in messages if message['type'] == 'http.response.start')
    response_body = b''.join(
        message.get('body', b'') for message in messages
        if message['type'] == 'http.response.body'
    )
    return start['status'], json.loads(response_body)


def multipart(fields, captures):
    """Encode form fields and a sequence of PNG frames into one request body."""
    boundary = b'----fyp-workflow-boundary'
    chunks = []
    for name, value in fields.items():
        chunks.extend([
            b'--' + boundary,
            b'Content-Disposition: form-data; name="' + name.encode() + b'"',
            b'',
            value.encode(),
        ])
    for index, image in enumerate(captures):
        chunks.extend([
            b'--' + boundary,
            b'Content-Disposition: form-data; name="images"; filename="frame' +
            str(index).encode() + b'.png"',
            b'Content-Type: image/png',
            b'',
            image,
        ])
    chunks.extend([b'--' + boundary + b'--', b''])
    return b'\r\n'.join(chunks), boundary


def capture_images(count=5):
    """Generate valid tiny image payloads for workflow tests."""
    ok, encoded = cv2.imencode('.png', np.zeros((8, 8, 3), dtype=np.uint8))
    assert ok
    return [encoded.tobytes() for _ in range(count)]


def make_settings(tmp_path, **overrides):
    """Build isolated local-dashboard settings for a test case."""
    values = {
        'db_path': tmp_path / 'legacy.npz',
        'threshold': 0.5,
        'use_gpu': False,
        'host': '127.0.0.1',
        'port': 8000,
        'api_key': None,
        'max_upload_bytes': 1024 * 100,
        'registry_path': tmp_path / 'registry.sqlite3',
    }
    values.update(overrides)
    return Settings(**values)


class MotionEngine:
    """Generate deterministic embeddings and varying landmarks for test captures."""

    def __init__(self):
        """Initialize the synthetic frame counter."""
        self.calls = 0

    def analyze(self, pixels):
        """Return a known embedding with a changing nose landmark."""
        self.calls += 1
        nose_x = 3.5 + self.calls * 0.5
        keypoints = np.array([
            [2.0, 3.0], [8.0, 3.0], [nose_x, 5.0],
            [3.0, 7.0], [7.0, 7.0],
        ])
        return SimpleNamespace(
            embedding=np.array([1.0, 0.0], dtype=np.float32),
            keypoints=keypoints,
            crop_bgr=np.zeros((8, 8, 3), dtype=np.uint8),
        )


class StaticDetector:
    """Stand in for a loaded attack detector with a fixed test score."""

    def __init__(self, attack_probability):
        """Store the prediction used for all sample crops."""
        self.attack_probability = attack_probability

    def predict_crop(self, crop):
        """Return the configured attack probability in the production result shape."""
        return {'attack_probability': self.attack_probability}


def test_registry_persists_templates_and_deletes_user(tmp_path):
    """Verify participant templates persist across instances and cascade on deletion."""
    path = tmp_path / 'registry.sqlite3'
    registry = SQLiteEnrollmentDB(path)
    registry.register('Example Person', 'person-001', [
        np.array([1.0, 0.0]), np.array([0.99, 0.01]),
    ])

    reopened = SQLiteEnrollmentDB(path)
    assert reopened.list_users()[0]['captures'] == 2
    assert reopened.identify(np.array([1.0, 0.0]), 0.8)['name'] == 'Example Person'
    assert reopened.delete_user('person-001')
    assert reopened.list_users() == []
    assert reopened.identify(np.array([1.0, 0.0]), 0.8)['identity'] == 'unknown'


def test_registration_route_stores_multiple_captures_and_supports_deletion(tmp_path):
    """Enroll several frames through the API and delete the stored participant."""
    settings = make_settings(tmp_path)
    engine = MotionEngine()
    app = create_app(settings, engine_factory=lambda: engine)
    body, boundary = multipart({'name': 'Example Person', 'user_id': 'person-001', 'consent': 'true'}, capture_images(3))
    status, payload = request(app, 'POST', '/api/register', {
        b'content-type': b'multipart/form-data; boundary=' + boundary,
        b'content-length': str(len(body)).encode(),
    }, body)

    assert status == 200
    assert payload['captures'] == 3
    status, users = request(app, 'GET', '/api/users')
    assert status == 200
    assert users[0]['user_id'] == 'person-001'
    assert users[0]['captures'] == 3
    status, deleted = request(app, 'DELETE', '/api/users/person-001')
    assert status == 200
    assert deleted['deleted'] is True


def test_authentication_withholds_identity_when_models_are_missing(tmp_path):
    """Keep identity lookup blocked and log an inconclusive result without models."""
    settings = make_settings(tmp_path)
    store = SQLiteEnrollmentDB(settings.registry_path)
    store.register('Example Person', 'person-001', [
        np.array([1.0, 0.0]), np.array([0.99, 0.01]),
    ])
    identify_calls = []
    original_identify = store.identify

    def identify(*args):
        """Track whether identity lookup ran before authenticity was established."""
        identify_calls.append(args)
        return original_identify(*args)

    store.identify = identify
    app = create_app(
        settings,
        engine_factory=MotionEngine,
        registry_factory=lambda: store,
    )
    body, boundary = multipart({}, capture_images(5))
    status, result = request(app, 'POST', '/api/authenticate', {
        b'content-type': b'multipart/form-data; boundary=' + boundary,
        b'content-length': str(len(body)).encode(),
    }, body)

    assert status == 200
    assert result['status'] == 'INCONCLUSIVE'
    assert result['checks']['motion_proxy']['passed'] is True
    assert result['checks']['pad']['passed'] is None
    assert result['checks']['deepfake']['passed'] is None
    assert 'identity' not in result and 'name' not in result
    assert identify_calls == []
    assert store.list_authentication_logs()[0]['decision'] == 'INCONCLUSIVE'


def test_authentication_searches_only_after_all_checks_pass(tmp_path):
    """Return a known identity only after every configured security check passes."""
    settings = make_settings(
        tmp_path,
        pad_checkpoint=tmp_path / 'pad.pt',
        deepfake_checkpoint=tmp_path / 'deepfake.pt',
    )
    store = SQLiteEnrollmentDB(settings.registry_path)
    store.register('Example Person', 'person-001', [
        np.array([1.0, 0.0]), np.array([0.99, 0.01]),
    ])
    app = create_app(
        settings,
        engine_factory=MotionEngine,
        registry_factory=lambda: store,
        detector_factory=lambda kind, checkpoint, use_gpu: StaticDetector(0.1),
    )
    body, boundary = multipart({}, capture_images(5))
    status, result = request(app, 'POST', '/api/authenticate', {
        b'content-type': b'multipart/form-data; boundary=' + boundary,
        b'content-length': str(len(body)).encode(),
    }, body)

    assert status == 200
    assert result['status'] == 'AUTHENTICATED'
    assert result['identity'] == 'person-001'
    assert result['name'] == 'Example Person'


def test_detected_attack_rejects_before_identity_lookup(tmp_path):
    """Reject detector-positive input without querying the identity registry."""
    settings = make_settings(
        tmp_path,
        pad_checkpoint=tmp_path / 'pad.pt',
        deepfake_checkpoint=tmp_path / 'deepfake.pt',
    )
    store = SQLiteEnrollmentDB(settings.registry_path)
    store.register('Example Person', 'person-001', [
        np.array([1.0, 0.0]), np.array([0.99, 0.01]),
    ])
    identify_calls = []
    original_identify = store.identify

    def identify(*args):
        """Track whether an attack-positive attempt reached the identity store."""
        identify_calls.append(args)
        return original_identify(*args)

    store.identify = identify
    app = create_app(
        settings,
        engine_factory=MotionEngine,
        registry_factory=lambda: store,
        detector_factory=lambda kind, checkpoint, use_gpu: StaticDetector(
            0.9 if kind == 'pad' else 0.1
        ),
    )
    body, boundary = multipart({}, capture_images(5))
    status, result = request(app, 'POST', '/api/authenticate', {
        b'content-type': b'multipart/form-data; boundary=' + boundary,
        b'content-length': str(len(body)).encode(),
    }, body)

    assert status == 200
    assert result['status'] == 'REJECTED'
    assert result['checks']['pad']['state'] == 'attack_detected'
    assert 'identity' not in result and 'name' not in result
    assert identify_calls == []


def test_unknown_person_is_rejected_after_authenticity_checks(tmp_path):
    """Report unknown identity after the configured authenticity checks pass."""
    settings = make_settings(
        tmp_path,
        pad_checkpoint=tmp_path / 'pad.pt',
        deepfake_checkpoint=tmp_path / 'deepfake.pt',
    )
    store = SQLiteEnrollmentDB(settings.registry_path)
    app = create_app(
        settings,
        engine_factory=MotionEngine,
        registry_factory=lambda: store,
        detector_factory=lambda kind, checkpoint, use_gpu: StaticDetector(0.1),
    )
    body, boundary = multipart({}, capture_images(5))
    status, result = request(app, 'POST', '/api/authenticate', {
        b'content-type': b'multipart/form-data; boundary=' + boundary,
        b'content-length': str(len(body)).encode(),
    }, body)

    assert status == 200
    assert result['status'] == 'REJECTED'
    assert result['reason'] == 'no_registered_users'
    assert result['identity'] == 'unknown'
    assert result['name'] == 'Unknown Person'


def test_low_quality_capture_is_logged_as_retry_required(tmp_path):
    """Log face-capture failures as retry-required instead of authenticating."""
    settings = make_settings(tmp_path)
    store = SQLiteEnrollmentDB(settings.registry_path)

    class NoFaceEngine:
        """Simulate a camera capture that contains no detectable face."""

        def analyze(self, pixels):
            """Raise the same validation error emitted for zero detected faces."""
            raise ValueError('Exactly one face required; found 0')

    app = create_app(
        settings,
        engine_factory=NoFaceEngine,
        registry_factory=lambda: store,
    )
    body, boundary = multipart({}, capture_images(5))
    status, result = request(app, 'POST', '/api/authenticate', {
        b'content-type': b'multipart/form-data; boundary=' + boundary,
        b'content-length': str(len(body)).encode(),
    }, body)

    assert status == 422
    assert result['detail'].startswith('Face capture needs retry:')
    log = store.list_authentication_logs()[0]
    assert log['decision'] == 'RETRY_REQUIRED'
    assert log['reason'] == 'face_capture_failed'


def test_registration_requires_consent(tmp_path):
    """Reject participant enrollment when consent is omitted or false."""
    settings = make_settings(tmp_path)
    app = create_app(settings, engine_factory=MotionEngine)
    body, boundary = multipart(
        {'name': 'Example Person', 'user_id': 'person-001', 'consent': 'false'},
        capture_images(3),
    )
    status, payload = request(app, 'POST', '/api/register', {
        b'content-type': b'multipart/form-data; boundary=' + boundary,
        b'content-length': str(len(body)).encode(),
    }, body)
    assert status == 400
    assert 'consent' in payload['detail'].lower()


def test_liveness_session_is_isolated_and_stoppable(tmp_path):
    """Create, query, and stop an isolated challenge-response session."""
    settings = make_settings(tmp_path)
    app = create_app(settings, engine_factory=MotionEngine)

    status, started = request(app, 'POST', '/api/session/start')
    assert status == 200
    session_id = started['session_id']

    status, current = request(app, 'GET', f'/api/session/{session_id}')
    assert status == 200
    assert current['session_id'] == session_id

    status, stopped = request(app, 'DELETE', f'/api/session/{session_id}')
    assert status == 200
    assert stopped['stopped'] is True

    status, missing = request(app, 'GET', f'/api/session/{session_id}')
    assert status == 404
