"""Verify dashboard host controls, upload limits, and disabled bypass routes."""

import asyncio
import json

import cv2
import numpy as np
import pytest

from dashboard_app import Settings, create_app, is_loopback_host


def request(app, method, path, headers=None, body=b''):
    """Send one ASGI request directly and collect its status, headers, and body."""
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
    response_body = b''.join(message.get('body', b'') for message in messages
                             if message['type'] == 'http.response.body')
    response_headers = dict(start['headers'])
    return start['status'], response_headers, response_body


def multipart(fields, filename, content_type, file_data):
    """Build a small multipart request body for endpoint security tests."""
    boundary = b'----fyp-test-boundary'
    chunks = []
    for name, value in fields.items():
        chunks.extend([b'--' + boundary, b'Content-Disposition: form-data; name="' + name.encode() + b'"', b'', value.encode()])
    chunks.extend([
        b'--' + boundary,
        b'Content-Disposition: form-data; name="image"; filename="' + filename.encode() + b'"',
        b'Content-Type: ' + content_type.encode(), b'', file_data,
        b'--' + boundary + b'--', b'',
    ])
    return b'\r\n'.join(chunks), boundary


def make_settings(tmp_path, **overrides):
    """Create isolated dashboard settings with test-safe defaults."""
    values = {
        'db_path': tmp_path / 'enrollment.npz',
        'threshold': 0.5,
        'use_gpu': False,
        'host': '127.0.0.1',
        'port': 8000,
        'api_key': None,
        'max_upload_bytes': 1024,
    }
    values.update(overrides)
    return Settings(**values)


def test_loopback_host_detection():
    """Recognize localhost addresses while treating wildcard/private hosts as remote."""
    assert is_loopback_host('127.0.0.1')
    assert is_loopback_host('::1')
    assert is_loopback_host('localhost')
    assert not is_loopback_host('0.0.0.0')
    assert not is_loopback_host('192.168.1.20')


def test_non_loopback_requires_long_key_and_tls(tmp_path):
    """Require a strong API key and existing TLS files for remote binds."""
    settings = make_settings(tmp_path, host='0.0.0.0')
    with pytest.raises(ValueError, match='FYP_API_KEY'):
        settings.validate()

    cert = tmp_path / 'cert.pem'
    key = tmp_path / 'key.pem'
    cert.touch()
    key.touch()
    settings = make_settings(tmp_path, host='0.0.0.0', api_key='k' * 32,
                             tls_certfile=cert, tls_keyfile=key)
    settings.validate()


def test_remote_app_requires_bearer_key_for_all_routes(tmp_path):
    """Protect both API and dashboard routes and retain response security headers."""
    cert = tmp_path / 'cert.pem'
    key = tmp_path / 'key.pem'
    cert.touch()
    key.touch()
    app = create_app(make_settings(tmp_path, host='0.0.0.0', api_key='k' * 32,
                                   tls_certfile=cert, tls_keyfile=key))
    status, _, _ = request(app, 'GET', '/api/health')
    assert status == 401
    status, headers, body = request(
        app, 'GET', '/api/health', {b'authorization': ('Bearer ' + 'k' * 32).encode()})
    assert status == 200
    assert headers[b'cache-control'] == b'no-store'
    assert json.loads(body)['status'] == 'ok'
    status, _, _ = request(
        app, 'GET', '/', {b'authorization': ('Bearer ' + 'k' * 32).encode()})
    assert status == 200


def test_upload_content_length_is_limited_before_auth(tmp_path):
    """Reject oversized requests from Content-Length before route processing."""
    app = create_app(make_settings(tmp_path, max_upload_bytes=8))
    status, _, body = request(app, 'POST', '/api/identify',
                              {b'content-length': b'32'}, b'x' * 32)
    assert status == 413
    assert json.loads(body)['detail'] == 'Request body too large'


def test_chunked_request_body_is_limited(tmp_path):
    """Enforce the byte limit even when request size arrives without Content-Length."""
    app = create_app(make_settings(tmp_path, max_upload_bytes=8))
    payload, boundary = multipart({}, 'face.png', 'image/png', b'x' * 32)
    status, _, response_body = request(app, 'POST', '/api/identify',
                                       {b'content-type': b'multipart/form-data; boundary=' + boundary}, payload)
    assert status == 413
    assert json.loads(response_body)['detail'] == 'Request body too large'


def test_single_frame_identity_api_is_disabled(tmp_path):
    """Prevent the legacy one-frame verification route from bypassing live checks."""
    app = create_app(make_settings(tmp_path))
    ok, encoded = cv2.imencode('.png', np.zeros((8, 8, 3), dtype=np.uint8))
    assert ok
    body, boundary = multipart({'person': 'volunteer01'}, 'face.png', 'image/png', encoded.tobytes())
    status, _, response_body = request(app, 'POST', '/api/verify', {
        b'content-type': b'multipart/form-data; boundary=' + boundary,
        b'content-length': str(len(body)).encode(),
    }, body)
    assert status == 409
    assert 'use /api/authenticate' in json.loads(response_body)['detail']


def test_layered_single_frame_route_cannot_bypass_authenticity_checks(tmp_path):
    """Keep the former single-frame layered route disabled as well."""
    app = create_app(make_settings(tmp_path))
    ok, encoded = cv2.imencode('.png', np.zeros((8, 8, 3), dtype=np.uint8))
    assert ok
    body, boundary = multipart({'person': 'volunteer01'}, 'face.png', 'image/png', encoded.tobytes())
    status, _, response_body = request(app, 'POST', '/api/layered', {
        b'content-type': b'multipart/form-data; boundary=' + boundary,
        b'content-length': str(len(body)).encode(),
    }, body)
    assert status == 409
    assert 'use /api/authenticate' in json.loads(response_body)['detail']