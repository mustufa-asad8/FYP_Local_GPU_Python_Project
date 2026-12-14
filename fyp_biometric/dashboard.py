"""Local/team FastAPI interface for controlled research evaluation."""

from __future__ import annotations

import argparse
import ipaddress
import os
import secrets
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse

from .core import FaceEngine
from .detectors import BinaryDetector
from .liveness import head_turn_proxy, LivenessSession
from .pipeline import decide_authentication
from .risk import calculate_risk
from .registry import SQLiteEnrollmentDB


def is_loopback_host(host: str) -> bool:
    """Identify loopback names and IP addresses for safe local-only defaults."""
    if host.lower() == 'localhost':
        return True
    try:
        return ipaddress.ip_address(host.strip('[]')).is_loopback
    except ValueError:
        return False


@dataclass(frozen=True)
class Settings:
    """Validated runtime configuration for dashboard, storage, and model resources."""

    db_path: Path
    threshold: float
    use_gpu: bool
    host: str
    port: int
    api_key: str | None
    max_upload_bytes: int
    tls_certfile: Path | None = None
    tls_keyfile: Path | None = None
    registry_path: Path | None = None
    pad_checkpoint: Path | None = None
    deepfake_checkpoint: Path | None = None
    detector_threshold: float = 0.5

    @classmethod
    def from_env(cls) -> Settings:
        """Build settings from documented FYP_* environment variables."""
        cert = os.getenv('FYP_TLS_CERTFILE')
        keyfile = os.getenv('FYP_TLS_KEYFILE')
        return cls(
            db_path=Path(os.getenv('FYP_DB', 'outputs/enrollment.npz')),
            threshold=float(os.getenv('FYP_THRESHOLD', '0.431831')),
            use_gpu=os.getenv('FYP_USE_GPU', '').lower() in {'1', 'true', 'yes'},
            host=os.getenv('FYP_HOST', '127.0.0.1'),
            port=int(os.getenv('FYP_PORT', '8000')),
            api_key=os.getenv('FYP_API_KEY') or None,
            max_upload_bytes=int(os.getenv('FYP_MAX_UPLOAD_BYTES', str(10 * 1024 * 1024))),
            tls_certfile=Path(cert) if cert else None,
            tls_keyfile=Path(keyfile) if keyfile else None,
            registry_path=Path(os.getenv('FYP_REGISTRY_DB', 'outputs/biometric.sqlite3')),
            pad_checkpoint=Path(os.environ['FYP_PAD_CHECKPOINT'])
            if os.getenv('FYP_PAD_CHECKPOINT') else None,
            deepfake_checkpoint=Path(os.environ['FYP_DEEPFAKE_CHECKPOINT'])
            if os.getenv('FYP_DEEPFAKE_CHECKPOINT') else None,
            detector_threshold=float(os.getenv('FYP_DETECTOR_THRESHOLD', '0.5')),
        )

    def validate(self) -> None:
        """Validate thresholds, upload limits, TLS, and non-loopback safeguards."""
        if not -1 <= self.threshold <= 1:
            raise ValueError('FYP_THRESHOLD must be between -1 and 1')
        if not 1 <= self.port <= 65535:
            raise ValueError('FYP_PORT must be between 1 and 65535')
        if self.max_upload_bytes < 1:
            raise ValueError('FYP_MAX_UPLOAD_BYTES must be positive')
        if not 0 < self.detector_threshold < 1:
            raise ValueError('Detector threshold must be between 0 and 1')
        if (self.tls_certfile is None) != (self.tls_keyfile is None):
            raise ValueError('Both FYP_TLS_CERTFILE and FYP_TLS_KEYFILE must be set together')
        if self.tls_certfile and (not self.tls_certfile.is_file() or not self.tls_keyfile.is_file()):
            raise ValueError('Configured TLS certificate and key must be existing files')
        if not is_loopback_host(self.host):
            if not self.api_key or len(self.api_key.encode('utf-8')) < 32:
                raise ValueError('Non-loopback binds require FYP_API_KEY with at least 32 bytes')
            if self.tls_certfile is None:
                raise ValueError('Non-loopback binds require TLS via FYP_TLS_CERTFILE and FYP_TLS_KEYFILE')


class SecurityMiddleware:
    """Apply host-configured bearer authentication, body limits, and response headers."""
    def __init__(self, app, settings: Settings):
        """Keep the wrapped ASGI application and determine whether auth is mandatory."""
        self.app = app
        self.settings = settings
        self.auth_required = not is_loopback_host(settings.host) or settings.api_key is not None

    async def __call__(self, scope, receive, send):
        """Enforce request limits/authentication and add defensive response headers."""
        if scope['type'] != 'http':
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get('headers', []))
        content_length = headers.get(b'content-length')
        if content_length:
            try:
                declared_length = int(content_length)
                if declared_length < 0:
                    await self._reject(send, 400, 'Invalid Content-Length')
                    return
                if declared_length > self.settings.max_upload_bytes:
                    await self._reject(send, 413, 'Request body too large')
                    return
            except ValueError:
                await self._reject(send, 400, 'Invalid Content-Length')
                return

        if self.auth_required:
            authorization = headers.get(b'authorization', b'').decode('latin-1')
            scheme, _, supplied_key = authorization.partition(' ')
            if (scheme.lower() != 'bearer' or not self.settings.api_key
                    or not secrets.compare_digest(supplied_key, self.settings.api_key)):
                await self._reject(send, 401, 'Authentication required', [(b'www-authenticate', b'Bearer')])
                return

        buffered_messages = []
        buffered_route = scope['path'] in {
                '/api/verify', '/api/identify', '/api/layered',
                '/api/register', '/api/authenticate',
            } or (scope['path'].startswith('/api/session/') and scope['path'].endswith('/frame'))
        if scope['method'] == 'POST' and buffered_route:
            received = 0
            while True:
                message = await receive()
                if message['type'] == 'http.disconnect':
                    return
                received += len(message.get('body', b''))
                if received > self.settings.max_upload_bytes:
                    await self._reject(send, 413, 'Request body too large')
                    return
                buffered_messages.append(message)
                if not message.get('more_body', False):
                    break

        replay_index = 0

        async def replay_receive():
            """Replay the bounded multipart body already buffered by this middleware."""
            nonlocal replay_index
            if replay_index < len(buffered_messages):
                message = buffered_messages[replay_index]
                replay_index += 1
                return message
            return await receive()

        async def secure_send(message):
            """Attach browser and cache security headers before sending responses."""
            if message['type'] == 'http.response.start':
                response_headers = list(message.get('headers', []))
                response_headers.extend([
                    (b'cache-control', b'no-store'),
                    (b'x-content-type-options', b'nosniff'),
                    (b'referrer-policy', b'no-referrer'),
                    (b'content-security-policy', b"default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; img-src 'self' data:; form-action 'self'; frame-ancestors 'none'"),
                ])
                if self.settings.tls_certfile:
                    response_headers.append((b'strict-transport-security', b'max-age=31536000'))
                message['headers'] = response_headers
            await send(message)

        await self.app(scope, replay_receive, secure_send)

    @staticmethod
    async def _reject(send, status: int, detail: str, extra_headers=None):
        """Send a compact JSON error with the same baseline security headers."""
        body = JSONResponse({'detail': detail}, status_code=status)
        response_headers = list(body.raw_headers)
        response_headers.extend(extra_headers or [])
        response_headers.extend([
            (b'cache-control', b'no-store'),
            (b'x-content-type-options', b'nosniff'),
            (b'referrer-policy', b'no-referrer'),
        ])
        await send({'type': 'http.response.start', 'status': status, 'headers': response_headers})
        await send({'type': 'http.response.body', 'body': body.body})


INDEX_HTML = '''<!-- Accessible local dashboard UI for enrollment and security-gated authentication. -->
<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AI Biometric Security Framework</title>
<style>
/* Shared layout keeps the research dashboard usable on desktop and small screens. */
:root{font:16px system-ui,sans-serif;color:#172222;background:#f4f6f2}
body{max-width:1000px;margin:2rem auto;padding:0 1rem}
header,section{background:white;border:1px solid #d5ded8;border-radius:8px;padding:1.25rem;margin-bottom:1rem}
h1{font-size:1.6rem;margin:.2rem 0}h2{font-size:1.15rem}
nav{display:flex;gap:.5rem;flex-wrap:wrap;margin:1rem 0}
label{display:block;margin:.75rem 0 .3rem;font-weight:600}
input,button{font:inherit;padding:.55rem;border:1px solid #87978f;border-radius:4px}
input{max-width:100%}button{background:#195c50;color:white;border:0;cursor:pointer}
button.secondary{background:#475b54}button:disabled{opacity:.6;cursor:wait}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:1rem}
.notice{border-left:4px solid #b75a25;padding:.6rem .8rem;background:#fff5eb}
.panel{display:none}.panel.active{display:block}
video{display:block;width:min(100%,560px);background:#172222;margin:.75rem 0}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#eef2ee;padding:1rem;min-height:2rem}
li{margin:.5rem 0}small{color:#485b54}
</style></head><body>
<header><h1>AI Biometric Security Framework</h1>
<p class="notice">Research prototype for consenting participants only. Identity is withheld unless all configured authenticity checks pass. The current head-movement cue is replay-susceptible and is not certified liveness. Missing PAD or deepfake models cause an inconclusive decision.</p>
<label for="key">API key (only when configured by the operator)</label><input id="key" type="password" autocomplete="off">
<nav aria-label="Dashboard">
<button data-panel="auth">Live authentication</button><button data-panel="register">Register user</button>
<button data-panel="users">Registered users</button><button data-panel="logs">Attack logs</button></nav>
</header>
<section><button id="start-camera" class="secondary">Start webcam</button>
<video id="camera" autoplay muted playsinline aria-label="Webcam preview"></video>
<small id="camera-state" aria-live="polite">Camera not started.</small></section>
<section id="auth" class="panel active"><h2>Live authentication</h2>
<p>Capture five frames over several seconds. The system checks available PAD/deepfake models and a head-movement proxy before searching the face database.</p>
<button id="authenticate">Run live authentication</button><pre id="auth-output" aria-live="polite"></pre></section>
<section id="register" class="panel"><h2>Register participant</h2>
<div class="grid"><div><label for="name">Name</label><input id="name" maxlength="100" autocomplete="off"></div>
<div><label for="user-id">Unique user ID</label><input id="user-id" maxlength="64" autocomplete="off"></div></div>
<label><input id="consent" type="checkbox"> I consent to facial biometric enrollment for this academic research application.</label>
<p>Three webcam captures are used to store face embeddings. Uploaded frames are not retained.</p>
<button id="register-user">Capture and register</button><pre id="register-output" aria-live="polite"></pre></section>
<section id="users" class="panel"><h2>Registered users</h2><button id="refresh-users" class="secondary">Refresh</button><ul id="user-list"></ul></section>
<section id="logs" class="panel"><h2>Authentication and attack logs</h2><button id="refresh-logs" class="secondary">Refresh</button><pre id="log-list"></pre></section>
<script>
// Keep API credentials in memory only; never persist participant credentials in browser storage.
const keyInput=document.querySelector('#key'),video=document.querySelector('#camera');
const output=(id,value)=>document.querySelector(id).textContent=value;
function authHeaders(){return keyInput.value?{Authorization:'Bearer '+keyInput.value}:{};}
// Centralize JSON errors so all dashboard actions report backend failures consistently.
async function api(path,options={}){options.headers={...authHeaders(),...(options.headers||{})};
 const response=await fetch(path,options);const value=await response.json();
 if(!response.ok)throw new Error(value.detail||('HTTP '+response.status));return value;}
document.querySelectorAll('nav button').forEach(button=>button.addEventListener('click',()=>{
 document.querySelectorAll('.panel').forEach(panel=>panel.classList.toggle('active',panel.id===button.dataset.panel));
 if(button.dataset.panel==='users')refreshUsers();if(button.dataset.panel==='logs')refreshLogs();
}));
document.querySelector('#start-camera').addEventListener('click',async()=>{
 try{const stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:'user'},audio:false});
 video.srcObject=stream;await video.play();output('#camera-state','Webcam ready.');}
 catch(error){output('#camera-state','Cannot access webcam: '+error.message);}
});
async function captures(count,delayMs){if(!video.videoWidth)throw new Error('Start the webcam first.');
 // Capture frames from the live video element; uploads are sent only for the current request.
 const canvas=document.createElement('canvas'),context=canvas.getContext('2d'),files=[];
 canvas.width=video.videoWidth;canvas.height=video.videoHeight;
 for(let index=0;index<count;index++){context.drawImage(video,0,0,canvas.width,canvas.height);
 const blob=await new Promise(resolve=>canvas.toBlob(resolve,'image/jpeg',.9));
 if(!blob)throw new Error('Could not encode webcam frame.');
 files.push(blob);if(index<count-1)await new Promise(resolve=>setTimeout(resolve,delayMs));}
 return files;}
async function submitFrames(path,count,delayMs,fields){const form=new FormData();
 Object.entries(fields).forEach(([name,value])=>form.append(name,value));
 for(const blob of await captures(count,delayMs))form.append('images',blob,'capture.jpg');
 return api(path,{method:'POST',body:form});}
document.querySelector('#authenticate').addEventListener('click',async event=>{
 const button=event.currentTarget;button.disabled=true;output('#auth-output','Capturing and checking...');
 try{const result=await submitFrames('/api/authenticate',5,800,{});
 output('#auth-output',JSON.stringify(result,null,2));await refreshLogs();}
 catch(error){output('#auth-output','Authentication could not be completed: '+error.message);}
 finally{button.disabled=false;}
});
document.querySelector('#register-user').addEventListener('click',async event=>{
 const name=document.querySelector('#name').value.trim(),userId=document.querySelector('#user-id').value.trim();
 const consent=document.querySelector('#consent').checked;
 if(!name||!userId){output('#register-output','Enter both a name and a unique user ID.');return;}
 if(!consent){output('#register-output','Consent acknowledgment is required for biometric enrollment.');return;}
 const button=event.currentTarget;button.disabled=true;output('#register-output','Capturing enrollment samples...');
 try{const result=await submitFrames('/api/register',3,500,{name,user_id:userId,consent:'true'});
 output('#register-output',JSON.stringify(result,null,2));}
 catch(error){output('#register-output','Registration failed: '+error.message);}
 finally{button.disabled=false;}
});
async function refreshUsers(){const list=document.querySelector('#user-list');list.textContent='Loading...';
 try{const users=await api('/api/users');list.replaceChildren();
 for(const user of users){const item=document.createElement('li'),text=document.createElement('span'),remove=document.createElement('button');
 text.textContent=user.name+' ('+user.user_id+') — '+user.captures+' captures ';
 remove.textContent='Delete';remove.className='secondary';remove.addEventListener('click',async()=>{
 if(!confirm('Delete '+user.user_id+' and its stored embeddings?'))return;
 try{await api('/api/users/'+encodeURIComponent(user.user_id),{method:'DELETE'});await refreshUsers();}
 catch(error){item.textContent='Delete failed: '+error.message;}});
 item.append(text,remove);list.append(item);}
 if(!users.length)list.textContent='No participants registered.';}
 catch(error){list.textContent='Could not load users: '+error.message;}}
async function refreshLogs(){const box=document.querySelector('#log-list');box.textContent='Loading...';
 try{box.textContent=JSON.stringify(await api('/api/logs'),null,2);}
 catch(error){box.textContent='Could not load logs: '+error.message;}}
</script></body></html>'''


def create_app(
    settings: Settings | None = None,
    engine_factory: Callable[[], FaceEngine] | None = None,
    registry_factory: Callable[[], SQLiteEnrollmentDB] | None = None,
    detector_factory: Callable[[str, Path, bool], object] | None = None,
) -> FastAPI:
    """Construct the lazy-loading research dashboard with validated deployment settings."""
    settings = settings or Settings.from_env()
    settings.validate()
    app = FastAPI(title='FYP Research Biometric Demo', version='1.0',
                  docs_url=None, redoc_url=None, openapi_url=None)
    app.state.engine = None
    app.state.registry = None
    app.state.detectors = {}
    app.state.sessions = {}
    app.state.resource_lock = threading.Lock()
    app.state.engine_factory = engine_factory or (lambda: FaceEngine(use_gpu=settings.use_gpu))
    registry_path = settings.registry_path or settings.db_path.with_suffix('.sqlite3')
    app.state.registry_factory = registry_factory or (
        lambda: SQLiteEnrollmentDB(registry_path)
    )
    def default_detector_factory(kind: str, checkpoint: Path, use_gpu: bool):
        """Create only the supported binary detector types."""
        if kind not in {'pad', 'deepfake'}:
            raise ValueError(f'Unsupported detector kind: {kind}')
        return BinaryDetector(checkpoint, use_gpu=use_gpu)

    app.state.detector_factory = detector_factory or default_detector_factory
    app.add_middleware(SecurityMiddleware, settings=settings)

    def engine() -> FaceEngine:
        """Lazily initialize and cache the recognition model for this app process."""
        if app.state.engine is None:
            with app.state.resource_lock:
                if app.state.engine is None:
                    app.state.engine = app.state.engine_factory()
        return app.state.engine

    def registry() -> SQLiteEnrollmentDB:
        """Lazily initialize the persistent participant store."""
        if app.state.registry is None:
            with app.state.resource_lock:
                if app.state.registry is None:
                    app.state.registry = app.state.registry_factory()
        return app.state.registry

    def detector(kind: str):
        """Load a configured detector once, or report absence without approving."""
        checkpoint = settings.pad_checkpoint if kind == 'pad' else settings.deepfake_checkpoint
        if checkpoint is None:
            return None
        if kind not in app.state.detectors:
            with app.state.resource_lock:
                if kind not in app.state.detectors:
                    app.state.detectors[kind] = app.state.detector_factory(
                        kind, checkpoint, settings.use_gpu
                    )
        return app.state.detectors[kind]

    def read_image(image: UploadFile) -> np.ndarray:
        """Bound upload size and decode supported image formats into BGR pixels."""
        payload = image.file.read(settings.max_upload_bytes + 1)
        if len(payload) > settings.max_upload_bytes:
            raise HTTPException(status_code=413, detail='Image is larger than the configured upload limit')
        if not payload:
            raise HTTPException(status_code=400, detail='Image upload is empty')
        import cv2
        decoded = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
        if decoded is None:
            raise HTTPException(status_code=400, detail='Upload is not a supported image')
        return decoded

    def read_images(images: list[UploadFile], minimum: int, maximum: int) -> list[np.ndarray]:
        """Enforce frame-count limits before decoding the uploaded capture sequence."""
        if not minimum <= len(images) <= maximum:
            raise HTTPException(
                status_code=400,
                detail=f'Provide between {minimum} and {maximum} webcam frames',
            )
        return [read_image(image) for image in images]

    @app.get('/', response_class=HTMLResponse)
    async def index():
        """Serve the dashboard interface."""
        return INDEX_HTML

    @app.get('/api/health')
    async def health():
        """Report service/model configuration without exposing participant data."""
        participant_count = len(registry().list_users())
        return {'status': 'ok', 'model_loaded': app.state.engine is not None,
                'database_configured': settings.db_path.is_file() or registry_path.is_file(),
                'registry_configured': registry_path.is_file(),
                'registered_participants': participant_count,
                'pad_configured': settings.pad_checkpoint is not None,
                'pad_state': 'configured' if settings.pad_checkpoint is not None else 'missing',
                'deepfake_configured': settings.deepfake_checkpoint is not None,
                'deepfake_state': 'configured' if settings.deepfake_checkpoint is not None else 'missing',
                'research_only': True}

    @app.post('/api/register')
    def register_user(
        name: str = Form(...),
        user_id: str = Form(...),
        consent: bool = Form(...),
        images: list[UploadFile] = File(...),
    ):
        """Create an enrollment from multiple webcam frames and persist its templates."""
        pixels = read_images(images, minimum=2, maximum=10)
        if not consent:
            raise HTTPException(status_code=400, detail='Participant consent acknowledgment is required')
        try:
            embeddings = [engine().analyze(frame).embedding for frame in pixels]
            return registry().register(
                name,
                user_id,
                embeddings,
                consent_acknowledged=consent,
                model_version='InsightFace-buffalo_l',
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except sqlite3.IntegrityError as exc:
            raise HTTPException(status_code=409, detail='User ID is already registered') from exc

    @app.put('/api/users/{user_id}')
    def update_user(user_id: str, name: str = Form(...)):
        """Update participant details without replacing biometric templates."""
        try:
            return registry().update_user(user_id, name)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post('/api/users/{user_id}/re-enroll')
    def re_enroll_user(user_id: str, images: list[UploadFile] = File(...)):
        """Replace stored templates with newly captured consented samples."""
        pixels = read_images(images, minimum=2, maximum=10)
        try:
            embeddings = [engine().analyze(frame).embedding for frame in pixels]
            return registry().re_enroll(
                user_id,
                embeddings,
                model_version='InsightFace-buffalo_l',
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get('/api/users')
    def list_users():
        """List registered participants without exposing their biometric templates."""
        return registry().list_users()

    @app.delete('/api/users/{user_id}')
    def delete_user(user_id: str):
        """Remove a participant and linked templates from persistent storage."""
        try:
            deleted = registry().delete_user(user_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not deleted:
            raise HTTPException(status_code=404, detail='User ID is not registered')
        return {'deleted': True, 'user_id': user_id}

    @app.get('/api/logs')
    def authentication_logs(limit: int = 100):
        """Return recent authentication outcomes and their recorded evidence."""
        try:
            return registry().list_authentication_logs(limit)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post('/api/authenticate')
    def authenticate(images: list[UploadFile] = File(...)):
        """Check authenticity evidence before searching for or disclosing identity."""
        pixels = read_images(images, minimum=5, maximum=12)
        try:
            samples = [engine().analyze(frame) for frame in pixels]
        except ValueError as exc:
            registry().log_authentication(
                'RETRY_REQUIRED',
                'face_capture_failed',
                {'detail': str(exc)},
            )
            raise HTTPException(status_code=422, detail=f'Face capture needs retry: {exc}') from exc

        # Aggregate movement and model evidence over the full capture before recognition.
        movements = []
        for sample in samples:
            if sample.keypoints is not None:
                try:
                    movements.append(head_turn_proxy(sample.keypoints))
                except (ValueError, IndexError):
                    continue
        movement_range = float(np.ptp(movements)) if len(movements) >= 5 else 0.0
        checks = {
            'motion_proxy': {
                'passed': bool(len(movements) >= 5 and movement_range >= 0.14),
                'frames_with_landmarks': len(movements),
                'movement_range': round(movement_range, 5),
                'minimum_range': 0.14,
                'note': 'Head-movement proxy only; prerecorded video may pass.',
            }
        }

        for kind in ('pad', 'deepfake'):
            model = detector(kind)
            if model is None:
                checks[kind] = {'passed': None, 'state': 'unavailable'}
                continue
            probabilities = [
                model.predict_crop(sample.crop_bgr)['attack_probability']
                for sample in samples
            ]
            probabilities = [float(value) for value in probabilities]
            if any(not np.isfinite(value) or not 0 <= value <= 1 for value in probabilities):
                raise RuntimeError(f'{kind} detector returned an invalid attack probability')
            attack_probability = max(probabilities)
            passed = attack_probability < settings.detector_threshold
            checks[kind] = {
                'passed': passed,
                'state': 'passed' if passed else 'attack_detected',
                'attack_probability': round(attack_probability, 6),
                'threshold': settings.detector_threshold,
            }

        preliminary = decide_authentication(checks)
        if preliminary['status'] != 'INCONCLUSIVE':
            risk = calculate_risk(checks)
            result = {'status': preliminary['status'], 'checks': checks,
                      'reason': preliminary['reason'], 'risk': risk}
            registry().log_authentication(preliminary['status'], preliminary['reason'], result)
            return result
        if preliminary['missing_checks']:
            risk = calculate_risk(checks)
            result = {'status': 'INCONCLUSIVE', 'checks': checks,
                      'reason': preliminary['reason'], 'risk': risk}
            registry().log_authentication('INCONCLUSIVE', preliminary['reason'], result)
            return result

        try:
            recognition = registry().identify(samples[-1].embedding, settings.threshold)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        face_match = {
            'accepted': recognition['accepted'],
            'similarity': recognition['similarity'],
            'threshold': recognition['threshold'],
        }
        evidence = {**checks, 'face_match': face_match}
        decision = decide_authentication(checks, recognition)
        risk = calculate_risk(evidence)
        status = decision['status']
        reason = decision['reason']
        result = {
            'status': status,
            'checks': checks,
            'identity': recognition['identity'] if recognition['accepted'] else 'unknown',
            'name': recognition['name'] if recognition['accepted'] else 'Unknown Person',
            'face_match': face_match,
            'reason': reason,
            'risk': risk,
        }
        registry().log_authentication(
            status,
            reason,
            result,
            user_id=recognition['identity'] if recognition['accepted'] else None,
        )
        return result

    @app.post('/api/verify')
    def verify():
        """Retire the legacy single-frame identity endpoint to prevent bypasses."""
        raise HTTPException(
            status_code=409,
            detail='Single-frame verification is disabled; use /api/authenticate.',
        )

    @app.post('/api/identify')
    def identify():
        """Retire the legacy single-frame identification endpoint."""
        raise HTTPException(
            status_code=409,
            detail='Single-frame identification is disabled; use /api/authenticate.',
        )

    @app.post('/api/layered')
    def layered():
        """Retire the legacy single-frame layered endpoint."""
        raise HTTPException(
            status_code=409,
            detail='Single-frame layered verification is disabled; use /api/authenticate.',
        )

    @app.post('/api/session/start')
    def start_session():
        """Create an isolated temporal liveness session with a random challenge."""
        session = LivenessSession(timeout_seconds=15.0, movement_threshold=0.14)
        app.state.sessions[session.session_id] = session
        return session.result()

    @app.post('/api/session/{session_id}/frame')
    def update_session(session_id: str, frame: UploadFile = File(...)):
        """Update one isolated session from one sampled webcam frame."""
        session = app.state.sessions.get(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail='Liveness session not found')
        pixels = read_image(frame)
        try:
            sample = engine().analyze(pixels)
            proxy = head_turn_proxy(sample.keypoints) if sample.keypoints is not None else None
            result = session.update(True, proxy)
        except ValueError:
            result = session.update(False, None)
        return result

    @app.get('/api/session/{session_id}')
    def get_session(session_id: str):
        """Return the current state of an isolated liveness session."""
        session = app.state.sessions.get(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail='Liveness session not found')
        return session.result()

    @app.delete('/api/session/{session_id}')
    def stop_session(session_id: str):
        """Stop and remove an authentication liveness session."""
        session = app.state.sessions.pop(session_id, None)
        if session is None:
            raise HTTPException(status_code=404, detail='Liveness session not found')
        return {'stopped': True, 'session_id': session_id}

    return app


def main(argv: list[str] | None = None) -> None:
    """Validate local dashboard settings and launch the configured ASGI server."""
    parser = argparse.ArgumentParser(description='Run the local FYP research dashboard')
    defaults = Settings.from_env()
    parser.add_argument('--host', default=defaults.host)
    parser.add_argument('--port', type=int, default=defaults.port)
    args = parser.parse_args(argv)
    settings = Settings(**{**defaults.__dict__, 'host': args.host, 'port': args.port})
    settings.validate()
    import uvicorn
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port,
                ssl_certfile=str(settings.tls_certfile) if settings.tls_certfile else None,
                ssl_keyfile=str(settings.tls_keyfile) if settings.tls_keyfile else None)


app = create_app()


if __name__ == '__main__':
    main()