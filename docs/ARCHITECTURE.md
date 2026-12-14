# System Architecture

## Runtime flow

```mermaid
flowchart LR
    Camera[Webcam/browser captures] --> Engine[Face detection + 512-D embeddings]
    Engine --> Quality[Frame and face quality]
    Quality --> PAD[PAD detector if configured]
    Quality --> Deepfake[Deepfake detector if configured]
    Quality --> Liveness[Head-movement temporal evidence]
    PAD --> Policy[Shared fail-closed decision engine]
    Deepfake --> Policy
    Liveness --> Policy
    Policy -->|all required checks pass| Identity[SQLite identity lookup]
    Policy -->|failed/missing| Reject[Reject or inconclusive]
    Identity --> Log[Authentication event log]
    Reject --> Log
    Log --> Dashboard[FastAPI dashboard]
```

## Components

- `main.py` / `fyp_biometric/cli.py`: primary command routing.
- `core.py`: InsightFace engine and cosine embedding primitives.
- `recognition.py`: dynamic recognition calibration and test reporting.
- `registry.py`: SQLite participant templates and audit events.
- `detectors.py`: optional MobileNetV3 PAD/deepfake training/inference.
- `liveness.py`: webcam capture and replay-susceptible motion proxy.
- `pipeline.py`: shared fail-closed decision logic.
- `risk.py`: preliminary explainable heuristic risk score.
- `anomaly.py`: optional Isolation Forest module.
- `dashboard.py`: FastAPI and browser UI.

## Security boundaries

- Identity lookup is withheld until configured authenticity checks pass.
- Missing required security models produce inconclusive decisions rather than bypasses.
- Raw facial images are not stored by normal dashboard registration routes.
- Embeddings are sensitive templates stored in SQLite as float32 blobs.
- The local loopback bind is the safe default.
