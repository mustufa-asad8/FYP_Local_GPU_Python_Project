# Demonstration Guide

## 1. Environment check

```powershell
.\.venv\Scripts\python.exe main.py doctor
.\.venv\Scripts\python.exe -m pytest -v
```

## 2. Start dashboard

```powershell
.\.venv\Scripts\python.exe main.py dashboard --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`.

## 3. Enrollment

1. Start the webcam.
2. Enter a consented participant name and unique ID.
3. Check the consent acknowledgment.
4. Capture at least three diverse live frames.
5. Verify the participant appears in Registered users.

## 4. Authentication

Capture five frames. The dashboard will fail closed if PAD/deepfake or required evidence is unavailable.

## 5. Stop conditions

- Missing PAD/deepfake checkpoint: inconclusive, identity withheld.
- Failed PAD/deepfake evidence: rejected, identity withheld.
- Unknown person: authenticated only if all authenticity checks pass and similarity is below threshold; identity is unknown.
- No webcam: start/retry camera or use an authorized local desktop.

Do not claim real attack rejection until actual labeled attack evidence and trained checkpoints are available.
