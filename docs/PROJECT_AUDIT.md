# Project Audit

**Audit date:** 2026-12-12  
**Project:** AI-Driven Facial Biometric Security Framework  
**Audit scope:** Complete workspace, excluding caches and virtual environment internals.

## Executive baseline

- Latest automated suite: **43 passed, 1 skipped** using `.venv/Scripts/python.exe -m pytest -q`.
- The project is a research prototype, not a production biometric or certified liveness system.
- Recognition is substantially implemented through InsightFace `buffalo_l` and SQLite/NPZ registration workflows.
- PAD and deepfake training/inference source code exists, but no trained checkpoint is present.
- The implemented live liveness signal is a head-movement proxy, not secure behavioral liveness.
- The dashboard currently authenticates uploaded capture sequences rather than continuous webcam streaming.

## Directory structure

- `main.py` — primary command launcher.
- `FYP_End_to_End.py` — backward-compatible large pipeline launcher.
- `train_arcface.py` — separate ResNet18/ArcFace training workflow.
- `dashboard_app.py` — backward-compatible dashboard launcher.
- `fyp_biometric/core.py` — embeddings, cosine similarity, InsightFace engine, legacy NPZ enrollment.
- `fyp_biometric/recognition.py` — dynamic recognition datasets, calibration, test summaries, classifier head.
- `fyp_biometric/registry.py` — SQLite participant templates and authentication event log.
- `fyp_biometric/detectors.py` — MobileNetV3-Small PAD/deepfake training and inference.
- `fyp_biometric/liveness.py` — webcam capture, motion proxy, layered verification.
- `fyp_biometric/dashboard.py` — FastAPI application and browser UI.
- `fyp_biometric/evaluation.py` — threshold calibration and attack audit summaries.
- `fyp_biometric/data.py` — identity folder discovery and image splitting.
- `fyp_biometric/cli.py` — command-line dispatch.
- `fyp_biometric/arcface.py` — ArcFace package interface.
- `tests/` — unit and integration tests.
- `setup/` — setup scripts and dependency manifest.
- `datasets/` — recognition and placeholder PAD/deepfake/audit folders.
- `checkpoints/` — no non-placeholder model weights currently present.
- `outputs/` — no retained experimental report files currently present.
- `reference/` — historical notebook result JSON.

## Existing functionality

- InsightFace 512-D face detection and embedding extraction.
- Exactly-one-face validation and normalized cosine similarity.
- 1:1 verification and 1:N identification.
- Validation-only threshold calibration in dynamic recognition runs.
- Identity-discovered, variable-size person folders.
- SQLite participant registration, listing, deletion, and authentication logging.
- Pad/deepfake MobileNetV3-Small training and evaluation implementations.
- Local FastAPI dashboard with loopback defaults and optional bearer/TLS protection.
- Security gating that withholds identity when PAD/deepfake/motion checks are missing or failed.
- Legacy NPZ enrollment compatibility.
- ResNet18/ArcFace separate experimental training implementation.

## Missing or incomplete functionality

- No trained PAD or deepfake checkpoints.
- No labeled PAD/deepfake datasets; directories contain only `.gitkeep` placeholders.
- No real recognition generalization report in this workspace; `datasets/train` is a 165-identity single source without independent validation/test provenance.
- No MediaPipe-based blink, EAR, head-pose, or challenge-response liveness implementation.
- No continuous sampled-frame browser camera pipeline.
- No anomaly detection module.
- No calibrated transparent risk score module.
- No PDF/HTML system-level security report generator.
- No webcam availability test or SQLite status in the baseline `doctor` output.
- No automated report for duplicate, unreadable, resolution, or near-identical recognition images.
- No update/re-enrollment API in the SQLite registry.
- No consent timestamp or consent acknowledgment field in the participant schema.
- Academic proposal, literature review, and mid-year report files were not found in the workspace.

## Actual dataset inventory

- `datasets/train`: 1,687 image files across 165 identity folders.
- `datasets/validation`: placeholder-only genuine/impostor folders.
- `datasets/enroll`: placeholder-only person folder.
- `datasets/attack_audit`, `datasets/audit`: placeholder-only scenario folders.
- `datasets/pad`: placeholder train/val/test real/attack folders.
- `datasets/deepfake`: placeholder train/val/test real/fake folders.
- No duplicate, unreadable, resolution, or near-duplicate analysis has yet been recorded.
- No dataset licenses or participant consent manifests were found.

## Checkpoint inventory

- `checkpoints/`: no model weight or metadata file beyond `.gitkeep`.
- InsightFace `buffalo_l` weights are not bundled and may be downloaded on first initialization if network access permits.
- No PAD weights are available.
- No deepfake weights are available.
- No ArcFace checkpoint is available.

## Environment evidence

- Selected Python: 3.11.9 in the workspace `.venv`.
- InsightFace, OpenCV, ONNX Runtime, NumPy, FastAPI, pytest, scikit-learn, and Pillow are installed.
- PyTorch and torchvision are not installed in the audited environment.
- ONNX Runtime providers: `AzureExecutionProvider`, `CPUExecutionProvider`; no CUDA execution provider.
- `nvidia-smi` is unavailable in this environment.
- GPU execution must not be claimed until a real CUDA provider and device inference succeed.

## Dependency and implementation issues

- Dependency manifest is partial and GPU-sensitive PyTorch/ONNX wheels require separate installation.
- The `requirements.txt` at project root is not present; setup has only `setup/requirements.txt`.
- Duplicate launchers (`main.py`, `FYP_End_to_End.py`, `dashboard_app.py`) remain for compatibility.
- Recognition dynamic splitting is image-level, not session-aware.
- PAD/deepfake evaluation does not yet calculate APCER/BPCER/ACER, ROC-AUC, latency, or threshold calibration.
- Binary detector inference lacks a standardized availability/error/model-version interface.
- Dashboard identity authentication is not continuous; it batches five-to-twelve uploaded frames.
- Security check requirements include only motion/PAD/deepfake in the dashboard; no dedicated anomaly evidence exists.

## Security weaknesses

- Stored embeddings are sensitive biometric templates and public log APIs must remain access controlled off-loopback.
- The motion proxy can accept replay or generated movement and is explicitly not certified liveness.
- Missing required models currently return inconclusive and do not authenticate; this is fail closed, but may reduce usability.
- The uncalibrated 0.431831 reference threshold is not evidence of security without dataset calibration.
- Raw facial images are only held transiently by the dashboard and are not written to disk by normal API routes.

## Baseline test evidence

- Command: `.venv/Scripts/python.exe -m pytest -v`
- Result: 33 passed, 1 skipped.
- Passed areas include loopback security, upload limits, disabled single-frame bypass, SQLite persistence, authentication gating, recognition data splits, calibration honesty, audit denominators, and motion proxy behavior.
- The skipped test is not proof of a successful real-camera or real-model scenario.

## Recommended implementation sequence

1. Improve and verify system diagnostics.
2. Add centralized configuration and standardized decision/risk modules.
3. Complete SQLite consent, update, re-enrollment, and deletion capabilities.
4. Implement MediaPipe or equivalent challenge-response liveness when dependency support is available.
5. Convert dashboard to continuous sampled-frame processing.
6. Add labeled PAD/deepfake dataset workflows and real checkpoints.
7. Implement anomaly detection and calibrated risk scoring only after evidence exists.
8. Add report generation and end-to-end ablation/evaluation evidence.
9. Preserve and reconcile academic documents if they are added to the workspace.
