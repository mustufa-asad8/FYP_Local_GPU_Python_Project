# FYP Progress Tracker

**Last reassessed:** 2026-12-12

All percentages are evidence-based estimates, not academic guarantees.

| Work Area | Previous Estimate | Current Estimate | Status / evidence | Remaining work |
| --- | ---: | ---: | --- | --- |
| Literature review | 95% | 95% (historical) | No proposal/report documents found in workspace; unverified externally | Reconcile source documents and add citations/evidence |
| Requirement analysis | 90% | 85% | Master requirements and existing architecture available | Map acceptance criteria to test evidence |
| Dataset collection/preprocessing | 45% | 35% | 1,687 recognition images/165 identities verified | Consent manifests, validation/test data, PAD/deepfake data |
| Face recognition | 80% | 80% | InsightFace pipeline and dynamic recognition implemented; 33 baseline tests pass | Independent real evaluation and threshold calibration |
| Participant registration/database | 85% | 85% | SQLite, consent metadata, update/re-enrollment, persistence, deletion implemented; 38-test suite passes | Retention and access policy enhancements |
| Webcam authentication | 65% | 55% | Fixed/sequenced frame API and browser webcam capture exist | Continuous streaming and session isolation |
| Anti-spoofing/PAD | 35% | 30% | Training/inference source exists; no checkpoint or labeled data | Train, calibrate, evaluate, integrate real evidence |
| Liveness detection | 35% | 25% | Replay-susceptible head-movement proxy exists | Blink/EAR/head-pose/challenge-response |
| Deepfake detection | 35% | 30% | Training/inference source exists; no checkpoint or labeled data | Dataset, training, cross-dataset testing |
| Anomaly detection | 0% | 0% | Not implemented | One-class model after core detectors |
| Multi-layer integration | 60% | 65% | Shared fail-closed pipeline and dashboard risk evidence implemented | Continuous temporal aggregation |
| Web dashboard | 75% | 70% | FastAPI, consent registration, users, logs, local security controls, and risk evidence | Continuous streaming and overview/evaluation views |
| Risk scoring/reporting | 15% | 35% | Shared heuristic risk module and transparent factors implemented | Validate weights and add system report exports |
| Testing/evaluation | 30% | 55% | 38 pass/1 skip baseline plus shared module tests | Real webcam/model attack tests, ablation and metrics |
| Documentation | 60% | 75% | Audit, architecture, database, dataset, model, evaluation, midyear, demo, and limitation docs | Academic report reconciliation and screenshots |

**Estimated overall FYP completion:** 60%

**Mid-year readiness:** Not confirmed. Recognition and SQLite foundations are functional, but real webcam/model attack evidence and independent evaluation remain required.

## Verification evidence

- Baseline and expanded suite: **38 passed, 1 skipped** (33 original plus 5 new tests).
- Recognition dataset: 1,687 `.jpg/.jpeg/.png/.bmp/.webp` files, 165 folders under `datasets/train`.
- Checkpoints: zero non-placeholder files.
- PAD/deepfake: placeholder datasets only.
- Environment: Python 3.11.9, CPU-only ONNX providers, PyTorch absent.
- Academic documents: not found in the workspace.
- Latest validation: 47 passed, 1 skipped.
