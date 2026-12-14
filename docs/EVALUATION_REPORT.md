# Evaluation Report

## Baseline evidence

- Automated tests: **33 passed, 1 skipped** before and after the implementation additions.
- Historical recognition inventory: **1,687 files across 165 identities**.
- CASIA-WebFace inventory: **490,623 files across 10,572 identities** under `datasets/casia_webface`.
- PAD/deepfake datasets: unavailable.
- Trained PAD/deepfake checkpoints: unavailable.
- GPU: unavailable/unedited in this environment; CPU-only ONNX providers detected.
- Real webcam: camera opened successfully only as availability, not authentication inference.

## Automated test coverage

- Loopback/remote security configuration.
- Upload size limits and legacy route disabling.
- SQLite persistence and deletion.
- Consent and re-enrollment metadata.
- Authentication gating before identity lookup.
- Recognition split/calibration honesty.
- Shared pipeline and risk calculation.

## Not yet measured

- Recognition verification accuracy/FAR/FRR/EER/ROC-AUC on independent data.
- PAD/deepfake frame metrics and attack-category results.
- Real live, photo, replay, unknown-person, and deepfake scenario outcomes.
- End-to-end FPS and percentile latency.
- Ablation and cross-dataset results.

No fabricated scores or success claims are included.
