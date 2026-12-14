# Known Limitations

- No PAD or deepfake checkpoint is bundled.
- No labeled PAD/deepfake dataset is bundled.
- The system will not authenticate when a required model is unavailable.
- The present liveness signal is only a head-movement proxy and may pass replayed video.
- InsightFace model weights may require a first-run network download.
- CPU is verified as available; CUDA is not configured or verified in the audited environment.
- Recognition threshold 0.431831 is a historical/reference fallback, not a universally secure calibrated threshold.
- Recognition dataset splits are image-level and may leak near-duplicate captures between partitions.
- No claim of certified, universal, or production-grade anti-spoofing protection is made.
- Webcam and live biometric processing require a local desktop or authorized local browser environment.
- Academic proposal/report sources were not present, so report percentages and literature claims remain subject to document reconciliation.
