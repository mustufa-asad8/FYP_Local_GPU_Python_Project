# Model Training Status

## InsightFace recognition

- Pretrained `buffalo_l` is the primary recognition model.
- 512-D embeddings are normalized and matched using cosine similarity.
- This model is not bundled; it may be downloaded during first initialization.
- GPU execution requires a verified ONNX Runtime CUDA execution provider.

## Optional ArcFace experiment

- `train_arcface.py` provides a separate ResNet18/ArcFace workflow.
- It is an optional backbone-fine-tuning experiment, not a trained default.
- No ArcFace checkpoint is bundled.

## PAD/deepfake

- `detectors.py` implements MobileNetV3-Small binary classifiers.
- PAD classes: `real` / `attack`.
- Deepfake classes: `real` / `fake`.
- The implementation saves the best validation-accuracy checkpoint and a training JSON report.
- No checkpoint or labeled dataset is currently available, so no PAD/deepfake accuracy is claimed.

## Required evidence for future training

- Subject/session-disjoint train, validation, and test partitions.
- Validation-only threshold selection.
- Independent test metrics, confusion matrix, APCER/BPCER/ACER where applicable, ROC-AUC, and latency.
