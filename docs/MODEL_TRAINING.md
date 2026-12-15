# Model and Training Workflows

## Primary recognition workflow

The default recognition engine uses InsightFace `buffalo_l` to detect faces and extract normalized 512-dimensional embeddings. The project compares embeddings using cosine similarity; the core recognition experiment does not fine-tune the `buffalo_l` backbone.

For recognition experiments, start with the dataset workflow:

```bash
python main.py run-dynamic \
  --dataset datasets/custom_faces \
  --out outputs/custom_faces_run_01
```

Review the partition manifest and calibration output before interpreting test results. Image-level splitting can leak related captures; use a documented subject/session-disjoint protocol for generalization claims.

## Optional identity classifier

`train-head` learns a classifier over pretrained face embeddings. It is a closed-set identity classification experiment, not backbone fine-tuning and not an open-set rejection method by itself.

## Optional ArcFace fine-tuning

`train_arcface.py` invokes the separate ResNet18/ArcFace workflow. It requires the training extra and a compatible PyTorch/torchvision installation. Treat it as a separate model experiment, report its model and data protocol, and compare it on the same held-out protocol as the baseline. Do not assume it will outperform the pretrained recognition model, especially on small datasets.

## PAD and deepfake baselines

`fyp_biometric/detectors.py` implements experimental MobileNetV3-Small binary image classifiers:

- PAD: `real` versus `attack`;
- deepfake: `real` versus `fake`.

Training requires separately authorized, labelled face crops arranged into train and validation partitions; evaluation requires a held-out test partition. No such checkpoints or labelled datasets are included. Until trained and independently evaluated, these workflows are implementation capability only—not evidence of attack detection.

## Hardware

The InsightFace path uses ONNX Runtime; ArcFace training uses PyTorch. Their CUDA providers and package versions are separate and hardware-sensitive. Follow the official runtime guidance and `setup/` scripts, confirm the provider, and run actual inference before reporting GPU execution or speedup.

## Minimum training record

For each model, retain dataset provenance and license, consent basis, split manifest, preprocessing, model configuration, random seed, software/runtime versions, checkpoint hash, validation selection method, test metrics, confusion counts, and known limitations.
