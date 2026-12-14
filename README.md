# CT-499 FYP — LOCAL GPU Python-only Research Project

**Project:** AI-Driven Facial Biometric Security Framework for Authentication, Deepfake Detection, and Anti-Spoofing.

**NO Google Colab / NO notebook required.** Run all workflows with Python 3.11 on a university Linux or Windows machine. Supports local NVIDIA CUDA when configured correctly and CPU fallback when you omit `--gpu` for recognition. The dataset consists of **images in folders, no input CSV**. Number of identities and image counts are dynamic.

## Exactly what is implemented and what is not

| Component | Available? | Conditions / caveats |
|---|---|---|
| Face detection and 512-D embedding (InsightFace buffalo_l) | Yes, Python | Model weights downloaded separately on first run; GPU requires ONNX Runtime CUDA provider |
| 1:1 face verification, 1:N identification, unknown rejection | Yes | Threshold requires validation on your data |
| Auto discover people & split images for enrollment/validation/test | Yes | Handles uneven counts, but not session-aware by default |
| Lightweight classifier head | Yes | `train-head`, learns classifier *only*, does not fine-tune buffalo_l |
| **Optional ResNet18 + ArcFace backbone fine-tuning** | Yes, `train_arcface.py` | Requires torch+torchvision; additional aligned faces; enough independent data |
| Printed photo / smartphone replay vulnerability audit | Yes | Needs test captures of consenting volunteers; measures recognition-only acceptance |
| Head-turn movement proxy | Yes | *Weak motion cue*, **not secure liveness** and may accept video replay |
| Anti-spoofing PAD classifier | Yes: train/test/load baseline | **No trained weights**. Needs real vs attack face-crop dataset |
| Deepfake classifier | Yes: train/test/load baseline | **No trained weights**. Needs real vs fake face-crop dataset |
| FastAPI localhost dashboard | Yes | SQLite registration/user management and event log; authentication stays inconclusive without configured PAD and deepfake weights |
| Dashboard live motion check | Yes: head-movement proxy | Weak cue only; replay may pass and this is not certified liveness |
| Anomaly/OOD model, certified liveness, production security framework | **Not implemented** | Future work / research scope |

**Security model:** Recognition by itself does not detect liveness. Only run presentation-attack tests against your own controlled FYP evaluation setup and consenting participants. Real-face photos alone are enough for recognition baseline, **not** for meaningful PAD/deepfake training or claimed bypass results. Do not call a missing model a passed check.

Dependency versions and extras are maintained in `pyproject.toml`; the single consolidated manifest is `setup/requirements.txt`. GPU-specific PyTorch/ONNX runtimes remain a separate compatibility-sensitive install. Environment setup scripts, the GPU checker, and the manual environment template are grouped in `setup/`. `main.py` is the primary entry point; the earlier `FYP_End_to_End.py`, `train_arcface.py`, and `dashboard_app.py` launchers remain available for compatibility.

### Streamlit interface

Install the Streamlit extra and launch the local research interface from the project root:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[streamlit]"
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

The interface includes local face-template enrollment from uploaded images and webcam captures, claimed-identity verification, open-set identification, dataset inspection and evaluation, and saved experiment reports. Uploaded/captured photos are processed locally and only embeddings are saved. The default enrollment store is `outputs/streamlit_enrollment.npz`. On Windows, the device selector offers CPU, Intel/DirectML, and NVIDIA CUDA. For Intel/DirectML acceleration, install the project's normal dependencies first, then replace CPU ONNX Runtime with the matching DirectML build:

For a presentation walkthrough, select **Run / refresh showcase** in the sidebar. It populates every page with conspicuously labeled simulated examples, including verification/identification decisions and illustrative held-out metrics. The walkthrough is session-only: it does not run the face model or write sample templates/reports to disk. Select **Run / refresh showcase** again to refresh it, or **Exit showcase** to return to the real workspace. You can also launch directly into the walkthrough with `?showcase=1` appended to the app URL. Real enrollment and dataset evaluation remain separate; use **Dataset lab → Start experiment** for measured results. Choose a dataset you intend to process—the CASIA-WebFace run may take substantial time and compute.

The Reports page keeps the simulated showcase report visually separate from saved real experiment reports. Do not present simulated values as measured model performance.

```powershell
.\.venv\Scripts\python.exe -m pip uninstall -y onnxruntime
.\.venv\Scripts\python.exe -m pip install --no-deps onnxruntime-directml==1.24.4
.\.venv\Scripts\python.exe -c "import onnxruntime as ort; print(ort.get_available_providers())"
```

Do not install CPU-only `onnxruntime` alongside `onnxruntime-directml`; reinstalling the normal project extras later may restore the CPU package, so repeat the replacement if needed. Restart Streamlit and select Intel / DirectML GPU only when `DmlExecutionProvider` appears. The DirectML backend requires DirectX 12-capable hardware and uses sequential ONNX sessions. NVIDIA CUDA requires a compatible NVIDIA driver, CUDA/cuDNN, and `onnxruntime-gpu`; CPU and CUDA ONNX Runtime packages must not be installed together. The app reports unavailable providers rather than silently claiming GPU execution. The default dataset experiment is selected from `datasets/train` and `datasets/casia_webface`; use a custom path for your own data. Choose CASIA-WebFace only when you intend to process the full dataset, as that run can take substantial time and compute. The existing FastAPI dashboard remains available separately with `python main.py dashboard`.

## 1. University NVIDIA GPU verification FIRST

From the project root, prepare the Python environment using the setup script for your OS:

```powershell
.\setup\setup_gpu_windows.ps1
.\.venv\Scripts\python.exe main.py doctor
.\.venv\Scripts\python.exe main.py dashboard
```

Linux/macOS setup (Python 3.11 recommended): `bash setup/setup_gpu_linux.sh`. The script creates `.venv` at the project root and installs `setup/requirements.txt`. For recognition-only dataset evaluation, use `python main.py run-dynamic --dataset datasets/train --out outputs/face_baseline_01`. Replace the dataset path with your custom dataset when needed. Add `--gpu` only after confirming ONNX Runtime CUDA works on that machine. The older `FYP_End_to_End.py` and dashboard launchers remain supported.

On the university server terminal (Linux examples below):

```bash
nvidia-smi
python3 --version
```

`nvidia-smi` must show a CUDA-capable NVIDIA GPU to use the `--gpu` flag. **We do not know your university GPU model, OS, VRAM, CUDA version, or permissions**, so no one CUDA wheel is safe to assume.

**Linux / SSH:**

```bash
cd FYP_Local_GPU_Python_Project
bash setup/setup_gpu_linux.sh
source .venv/bin/activate
```

**Windows PowerShell:**

```powershell
cd FYP_Local_GPU_Python_Project
.\setup\setup_gpu_windows.ps1
.\.venv\Scripts\Activate.ps1
```

Then **install matching CUDA-enabled** `torch` and `torchvision` using the command generated by the official [PyTorch selector](https://pytorch.org/get-started/locally/). Install ONNX Runtime with:

```bash
python -m pip install onnxruntime-gpu
```

Do **not** install `onnxruntime` and `onnxruntime-gpu` together. ONNX Runtime CUDA must be compatible with installed CUDA/cuDNN; see [official ONNX documentation](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html). PyTorch CUDA and ONNX Runtime CUDA are **separate** backends. Having `torch.cuda.is_available() == True` does not guarantee ONNX CUDA works.

Verify:

```bash
python setup/gpu_check.py
python main.py doctor
python -m pytest -q
```

Check `torch_cuda_available: true` and `'CUDAExecutionProvider'` in `ort_providers`. Then actual inference must also succeed. If university machine has no NVIDIA GPU or incompatible GPU packages, recognition works in CPU mode **without** `--gpu`; CUDA training will not be accelerated.

### Important: server over SSH may be headless

`capture` and any webcam GUI need a local desktop attached to the machine; SSH servers generally cannot access your laptop webcam. Record **consented** images/video on a local PC/phone and transfer them to the university server. Run web UI with `--host 127.0.0.1` and an SSH tunnel; do not expose it directly on the internet.

## 2. Put your REAL face images in person-wise folders

```text
datasets/custom_faces/
├── person_001/
│   ├── front.jpg
│   ├── angle_left.jpg
│   └── angle_right.jpg
├── person_002/
│   ├── 01.jpg
│   ├── 02.jpg
│   └── 03.jpg
└── any_person_name/
    ├── photo1.jpg
    └── photo2.jpg
```

There is **no fixed count of persons/images** and **no CSV input needed**. One image per person means enrollment only; two means enrollment + test, at least three gives a validation sample too (subject to available valid detected faces). If insufficient genuine/impostor validation samples, the tool clearly labels its threshold as an **unvalidated reference fallback**. For credible research, use different capture **sessions**, not near-identical burst shots, across splits. Obtain consent and keep raw photos/templates private.

## 3. First working GPU recognition baseline (MAIN PRIORITY)

```bash
python FYP_End_to_End.py run-dynamic \
  --dataset datasets/train \
  --out outputs/face_baseline_01 \
  --gpu
```

For a CPU test omit `--gpu`. With a new dataset, change `--dataset` and **always use a NEW `--out`** directory, so identities/templates cannot mix. A saved `output` contains:

```text
outputs/face_baseline_01/
  enrollment.npz
  dataset_inventory.json
  dataset_splits.json
  calibration.json
  recognition_test_results.csv      # generated automatically
  recognition_summary.json
```

The code automatically detects one face per image and skips/reports images with detection errors. It selects the threshold from validation comparisons only, then evaluates on test images. **Saved results are not a guarantee of accuracy or security.**

To verify a claimed person (put actual threshold value from `calibration.json`):

```bash
python FYP_End_to_End.py verify \
  --db outputs/face_baseline_01/enrollment.npz \
  --person person_001 --image datasets/single_test.jpg \
  --threshold YOUR_CALIBRATED_THRESHOLD --gpu
```

To identify closest enrolled person:

```bash
python FYP_End_to_End.py identify \
  --db outputs/face_baseline_01/enrollment.npz \
  --image datasets/single_test.jpg \
  --threshold YOUR_CALIBRATED_THRESHOLD --gpu
```

The threshold is a cosine score in `[-1,1]`. Copy the **numeric** `selected_threshold` from JSON; `YOUR_CALIBRATED_THRESHOLD` is a placeholder and must be replaced.

## 4. OPTIONAL actual dataset-specific classification head

```bash
python FYP_End_to_End.py train-head --dataset datasets/custom_faces \
  --checkpoint checkpoints/custom_faces_identity_head.npz --gpu
```

This **trains a logistic-regression classifier on pretrained embeddings**. It is not ArcFace backbone fine-tuning; it is a closed-set classifier with no calibrated unknown rejection. The code automatically discovers class labels.

## 5. OPTIONAL GPU backbone fine-tuning: ResNet18 + ArcFace loss

This is separate from buffalo_l, creates its own face embeddings, and should be reported as a separate experiment. Use it **only if there are at least two identities and >=3 useable, preferably diverse photos per person**. Validation/test must never be used for training. It may perform worse than the pretrained baseline on small data.

```bash
# First extract aligned face crops and frozen split manifests
python train_arcface.py prepare --dataset datasets/custom_faces \
  --out datasets/custom_faces_aligned_01 --gpu

# Train ResNet18 initialized with public ImageNet weights, using ArcFace loss
python train_arcface.py train --data datasets/custom_faces_aligned_01 \
  --checkpoint checkpoints/arcface_resnet18_01.pt --epochs 8 --batch-size 32

# Measure held-out test verification; no test leakage into threshold tuning
python train_arcface.py evaluate --data datasets/custom_faces_aligned_01 \
  --checkpoint checkpoints/arcface_resnet18_01.pt \
  --out outputs/arcface_eval_01
```

`train_arcface.py` stores `.pt` weights and JSON/CSV reports. The `--gpu` flag is for ONNX crop preparation; **PyTorch training/evaluation detects `torch.cuda.is_available()` automatically**.

### Train on the CASIA-WebFace dataset or existing train folder

The workspace contains `datasets/casia_webface` with 490,623 images across 10,572 `id_*` identity folders, plus the historical `datasets/train` folder with 1,687 images across 165 identity folders. CASIA-WebFace has not been subject/session-disjointed, and its license/research-use terms must be verified before redistribution or publication. Run dynamic recognition or ArcFace preparation by selecting the desired dataset root explicitly:

```powershell
python main.py run-dynamic --dataset datasets\casia_webface --out outputs\casia_dynamic_01 --gpu
python train_arcface.py prepare --dataset datasets\casia_webface --out datasets\casia_webface_aligned --train-only --gpu
```

Keep these datasets separate from any smaller consented custom evaluation and never report CASIA-WebFace image-level splits as subject-disjoint accuracy.

### Train on the merged train folder only

This workspace currently contains 1,687 images under `datasets/train` across 165 identity folders. No independent validation or test set is present in the workspace; `datasets/validation` contains only placeholders. Verify dataset provenance, license, and participant consent before use or distribution. To prepare and train on every usable image without creating new splits, run both commands with `--train-only`:

```powershell
python train_arcface.py prepare --dataset datasets\train `
  --out datasets\all_train_aligned --train-only --gpu
python train_arcface.py train --data datasets\all_train_aligned `
  --checkpoint checkpoints\arcface_all_train.pt --epochs 8 --batch-size 32 --train-only
```

Preparation assigns every successfully aligned source image to the training set, including identities with only one image; at least two identities are required. The report lists any failed image detections. Train-only checkpoints have no independent validation/test score, and the `evaluate` command is not applicable to this mode. This is model training, not a valid generalization or security evaluation. CASIA-WebFace is now available as a separate large-scale recognition source, but it is not a consented PAD/deepfake or subject-disjoint evaluation dataset.

## 6. Printed photograph / smartphone replay bypass experiment

You need extra *attack-capture* images, because your existing dataset contains genuine faces only. Make a controlled test folder:

```text
datasets/attack_audit/
  genuine/person_001/live_capture.jpg
  impostor/person_001/other_person_claims_to_be_person_001.jpg
  photo/person_001/webcam_shot_of_printed_person_001_photo.jpg
  replay/person_001/webcam_shot_of_phone_playing_person_001_video.jpg
```

Folder below `photo/person_001` contains **camera captures of a printed picture**, not the original real digital image. `person_001` is the **claimed identity**. Only test enrolled identities and people who consented.

```bash
python FYP_End_to_End.py audit \
  --db outputs/face_baseline_01/enrollment.npz \
  --folder datasets/attack_audit \
  --out outputs/face_baseline_01/attack_audit.csv \
  --threshold YOUR_CALIBRATED_THRESHOLD --gpu
```

The resulting `.csv` and `.json` give observed acceptance rates for genuine/impostor/printed-photo/replay images. In this baseline, acceptance of a printed photo indicates a **vulnerability of recognition-only verification in that test**, not the effectiveness of an anti-spoof detector. **Do not invent a bypass success rate without test captures**.

## 7. Optional trained presentation-attack (PAD) and deepfake detectors

Your existing all-real-face photos **cannot** train these binary classifiers alone. Collect separately licensed labeled datasets, with subject/video-disjoint train/val/test split and **face crops** (detector training consumes these crops directly):

```text
datasets/pad/train/real/*.jpg
                  attack/*.jpg
            val/real/*.jpg
                attack/*.jpg
            test/real/*.jpg
                 attack/*.jpg

datasets/deepfake/train/real/*.jpg
                       fake/*.jpg
                 val/real/*.jpg
                     fake/*.jpg
                 test/real/*.jpg
                      fake/*.jpg
```

Run local PyTorch GPU training and unseen testing:

```bash
python FYP_End_to_End.py train-detector --kind pad \
  --data datasets/pad --checkpoint checkpoints/pad.pt --epochs 10 --batch-size 32
python FYP_End_to_End.py test-detector --checkpoint checkpoints/pad.pt \
  --data datasets/pad/test --out outputs/pad_test.json

python FYP_End_to_End.py train-detector --kind deepfake \
  --data datasets/deepfake --checkpoint checkpoints/deepfake.pt --epochs 10 --batch-size 32
python FYP_End_to_End.py test-detector --checkpoint checkpoints/deepfake.pt \
  --data datasets/deepfake/test --out outputs/deepfake_test.json
```

These are baseline MobileNetV3 binary image classifiers, not guaranteed production-grade detectors. Do not mark them complete in a report unless actual datasets and held-out metrics exist.

## 8. Motion cue / layered research testing

For an authorized short local video capture (requires local GUI/webcam):

```bash
python FYP_End_to_End.py capture --out datasets/challenge.mp4 --seconds 5
python FYP_End_to_End.py motion --video datasets/challenge.mp4 --gpu
```

Video motion detection alone is **NOT robust liveness**. Layered result requires deployed PAD/deepfake checkpoints and a motion video, otherwise `INCONCLUSIVE`:

```bash
python FYP_End_to_End.py layered-verify --db outputs/face_baseline_01/enrollment.npz \
  --person person_001 --image datasets/single_test.jpg \
  --threshold YOUR_CALIBRATED_THRESHOLD \
  --pad-checkpoint checkpoints/pad.pt --deepfake-checkpoint checkpoints/deepfake.pt \
  --motion-video datasets/challenge.mp4 --gpu
```

## 9. Local/team FastAPI dashboard (research only)

The guarded entry point binds to loopback by default and initializes the face model only on the first inference request. Configure settings from `setup/.env.example` in your shell; the app deliberately does not load environment files. Launch the dashboard with `python main.py dashboard` (or `python dashboard_app.py`). It offers webcam registration, live authentication, user deletion/listing, and authentication/attack logs. User metadata and face embeddings are stored in SQLite at `FYP_REGISTRY_DB` (default `outputs/biometric.sqlite3`); uploaded frames are not retained, although Starlette may temporarily spool request bodies to operating-system temporary storage. The SQLite file is **not encrypted at rest**: restrict filesystem permissions, retain participant consent, and do not place it in a shared or source-controlled directory.

The browser dashboard uses `/api/register` to collect multiple frames, and `/api/authenticate` to collect a short sequence. Face identity lookup is performed only after the PAD, deepfake, and movement-proxy checks pass. Set trained local weights with `FYP_PAD_CHECKPOINT` and `FYP_DEEPFAKE_CHECKPOINT`; optionally set `FYP_DETECTOR_THRESHOLD` (default `0.5`). **With either model missing, authentication is `INCONCLUSIVE` and no identity is returned.** The current movement cue is only a head-movement proxy: it can be passed by prerecorded video and is not a randomized challenge or proof of liveness. Configure both model weights and conduct controlled participant testing before describing the flow as a functioning anti-spoofing system.

Single-frame legacy dashboard routes (`/api/verify`, `/api/identify`, `/api/layered`) return HTTP 409 and do not reveal identity; use `/api/authenticate`. The command-line NPZ enrollment database and research/evaluation commands remain available independently. Example on Linux:

```bash
export FYP_DB="$PWD/outputs/face_baseline_01/enrollment.npz"
export FYP_THRESHOLD="YOUR_CALIBRATED_THRESHOLD"
export FYP_USE_GPU="1"
python main.py dashboard
```

Open `http://127.0.0.1:8000/`. For a remote university server, prefer an SSH tunnel and keep the service on loopback:

```bash
ssh -L 8000:127.0.0.1:8000 USER@UNIVERSITY_SERVER
```

For a permitted private team network, configure a high-entropy key and TLS before binding beyond loopback. `FYP_API_KEY` must contain at least 32 bytes; generate a value with `python -c "import secrets; print(secrets.token_urlsafe(32))"`. Set `FYP_TLS_CERTFILE` and `FYP_TLS_KEYFILE` to the certificate and private key paths, then run `python dashboard_app.py --host 0.0.0.0 --port 8000`. The app rejects non-loopback binds without both controls, protects every route with a bearer key, disables interactive API docs, and limits request bodies with `FYP_MAX_UPLOAD_BYTES` (10 MiB by default). Keep the key and private key out of source control and use certificates trusted by team clients.

This hardening and the local SQLite screens/logs are an operational baseline for a controlled research demo, not production biometric authentication. They do not provide certified liveness, tamper-resistant audit retention, regulatory compliance, or protection against a compromised host. The dashboard must not be used to approve real-world identity or access decisions.

## 10. What to submit / report (do not claim unmeasured results)

Save commands, environment (`setup/gpu_check.py`), dataset counts and session provenance, split files, threshold calibration, FAR/FRR, evidence of attack tests, errors/exclusions and screenshots.

**Important limits:** This workspace contains a 1,687-image training set, but no trained model checkpoints, PAD/deepfake datasets, or collected attack captures. Model downloads require network access and license compliance; InsightFace pretrained model distribution has its own license/usage restrictions. Automated unit tests verify logic only, **not** actual model inference, NVIDIA execution, or security accuracy. Each new university GPU environment must be tested independently.

### Using the OPTIONAL trained ArcFace model for new images

After `train_arcface.py evaluate` creates `outputs/arcface_eval_01/arcface_templates.npz` and `calibration.json`, use the threshold from **that ArcFace calibration**, not the buffalo_l threshold:

```bash
python train_arcface.py predict --checkpoint checkpoints/arcface_resnet18_01.pt \
  --db outputs/arcface_eval_01/arcface_templates.npz \
  --image datasets/single_test.jpg --raw-image --gpu \
  --threshold YOUR_ARCFACE_THRESHOLD
```

Add `--person person_001` for 1:1 verification. Without `--person`, 1:N identification runs. `--raw-image` detects and aligns the uploaded photo using InsightFace, then uses your trained ResNet18 for embeddings. Omitting it assumes the input is **already an aligned face crop**, not a full photograph. Training from scratch without ImageNet initialization is possible with `train --no-imagenet`, but tends to need more training data.
