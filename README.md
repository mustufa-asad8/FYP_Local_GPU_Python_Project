# AI-Driven Facial Biometric Security Framework for Authentication, Deepfake Detection, and Anti-Spoofing

**Final-year project research prototype | Python 3.11 | Local inference**

This project is a local research prototype for assessing facial-authentication security against presentation attacks, replay attempts, behavioral-liveness failures, and deepfake impersonation. Its proposed framework combines identity verification, presentation-attack detection (PAD), behavioral liveness, deepfake analysis, anomaly signals, risk assessment, and structured reporting.

The supplied mid-year report is a proposal and methodology document, not a final results report. Accordingly, this repository distinguishes **implemented software**, **measured results**, and **planned or unvalidated objectives**. It is not a certified liveness product or a production identity system.

## Report-aligned aim and objectives

The report’s aim is to evaluate the security posture of facial authentication using independent verification layers and produce repeatable security assessments. Its seven objectives and the status evidenced by this repository are:

| Report objective | Current project status |
|---|---|
| Study and catalogue facial-authentication vulnerabilities | The mid-year report documents a review of 25 studies. The application does not scan or test third-party systems. |
| Develop an AI-based biometric spoofing detector | PAD training and evaluation code exists; no labeled PAD dataset or trained checkpoint is included, so detector performance is unestablished. |
| Implement real-time liveness using motion and behavioral cues | A temporal head-turn challenge is integrated into the dashboard and blink analysis exists as a utility. Blink evidence is not integrated; the motion cue is replay-susceptible and unvalidated. |
| Detect AI-generated faces and deepfake impersonation | Deepfake training and evaluation code exists; no labeled dataset or trained checkpoint is included, so effectiveness is unestablished. |
| Evaluate robustness under defined attack scenarios | Recognition and detector evaluation workflows exist, but controlled, held-out attack-scenario results are not established. |
| Generate automated security assessments and risk scores | The project generates evidence-based JSON/CSV/HTML reports and a factor-based score. The score is a preliminary heuristic, not a calibrated probability. |
| Integrate independent verification layers | The local dashboard combines identity evidence with configured PAD, deepfake, and motion checks and fails closed when evidence is missing. End-to-end attack resistance has not been demonstrated. |

The report organizes the work into six phases: literature and requirements review; dataset collection and preprocessing; model development; system development; testing and evaluation; and deployment and documentation. These phases describe the planned methodology, not a claim that every phase or objective is complete.

## Scope and implementation status

| Area | Project status |
|---|---|
| Face detection and normalized 512-dimensional embeddings | Implemented using InsightFace `buffalo_l`; weights are installed/downloaded separately |
| Claimed-identity verification and open-set identification | Implemented with cosine similarity and configurable thresholds |
| Dynamic person-folder dataset processing | Implemented, including enrollment/validation/test workflow and machine-readable outputs |
| Recognition evaluation | Implemented for confusion counts, accuracy, precision, recall, specificity, F1, balanced accuracy, FAR, and FRR |
| Streamlit research workbench | Implemented for enrollment, verification, identification, dataset experiments, reports, themes, and a labelled simulated showcase |
| FastAPI dashboard prototype | Implemented for consent-aware registration, authentication events, local user management, and layered checks |
| PAD and deepfake training/evaluation code | Implemented as experimental binary-classifier workflows; no trained weights or labelled datasets are included in the repository |
| Liveness | A temporal head-turn challenge is integrated in the dashboard and a blink utility exists; blink evidence is not integrated and the motion cue is replay-susceptible |
| Independent real-world performance, bias, and attack evaluation | Not established by the source repository; requires a documented, consented protocol and held-out data |

Recognition accuracy is not evidence of presentation-attack resistance. The dashboard withholds an identity when its required PAD/deepfake checks are unavailable. The Streamlit workbench supports the broader FYP scope through recognition experiments and reports, but it does not itself establish liveness, PAD, or deepfake performance.

**Dataset distinction:** CASIA-WebFace is an identity-recognition dataset. It is not CASIA-FASD, the candidate face anti-spoofing dataset named in the report. Access to report-proposed datasets such as CASIA-FASD, Replay-Attack, OULU-NPU/SiW, FaceForensics++, Celeb-DF v2, and UniAttackData+ is subject to their own access and license terms; none is implied to be included or evaluated by this repository.

## System design

The recognition experiment path discovers identity folders, creates data partitions, extracts face embeddings, selects a threshold from validation comparisons when the available evidence permits it, and reports performance on held-out test comparisons. The Streamlit app is the primary interactive research workbench. The FastAPI dashboard is a separate prototype for local registration and layered authentication.

```mermaid
flowchart LR
    Data[Local identity-folder dataset] --> Split[Discover and partition images]
    Split --> Detect[Face detection and quality checks]
    Detect --> Embed[Normalized face embeddings]
    Embed --> Match[Cosine matching and threshold]
    Match --> Metrics[Held-out metrics and reports]
    Workbench[Streamlit workbench] --> Embed
    Workbench --> Metrics
    Capture[Dashboard capture sequence] --> Checks[Configured PAD, deepfake, and motion checks]
    Checks -->|required evidence passes| Registry[SQLite identity registry]
    Checks -->|missing or failed evidence| Inconclusive[Reject or inconclusive]
    Registry --> Events[Authentication event log]
    Inconclusive --> Events
    Events --> API[FastAPI dashboard]
```

The recognition data path and the dashboard authentication path have different purposes and should be evaluated separately. For module detail, see [System architecture](docs/ARCHITECTURE.md).

## Quick start

### Windows PowerShell

From the project root:

```powershell
.\setup\setup_gpu_windows.ps1
.\.venv\Scripts\python.exe main.py doctor
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

The setup script installs the project’s consolidated dependencies from `setup/requirements.txt`. Python 3.11 is recommended. For a smaller environment, install only the required extras from `pyproject.toml`.

### Linux

```bash
bash setup/setup_gpu_linux.sh
source .venv/bin/activate
python main.py doctor
python -m streamlit run streamlit_app.py
```

The first face-model initialization may download InsightFace weights. Dataset images, generated reports, local databases, and trained weights are intentionally excluded from Git; supply authorized data on the machine where experiments run.

### Docker

Build and run the full Streamlit workbench with Docker Compose:

```powershell
docker compose up --build -d
docker compose ps
```

Open <http://localhost:8501>. The container stores experiment outputs and InsightFace model files in Docker volumes. Stop the app with:

```powershell
docker compose down
```

To view startup logs:

```powershell
docker compose logs --tail=100 -f
```

### Streamlit showcase

Use **Run / refresh showcase** in the sidebar for a presentation walkthrough, or open the app with `?showcase=1`. Showcase records are explicitly labelled simulated examples, exist only in the session, and do not run inference or create real enrollments/reports. Use **Dataset lab → Start experiment** for measured results.

The public Streamlit deployment uses [`cloud_showcase.py`](cloud_showcase.py) as its entry point. This entry point runs the same full Streamlit workbench as [`streamlit_app.py`](streamlit_app.py), including the Home, enrollment, verification, identification, dataset lab, and reports pages. The full app accepts consented images and may store templates in the cloud app filesystem; deploy it only if the hosting account and security/privacy requirements allow that data handling.

## Core workflows

### Check the environment

```bash
python main.py doctor
```

This reports package, dataset, database, camera, checkpoint, and available execution-provider status. A listed GPU provider is not by itself proof that model inference successfully ran on the GPU.

### Run a recognition experiment

Organize authorized images into one folder per identity:

```text
datasets/custom_faces/
  person_001/
    image_01.jpg
    image_02.jpg
    image_03.jpg
  person_002/
    image_01.jpg
    image_02.jpg
    image_03.jpg
```

Run the dynamic workflow:

```bash
python main.py run-dynamic \
  --dataset datasets/custom_faces \
  --out outputs/custom_faces_run_01
```

Use a new output directory for each experiment. Review its split manifest, calibration output, test summary, and per-image results together. The implementation uses image-level partitioning; it does not guarantee subject-session independence or prevent near-duplicate leakage. For defensible generalization claims, use a documented subject/session-disjoint protocol and keep test data out of threshold selection.

### Run the dashboard

```bash
python main.py dashboard
```

The FastAPI dashboard binds to loopback by default. It stores participant metadata, embeddings, and event records in the local SQLite database. The database is not encrypted at rest; protect its filesystem permissions and use only with consented participants. Do not expose the service to an untrusted network.

### Run tests

```bash
python -m pytest -q
```

## Evaluation approach

For verification, interpret the confusion matrix using the project’s documented positive/negative comparison convention. Report the counts alongside the derived metrics:

- **TP / FN / FP / TN** and the confusion matrix;
- accuracy, precision, recall/sensitivity, specificity, F1, and balanced accuracy;
- false acceptance rate (FAR) and false rejection rate (FRR); and
- the threshold, dataset provenance, partition protocol, sample counts, and execution environment.

Select thresholds on validation data only. Report undefined metrics as undefined when their denominator is zero. Recognition metrics do not measure PAD, deepfake detection, demographic fairness, or operational security. PAD/deepfake evaluation requires separately labelled data and should include attack-class confusion counts and suitable APCER/BPCER/ACER-style measures where the protocol supports them.

No fixed model-performance score is advertised here. Results must come from the actual experiment outputs being presented. See [Evaluation protocol](docs/EVALUATION_REPORT.md) and [Dataset policy](docs/DATASET_REPORT.md).

## Hardware and model setup

CPU execution is the baseline. CUDA and Intel/DirectML depend on separately installed, compatible ONNX Runtime builds; optional PyTorch training has its own hardware requirements. Do not install mutually exclusive CPU and GPU ONNX Runtime packages together. Confirm the provider list with `main.py doctor`, then verify it with a real inference run. See the [ONNX Runtime execution-provider documentation](https://onnxruntime.ai/docs/execution-providers/) and local setup scripts.

Optional ResNet18/ArcFace fine-tuning is a separate experiment, not the default recognition model. PAD and deepfake workflows require authorized, correctly labelled train/validation/test crops and locally supplied checkpoints. See [Model training](docs/MODEL_TRAINING.md).

## Responsible use and limitations

- Obtain consent and confirm dataset/model licenses before processing or publishing biometric data.
- Keep raw images, embeddings, SQLite databases, checkpoints, and generated reports private and access-controlled.
- The head-movement signal is a weak proxy; prerecorded movement may pass it.
- No trained PAD or deepfake checkpoint is distributed, and no attack-resistance result is claimed.
- Dataset image-level splits can overestimate generalization when captures are related.
- CUDA, demographic performance, robustness, latency, and cross-dataset performance must be measured on the target environment; they are not inferred from code availability.
- This research prototype is not a substitute for a production biometric security assessment.

## Documentation

| Document | Purpose |
|---|---|
| [Technical project review](docs/PROJECT_AUDIT.md) | Current strengths, material risks, and prioritized next steps |
| [System architecture](docs/ARCHITECTURE.md) | Components, data flow, and security boundaries |
| [Dataset policy and inventory](docs/DATASET_REPORT.md) | What is and is not distributed, dataset protocol, and handling |
| [Evaluation protocol](docs/EVALUATION_REPORT.md) | Metrics, partitioning, and evidence requirements |
| [Model training](docs/MODEL_TRAINING.md) | Recognition, ArcFace, PAD, and deepfake experiment guidance |
| [Known limitations](docs/KNOWN_LIMITATIONS.md) | Current implementation and evidence boundaries |
| [Demonstration guide](docs/DEMO_GUIDE.md) | Reproducible UI and local dashboard walkthrough |
| [Database schema](docs/DATABASE_SCHEMA.md) | Stored fields and biometric-data handling |
| [Technical references](docs/REFERENCES.md) | Primary method and runtime documentation |

## Repository layout

```text
fyp_biometric/    Core recognition, evaluation, API, and research modules
streamlit_app.py  Interactive research workbench
main.py           Primary CLI and dashboard entry point
tests/            Automated test suite
setup/            Environment scripts and consolidated dependency manifest
docs/             Architecture, protocols, limitations, and project review
```

Create local data and output directories only when needed. `datasets/`, `outputs/`, and `checkpoints/` are ignored by Git; their contents are machine-specific and are not part of a clone.

## Technical references

This repository uses established methods and runtimes; these references do not validate this project’s own performance claims:

- Deng et al., [ArcFace: Additive Angular Margin Loss for Deep Face Recognition](https://openaccess.thecvf.com/content_CVPR_2019/html/Deng_ArcFace_Additive_Angular_Margin_Loss_for_Deep_Face_Recognition_CVPR_2019_paper.html), CVPR 2019.
- [InsightFace project](https://github.com/deepinsight/insightface): face-analysis toolkit used by the recognition pipeline. Verify model and dataset terms separately before use or redistribution.
- [ONNX Runtime execution providers](https://onnxruntime.ai/docs/execution-providers/): hardware-provider behavior and deployment requirements.
