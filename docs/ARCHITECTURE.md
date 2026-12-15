# System Architecture

## Design objective

The project separates recognition experiments from the local authentication prototype so that identity-matching results are not confused with presentation-attack evidence.

## Main paths

### Recognition research path

1. The CLI or Streamlit dataset lab scans identity-labelled folders.
2. The recognition pipeline partitions images and records its split.
3. InsightFace detects faces and produces normalized 512-dimensional embeddings.
4. Verification compares a claimed identity; identification searches registered templates.
5. A threshold is selected from validation comparisons, then test comparisons are scored.
6. Results are saved as machine-readable experiment artifacts for inspection.

The default dataset split is image-level and is not inherently subject- or session-disjoint.

### FastAPI dashboard path

1. The browser submits a short capture sequence to the local dashboard.
2. The pipeline evaluates the configured PAD/deepfake checks and movement evidence.
3. Identity lookup proceeds only when required checks pass.
4. Missing or failed required checks produce rejection or an inconclusive result, not a successful authentication.
5. The participant registry and authentication event log are stored in SQLite.

The head-movement cue is replay-susceptible. A configured detector is not necessarily a validated detector; real checkpoints and held-out evaluation are required.

## Components

| Component | Responsibility |
|---|---|
| `main.py` | Primary CLI and dashboard command routing |
| `fyp_biometric/cli.py` | Dataset, recognition, training, evaluation, diagnostic, and report commands |
| `fyp_biometric/core.py` | Face engine, embedding normalization, similarity, and NPZ enrollment |
| `fyp_biometric/recognition.py` | Dynamic dataset recognition, calibration, test reporting, and identity head |
| `fyp_biometric/evaluation.py` | Verification metrics, threshold calibration, and controlled audit summaries |
| `fyp_biometric/registry.py` | SQLite participants, embeddings, consent metadata, and authentication events |
| `fyp_biometric/pipeline.py` | Shared fail-closed decision orchestration |
| `fyp_biometric/detectors.py` | Experimental PAD/deepfake classifier training and evaluation |
| `fyp_biometric/liveness.py` | Webcam capture, motion proxy, and layered verification |
| `fyp_biometric/dashboard.py` | FastAPI dashboard and browser client |
| `fyp_biometric/risk.py` | Preliminary explainable risk heuristic; not a calibrated probability |
| `fyp_biometric/anomaly.py` | Experimental Isolation Forest utility; not integrated as a validated authentication signal |
| `streamlit_app.py` | Interactive enrollment and recognition research workbench |
| `fyp_biometric/arcface.py` | Optional ResNet18/ArcFace fine-tuning workflow |

## Data and persistence boundaries

- Recognition datasets are read from local identity folders; no dataset images are committed.
- Streamlit enrollment stores embeddings in its local NPZ enrollment store.
- The FastAPI dashboard stores participant metadata, embeddings, and event records in SQLite.
- Generated reports, model checkpoints, local databases, and runtime outputs are local artifacts, excluded from Git.
- Raw image handling depends on the selected workflow. Users remain responsible for consent, access controls, and local retention.

See [Database schema](DATABASE_SCHEMA.md), [Dataset policy](DATASET_REPORT.md), and [Known limitations](KNOWN_LIMITATIONS.md).
