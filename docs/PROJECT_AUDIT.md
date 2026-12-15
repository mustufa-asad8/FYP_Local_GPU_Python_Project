# Technical Project Review

**Review date:** 2026-12-15
**Scope:** Tracked source, configuration, tests, and project documentation. Local image datasets, model weights, and generated outputs are excluded from Git and were not treated as reproducible evidence.

## Executive assessment

The project is a coherent, locally runnable prototype for the report’s **AI-Driven Facial Biometric Security Framework for Authentication, Deepfake Detection, and Anti-Spoofing**. Its two product surfaces are a Streamlit workbench for recognition experiments and a FastAPI dashboard prototype for consent-aware registration and layered authentication. Its strongest engineering decisions are the modular pipeline, dynamic folder-based dataset handling, explicit threshold calibration, machine-readable outputs, and fail-closed handling of unavailable dashboard checks.

The principal weakness is **evaluation maturity, not lack of source code**. The repository does not establish independent recognition generalization, PAD/deepfake effectiveness, certified liveness, demographic performance, or production readiness. A defensible final-year project should present the implementation as a working research platform and make the experimental protocol and evidence the next deliverable.

## Verified implementation strengths

- The primary `main.py` entry point routes research CLI commands and the FastAPI dashboard.
- The recognition workflow supports face detection, normalized embeddings, claimed-identity verification, open-set identification, threshold calibration, and held-out experiment reporting.
- The Streamlit app provides enrollment, verification, identification, dataset experiments, saved reports, and a labelled session-only showcase.
- The FastAPI path includes consent metadata, SQLite participant and embedding records, event logging, and layered decision handling.
- Missing required dashboard authenticity models do not silently become successful checks.
- Optional PAD/deepfake classifiers and ArcFace fine-tuning have code paths, but source availability is not trained-model or test-set evidence.
- The checked-in test suite passed **65 tests, with 1 skipped**, on 2026-12-15. This validates software behavior covered by tests, not biometric accuracy or attack resistance.
- Dataset images, local databases, outputs, and checkpoints are excluded from source control.

## Alignment with the mid-year report

The report defines seven objectives: catalogue vulnerabilities; develop PAD; implement behavioral liveness; detect deepfakes; evaluate defined attack scenarios; generate security assessments and risk scores; and integrate independent verification layers. It also sets out six methodology phases, from literature review and requirements through deployment and documentation. These are the FYP’s governing scope, not a record that the work is fully completed.

The repository provides working recognition experiments, an experimental PAD/deepfake training path, a head-turn challenge, a blink utility, a preliminary risk heuristic, evidence-based report generation, and a fail-closed dashboard integration path. Important gaps remain: no trained PAD/deepfake checkpoints or corresponding labeled datasets are supplied; blink evidence is not connected to the dashboard decision; head motion is replay-susceptible; the anomaly utility is not integrated as a validated signal; and no controlled, held-out evaluation establishes attack resistance or calibration. The literature-review findings in the report must not be presented as results from this implementation.

Dataset names must remain precise: CASIA-WebFace is an identity-recognition dataset and is not the report’s candidate PAD dataset CASIA-FASD. Other report-named candidates (Replay-Attack, OULU-NPU/SiW, FaceForensics++, Celeb-DF v2, and UniAttackData+) are not included or shown as evaluated by the repository.

## GUI and landing-page assessment

The Streamlit landing page was reviewed in a live browser in both light and dark themes. At the desktop viewport, the five task cards now use consistent card surfaces, equal heights, aligned actions, and a centered two-card second row. At 900px the task grid reflows to two columns; at 600px it becomes one column. Browser measurements showed no horizontal page overflow at either narrower viewport.

The landing page identifies the FYP research scope, distinguishes real workspace counts from simulated showcase data, explains the empty enrollment state, and exposes direct actions for enrollment, verification, identification, dataset experiments, and reports. Theme-specific colors are applied to card surfaces and radio accents, while heading-link decorations are hidden to reduce visual clutter. This is a focused landing-page review, not a complete accessibility or visual audit of every page and browser.

## Material limitations and risks

### 1. Recognition evaluation can overstate generalization

The dynamic split is image-level. Related captures of the same person, session, or burst may cross partitions. Validation-selected thresholds and test metrics are only credible when the partitioning protocol prevents this leakage and the test set is genuinely held out.

**Required improvement:** define a participant/session manifest; create subject-disjoint or session-disjoint partitions appropriate to the claim; report the number of people, sessions, images, valid detections, and comparison pairs in each split.

### 2. PAD and deepfake effectiveness is unproven

Training and inference code exists, but no labelled PAD/deepfake dataset or trained checkpoint is distributed. The movement proxy is replay-susceptible. Recognition-only results cannot support a claim of spoof or deepfake detection.

**Required improvement:** collect or obtain licensed, consented data with attack categories and subject/video-disjoint splits; train and calibrate the detectors; report per-class confusion counts and suitable APCER/BPCER/ACER-style measures; test the integrated path on controlled scenarios.

### 3. Dataset provenance is external to this repository

The repository does not contain face images. Local datasets are intentionally ignored by Git, so a reviewer cannot reproduce a dataset inventory from this checkout alone. Dataset licenses, participant consent, preprocessing and exclusions need a local manifest that does not expose identity or biometric information.

**Required improvement:** record source, license/permission, collection protocol, consent basis, preprocessing, exclusions, and split identifiers in a privacy-preserving experiment manifest.

### 4. Security and privacy remain prototype-level

Biometric embeddings are sensitive. The SQLite database is not encrypted at rest. The motion proxy is not a challenge-response protocol, and a locally secured API does not amount to a production security review.

**Required improvement:** document retention/deletion policy, access controls, backup handling, threat model, and controlled deployment boundary. Keep the service on loopback or an appropriately protected private network.

### 5. Reproducibility and model provenance need strengthening

Face-model weights may be obtained separately; GPU providers and PyTorch/ONNX packages are hardware-sensitive. The project does not establish that a specific GPU configuration or end-to-end inference latency has been validated across machines.

**Required improvement:** archive experiment configuration, package/runtime versions, model identifiers and hashes, provider, device, random seed, dataset manifest version, and output reports for each run.

### 6. Fairness and operational performance are not established

No demographic error analysis, cross-dataset evaluation, real-camera operating study, or end-to-end latency/throughput benchmark is part of the checked-in evidence.

**Required improvement:** only conduct subgroup analysis where lawful, consented, and statistically supportable; disclose sample limitations; measure latency on the target device and camera path.

## Prioritized FYP completion plan

1. **Freeze the research question and protocol.** Specify whether the primary experiment is verification, identification, or layered authentication; define the target population, attack scenarios, metrics, and success criteria before collecting test results.
2. **Create auditable, leakage-resistant data partitions.** Confirm consent and licenses; separate subjects/sessions/videos across train, validation, and test; publish a non-identifying manifest and inventory.
3. **Establish a recognition baseline.** Run the existing pipeline, select thresholds only on validation data, and preserve the generated test report and run configuration.
4. **Evaluate PAD/deepfake only when data and weights exist.** Use held-out attack categories, report per-class errors, and clearly separate detector-only results from the integrated pipeline.
5. **Strengthen the liveness experiment.** Replace or explicitly bound the movement proxy; evaluate replay and other presentation attacks under a controlled protocol.
6. **Complete system-level evaluation.** Measure end-to-end latency, unknown-person rejection, failure/inconclusive behavior, and persistence across restarts; record hardware/runtime details.
7. **Finalize the academic report.** Cite primary methods and dataset terms, distinguish software verification from biometric evaluation, include threats to validity, and state limits without unsupported completion percentages.

## Technical disposition

The codebase is suitable as the foundation for a final-year research demonstration and controlled experiments. It is not yet evidence for a secure or generally accurate biometric product. The strongest final presentation will pair the implemented system with a reproducible, ethically approved evaluation and report measured results—not simulated showcase values or historical scores without their original data and protocol.
