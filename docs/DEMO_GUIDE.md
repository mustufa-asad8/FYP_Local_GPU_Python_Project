# Demonstration Guide

## 1. Validate the local environment

```powershell
.\.venv\Scripts\python.exe main.py doctor
.\.venv\Scripts\python.exe -m pytest -q
```

Confirm model/provider availability on the machine where the demonstration will run. A provider listed by the diagnostic command does not prove that inference used it.

## 2. Demonstrate the Streamlit workbench

```powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Walk through the workspace:

1. **Enrollment:** add authorized sample images or capture with the local webcam.
2. **Verify:** compare a probe image to a claimed enrolled identity.
3. **Identify:** search enrolled templates and inspect unknown rejection.
4. **Dataset lab:** run an actual experiment against an authorized identity-folder dataset.
5. **Reports:** inspect saved outputs and their run context.

For a UI-only walkthrough, select **Run / refresh showcase**. The interface labels these examples as simulated; they do not run the model or create real enrollment and report artifacts. Exit showcase mode before demonstrating real workflows.

## 3. Run a real dataset experiment

Use an authorized dataset, a fresh output directory, and the same command/configuration that will be described in the report:

```powershell
.\.venv\Scripts\python.exe main.py run-dynamic `
  --dataset datasets\custom_faces `
  --out outputs\custom_faces_run_01
```

Explain the split protocol, threshold selection, confusion counts, metrics, and limitations. The default workflow is image-level; do not describe it as session- or subject-disjoint without independently enforcing those conditions.

## 4. Demonstrate the FastAPI prototype

```powershell
.\.venv\Scripts\python.exe main.py dashboard
```

Open `http://127.0.0.1:8000`. Use only consenting participants. If PAD/deepfake models are unavailable, explain that authentication is intentionally inconclusive rather than presenting that as successful anti-spoofing.

## 5. Demonstration integrity

- Label simulated showcase material as simulated every time it appears.
- Do not substitute showcase metrics for actual model results.
- Do not claim photo/replay/deepfake rejection without the corresponding controlled test and trained detector.
- Do not expose the local dashboard, database, participant images, embeddings, or API credentials.
- Keep the generated run report and the exact protocol available for examiner questions.
