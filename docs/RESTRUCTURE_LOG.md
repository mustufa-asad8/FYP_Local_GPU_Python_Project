# Restructure Log

**Log date:** 2026-12-12

No existing source files were moved or deleted during the initial audit. The current architecture is retained and compatibility launchers remain to avoid breaking existing workflows.

## Retained

- `main.py` retained as the primary entry point.
- `fyp_biometric/` retained as the application package.
- `FYP_End_to_End.py` retained for backward-compatible commands.
- `train_arcface.py` retained as a separate optional ArcFace experiment.
- `dashboard_app.py` retained as a compatibility dashboard launcher.
- `datasets/train` retained unchanged; it contains the historical 1,687-image recognition inventory.
- `CASIA_WebFace_All_Images` moved to `datasets/casia_webface` as a person-wise recognition dataset without changing identity or image filenames.
- `reference/original_notebook_saved_results.json` retained unchanged.
- `.venv/`, caches, temporary files, and virtual-environment internals are not application source and should remain excluded from distribution.

## Added

- `docs/PROJECT_AUDIT.md`
- `docs/PROGRESS_TRACKER.md`
- `docs/RESTRUCTURE_LOG.md`

## Deferred reorganizations

- Moving recognition files under a deeper package structure is deferred until functionality is independently verified.
- Separating PAD/deepfake datasets from recognition datasets is partially reflected in the existing layout but no files were moved.
- Consolidating compatibility launchers is deferred to prevent breaking historical commands.
- Removing obsolete code is deferred because usage and reference evidence must be checked in a Git-aware or semantic analysis pass.
