"""Tests for the public Streamlit Cloud entry point."""

from pathlib import Path

from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).resolve().parents[1] / "cloud_showcase.py"


def test_cloud_entrypoint_runs_the_full_workbench():
    app = AppTest.from_file(APP_PATH).run(timeout=30)
    assert not app.exception
    assert [item.value for item in app.title] == [
        "AI-Driven Facial Biometric Security Framework"
    ]

    for page in ("Home", "Enroll", "Verify", "Identify", "Dataset lab", "Reports"):
        app.sidebar.radio[0].set_value(page)
        app.run(timeout=30)
        assert not app.exception


def test_cloud_entrypoint_exposes_the_same_workspace_controls():
    app = AppTest.from_file(APP_PATH).run(timeout=30)

    sidebar_labels = {item.label for item in app.sidebar.radio}
    assert "Workspace" in sidebar_labels
    assert "Inference device" in sidebar_labels
