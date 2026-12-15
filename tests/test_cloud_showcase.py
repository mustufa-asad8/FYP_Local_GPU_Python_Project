"""Tests for the public showcase-only Streamlit deployment entry point."""

from pathlib import Path

from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).resolve().parents[1] / "cloud_showcase.py"


def test_public_showcase_pages_render_without_errors():
    app = AppTest.from_file(APP_PATH).run(timeout=20)
    assert not app.exception
    assert [item.value for item in app.title] == ["AI-Driven Facial Biometric Security"]
    assert any("Authentication, Deepfake Detection, and Anti-Spoofing" in item.value for item in app.subheader)
    assert any("Simulated evaluation demo" in item.value for item in app.warning)

    for page in ("Enrollment", "Verification", "Dataset experiment", "Reports"):
        app.sidebar.radio[0].set_value(page)
        app.run(timeout=20)
        assert not app.exception


def test_public_showcase_has_no_biometric_upload_or_camera_inputs():
    app = AppTest.from_file(APP_PATH).run(timeout=20)

    assert not app.get("file_uploader")
    assert not app.get("camera_input")
