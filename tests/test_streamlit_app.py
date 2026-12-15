"""Smoke tests for the local Streamlit research application."""

from pathlib import Path
import os

from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).resolve().parents[1] / "streamlit_app.py"


def test_all_streamlit_pages_render_without_errors():
    app = AppTest.from_file(APP_PATH).run(timeout=20)
    assert not app.exception

    for page, title in (
        ("Home", "AI-Driven Facial Biometric Security Framework"),
        ("Enroll", "Enroll a person"),
        ("Verify", "Verify an identity"),
        ("Identify", "Identify a face"),
        ("Dataset lab", "Dataset lab"),
        ("Reports", "Reports"),
    ):
        app.sidebar.radio[0].set_value(page)
        app.run(timeout=20)
        assert not app.exception
        assert [item.value for item in app.title] == [title]


def test_home_enrollment_action_opens_enrollment_page():
    app = AppTest.from_file(APP_PATH).run(timeout=20)

    next(button for button in app.button if button.label == "Open enrollment").click()
    app.run(timeout=20)

    assert not app.exception
    assert [item.value for item in app.title] == ["Enroll a person"]


def test_home_introduces_research_scope_and_task_actions():
    app = AppTest.from_file(APP_PATH).run(timeout=20)

    assert not app.exception
    markdown = "\n".join(item.value for item in app.markdown)
    assert "FINAL-YEAR RESEARCH PROJECT" in markdown
    assert "for Authentication, Deepfake Detection, and Anti-Spoofing" in markdown
    assert "Project objectives and current implementation status" in {
        item.label for item in app.get("expander")
    }
    assert "CASIA-FASD" in markdown
    assert "different from CASIA-WebFace" in markdown
    assert {button.label for button in app.button} >= {
        "Open enrollment",
        "Open verification",
        "Open identification",
        "Open dataset lab",
        "Open reports",
    }


def test_subpage_home_button_returns_to_home():
    app = AppTest.from_file(APP_PATH).run(timeout=20)
    app.sidebar.radio[0].set_value("Reports")
    app.run(timeout=20)

    assert any("workspace-breadcrumb" in item.value for item in app.markdown)
    assert any("Workspace" in item.value and "Reports" in item.value for item in app.markdown)

    next(button for button in app.button if button.label == "← Home").click()
    app.run(timeout=20)

    assert not app.exception
    assert [item.value for item in app.title] == [
        "AI-Driven Facial Biometric Security Framework"
    ]


def test_empty_verification_and_identification_states_link_to_enrollment():
    app = AppTest.from_file(APP_PATH).run(timeout=20)

    for page, title in (
        ("Verify", "Verify an identity"),
        ("Identify", "Identify a face"),
    ):
        app.sidebar.radio[0].set_value(page)
        app.run(timeout=20)
        assert [item.value for item in app.title] == [title]

        next(button for button in app.button if button.label == "Enroll a person").click()
        app.run(timeout=20)
        assert [item.value for item in app.title] == ["Enroll a person"]


def test_empty_reports_state_links_to_dataset_lab():
    app = AppTest.from_file(APP_PATH).run(timeout=20)
    app.sidebar.radio[0].set_value("Reports")
    app.run(timeout=20)

    if any(item.label == "Experiment" for item in app.get("selectbox")):
        return

    next(button for button in app.button if button.label == "Start an experiment").click()
    app.run(timeout=20)
    assert not app.exception
    assert [item.value for item in app.title] == ["Dataset lab"]


def test_report_displays_verification_metrics_and_confusion_matrix(tmp_path):
    report_script = f"""
from pathlib import Path
from streamlit_app import render_report

render_report(
    {{
        "dataset_identity_count": 2,
        "dataset_images_count": 8,
        "enrolled_identity_count": 2,
        "scenarios": {{
            "genuine": {{"evaluated": 2, "accepted": 1}},
            "impostor": {{"evaluated": 2, "accepted": 1}},
        }},
        "calibration": {{}},
    }},
    Path({str(tmp_path)!r}),
)
"""
    app = AppTest.from_string(report_script).run(timeout=20)

    assert not app.exception
    assert any("Held-out verification performance" in item.value for item in app.subheader)
    assert {item.label for item in app.metric} >= {
        "Accuracy",
        "Precision",
        "Recall / sensitivity",
        "Specificity",
        "F1 score",
        "Balanced accuracy",
        "False acceptance rate (FAR)",
        "False rejection rate (FRR)",
    }
    assert len(app.dataframe) == 1


def test_enrollment_offers_uploaded_images_and_live_camera():
    app = AppTest.from_file(APP_PATH).run(timeout=20)
    app.sidebar.radio[0].set_value("Enroll")
    app.run(timeout=20)

    assert not app.exception
    assert [tab.label for tab in app.tabs] == ["Upload photos", "Live camera"]
    assert [upload.label for upload in app.get("file_uploader")] == ["Select one or more face images"]
    assert [camera.label for camera in app.get("camera_input")] == ["Live camera preview and capture"]


def test_dataset_lab_offers_only_populated_builtin_datasets():
    app = AppTest.from_file(APP_PATH).run(timeout=20)
    app.sidebar.radio[0].set_value("Dataset lab")
    app.run(timeout=20)

    dataset_picker = next(item for item in app.selectbox if item.label == "Dataset")
    assert dataset_picker.options == ["Existing training set", "CASIA-WebFace"]
    assert next(item for item in app.text_input if item.label == "Custom dataset root").placeholder == "datasets/custom_faces"


def test_gpu_choice_is_visible_even_without_cuda_provider():
    app = AppTest.from_file(APP_PATH).run(timeout=20)

    device_picker = app.sidebar.radio[1]
    assert "CPU" in device_picker.options
    assert "NVIDIA GPU (CUDA)" in device_picker.options
    if os.name == "nt":
        assert "Intel / DirectML GPU" in device_picker.options


def test_theme_button_toggles_and_persists_across_page_navigation():
    app = AppTest.from_file(APP_PATH).run(timeout=20)

    assert app.session_state["theme"] == "dark"
    dark_styles = "\n".join(item.value for item in app.markdown)
    assert "accent-color: #b1a5ff" in dark_styles
    assert "background: #171b29" in dark_styles
    assert next(button for button in app.sidebar.button if "light mode" in button.label)
    next(button for button in app.sidebar.button if "light mode" in button.label).click()
    app.run(timeout=20)
    assert app.session_state["theme"] == "light"
    assert app.query_params["theme"] == "light"
    light_styles = "\n".join(item.value for item in app.markdown)
    assert "accent-color: #7058e8" in light_styles
    assert "background: #ffffff" in light_styles
    assert next(button for button in app.sidebar.button if "dark mode" in button.label)

    app.sidebar.radio[0].set_value("Enroll")
    app.run(timeout=20)
    assert app.session_state["theme"] == "light"
    assert not app.exception


def test_showcase_walkthrough_covers_all_pages_without_saving_demo_data(tmp_path):
    script = f"""
from pathlib import Path
import streamlit_app

streamlit_app.PROJECT_ROOT = Path({str(tmp_path)!r})
streamlit_app.ENROLLMENT_DB_PATH = streamlit_app.PROJECT_ROOT / "outputs" / "enrollments.npz"
streamlit_app.RUNS_ROOT = streamlit_app.PROJECT_ROOT / "outputs" / "runs"
streamlit_app.main()
"""
    app = AppTest.from_string(script).run(timeout=20)
    next(button for button in app.sidebar.button if button.label == "Run / refresh showcase").click()
    app.run(timeout=20)
    assert app.session_state["showcase_run"]["run_number"] == 1
    assert app.query_params["showcase"] == "1"

    for page, showcase_section in (
        ("Home", "Showcase run snapshot · simulated"),
        ("Enroll", "Showcase enrollment · simulated"),
        ("Verify", "Showcase verification · simulated"),
        ("Identify", "Showcase identification · simulated"),
        ("Dataset lab", "Showcase experiment · simulated"),
        ("Reports", "Showcase report · simulated, not model output"),
    ):
        app.sidebar.radio[0].set_value(page)
        app.run(timeout=20)
        assert not app.exception
        assert any(showcase_section in item.value for item in app.subheader)
        assert any("SIMULATED SHOWCASE" in item.value for item in app.info)

    app.sidebar.radio[0].set_value("Verify")
    app.run(timeout=20)
    assert any(item.label == "Sample decision" and item.value == "Accepted" for item in app.metric)
    app.sidebar.radio[0].set_value("Reports")
    app.run(timeout=20)
    assert any(item.label == "F1 score" for item in app.metric)
    assert not (tmp_path / "outputs" / "enrollments.npz").exists()
    assert not (tmp_path / "outputs" / "runs").exists()

    next(button for button in app.sidebar.button if button.label == "Run / refresh showcase").click()
    app.run(timeout=20)
    assert app.session_state["showcase_run"]["run_number"] == 2
    next(button for button in app.sidebar.button if button.label == "Exit showcase").click()
    app.run(timeout=20)
    assert app.session_state["showcase_run"] is None
    assert "showcase" not in app.query_params
    assert not (tmp_path / "outputs" / "enrollments.npz").exists()
    assert not (tmp_path / "outputs" / "runs").exists()


def test_showcase_url_opens_simulated_walkthrough():
    app = AppTest.from_file(APP_PATH)
    app.query_params["showcase"] = "1"
    app.run(timeout=20)

    assert not app.exception
    assert app.session_state["showcase_run"]["run_number"] == 1
    assert any("SIMULATED SHOWCASE" in item.value for item in app.info)


def test_light_theme_controls_use_transparent_surfaces_and_soft_focus_border():
    app = AppTest.from_file(APP_PATH).run(timeout=20)
    app.session_state["theme"] = "light"
    app.run(timeout=20)

    stylesheet = next(
        item.value for item in app.markdown
        if "stTextInputRootElement" in item.value
    )
    assert "background: transparent !important;" in stylesheet
    assert "border: 1px solid rgba(112, 88, 232, .25) !important;" in stylesheet
    assert "outline: none !important;" in stylesheet
    assert "border-color: #7058e8 !important;" in stylesheet
    assert '[data-testid="stMain"] button[data-testid^="stBaseButton"]' in stylesheet
    assert '[data-testid="stSidebar"] button[data-testid^="stBaseButton"]' in stylesheet
    assert '[data-testid="stMain"] [data-testid="stCameraInputButton"]' in stylesheet
    assert "__CONTROL_SURFACE__" not in stylesheet
    assert "background: #ffffff !important;" in stylesheet
    assert "background-color: #ffffff !important;" in stylesheet
    assert '[data-testid="stRadioOption"]' in stylesheet
    assert '[data-testid="stRadioOption"]:hover' in stylesheet
    assert '[data-testid="stElementContainer"]:has([data-testid="stRadio"])' in stylesheet
    assert '[data-testid="stRadioGroup"]' in stylesheet
    assert "min-height: 36px !important;" in stylesheet
    assert "padding: 6px 10px !important;" in stylesheet
    assert "width: 100% !important;" in stylesheet
    assert '[data-testid="stRadioOption"][data-selected="true"]' in stylesheet
    assert '[data-testid="stJson"] .react-json-view' in stylesheet
    assert "background: #ffffff !important;" in stylesheet
    assert "background-color: transparent !important;" in stylesheet
    assert "--table-surface: #ffffff;" in stylesheet
    assert "--table-border: rgba(112, 88, 232, .4);" in stylesheet
    assert "--table-cell-border: rgba(112, 88, 232, .32);" in stylesheet
    assert '[data-testid="stDataFrame"] {' in stylesheet
    assert '[data-testid="stTable"] table' in stylesheet
    assert '[data-testid="stTable"] td' in stylesheet
    assert ".stDataFrameGlideDataEditor" in stylesheet
    assert "--gdg-bg-cell: var(--table-surface) !important;" in stylesheet
    assert "--gdg-bg-header: var(--table-surface) !important;" in stylesheet
    assert "--gdg-border-color: var(--table-border) !important;" in stylesheet
    assert ".stDataFrameResizable" in stylesheet
    assert "border: 0 !important;" in stylesheet
    assert "filter: invert(1) hue-rotate(180deg) brightness(1.1);" in stylesheet


def test_dark_theme_uses_matching_radio_and_button_layout_with_dark_colors():
    app = AppTest.from_file(APP_PATH).run(timeout=20)
    stylesheet = next(
        item.value for item in app.markdown
        if "color-scheme: dark" in item.value
    )

    assert "background: #202a49 !important;" in stylesheet
    assert "background: #29365d !important;" in stylesheet
    assert "color: #f3f5ff !important;" in stylesheet
    assert "border-radius: .65rem !important;" in stylesheet
    assert "min-height: 36px !important;" in stylesheet
    assert "padding: 6px 10px !important;" in stylesheet
