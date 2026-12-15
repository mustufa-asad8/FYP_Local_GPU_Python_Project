"""Local Streamlit application for the facial-biometrics research project."""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path

try:
    import cv2
except ImportError:
    cv2 = None

import numpy as np

try:
    import onnxruntime as ort
except ImportError:
    ort = None

import streamlit as st

from fyp_biometric.core import (
    EnrollmentDB,
    FaceEngine,
    RESEARCH_REFERENCE_THRESHOLD,
)
from fyp_biometric.data import discover_identity_dataset
from fyp_biometric.evaluation import binary_verification_metrics
from fyp_biometric.recognition import run_dynamic_recognition


PROJECT_ROOT = Path(__file__).resolve().parent
ENROLLMENT_DB_PATH = PROJECT_ROOT / "outputs" / "streamlit_enrollment.npz"
RUNS_ROOT = PROJECT_ROOT / "outputs" / "streamlit_runs"
DATASET_OPTIONS = {
    "Existing training set": "datasets/train",
    "CASIA-WebFace": "datasets/casia_webface",
}
SHOWCASE_IDENTITIES = [
    {"Identity": "demo_subject_001", "Templates": 3},
    {"Identity": "demo_subject_002", "Templates": 2},
    {"Identity": "demo_subject_003", "Templates": 3},
]
SHOWCASE_DATASET = [
    {"Identity": "demo_subject_001", "Images": 12},
    {"Identity": "demo_subject_002", "Images": 12},
    {"Identity": "demo_subject_003", "Images": 12},
]
SHOWCASE_SCENARIOS = {
    "genuine": {"evaluated": 20, "accepted": 18},
    "impostor": {"evaluated": 20, "accepted": 1},
}
PAGES = [
    "Home",
    "Enroll",
    "Verify",
    "Identify",
    "Dataset lab",
    "Reports",
]


@st.cache_resource
def get_face_engine(device: str) -> FaceEngine:
    """Keep the face model loaded between Streamlit reruns."""
    if device == "DirectML":
        return FaceEngine(use_directml=True)
    return FaceEngine(use_gpu=device == "CUDA")


def project_path(value: str) -> Path:
    """Resolve relative user-entered paths from the project root."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def navigate_to(page: str) -> None:
    """Set the requested page before Streamlit reruns the navigation widget."""
    st.session_state["active_page"] = page


def start_showcase_run() -> None:
    """Load or refresh an explicitly simulated, session-only walkthrough."""
    previous = st.session_state.get("showcase_run")
    run_number = previous["run_number"] + 1 if previous else 1
    st.session_state["showcase_run"] = {
        "run_number": run_number,
        "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    st.query_params["showcase"] = "1"


def clear_showcase_run() -> None:
    """Remove showcase state without touching actual enrollments or reports."""
    st.session_state["showcase_run"] = None
    if "showcase" in st.query_params:
        del st.query_params["showcase"]


def get_showcase_run() -> dict | None:
    """Return the active walkthrough state, initializing from its shareable URL."""
    if "showcase_run" not in st.session_state:
        if st.query_params.get("showcase") == "1":
            st.session_state["showcase_run"] = {
                "run_number": 1,
                "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            }
        else:
            st.session_state["showcase_run"] = None
    return st.session_state["showcase_run"]


def show_showcase_notice(showcase: dict) -> None:
    """Clearly distinguish simulated walkthrough output from real model results."""
    st.info(
        f"**SIMULATED SHOWCASE · Run {showcase['run_number']} · "
        f"updated {showcase['updated_at']}**  \n"
        "Illustrative sample data only. No face model was run and no images, "
        "identity templates, or experiment files were saved."
    )


def render_showcase_metrics() -> dict:
    """Display fixture metrics and confusion counts marked as simulated."""
    metrics = binary_verification_metrics(SHOWCASE_SCENARIOS)
    labels = [
        ("Accuracy", "accuracy"),
        ("Precision", "precision"),
        ("Recall / sensitivity", "recall"),
        ("Specificity", "specificity"),
        ("F1 score", "f1_score"),
        ("Balanced accuracy", "balanced_accuracy"),
        ("False acceptance rate (FAR)", "false_acceptance_rate"),
        ("False rejection rate (FRR)", "false_rejection_rate"),
    ]
    for offset in range(0, len(labels), 4):
        columns = st.columns(4)
        for column, (label, key) in zip(columns, labels[offset:offset + 4]):
            value = metrics[key]
            column.metric(label, f"{value:.3f}" if value is not None else "N/A")

    counts = metrics["counts"]
    st.dataframe(
        [
            {
                "Actual": "Genuine",
                "Accepted (TP)": f'{counts["true_positive"]:,}',
                "Rejected (FN)": f'{counts["false_negative"]:,}',
            },
            {
                "Actual": "Impostor",
                "Accepted (FP)": f'{counts["false_positive"]:,}',
                "Rejected (TN)": f'{counts["true_negative"]:,}',
            },
        ],
        use_container_width=True,
        hide_index=True,
    )
    return metrics


def show_empty_state(message: str, action_label: str, target_page: str) -> None:
    """Explain why a page has no content and offer its next useful action."""
    st.info(message)
    st.button(
        action_label,
        key=f"empty_state_{target_page}",
        type="primary",
        on_click=navigate_to,
        args=(target_page,),
    )


def toggle_theme() -> None:
    """Switch the current browser session between light and dark styling."""
    theme = (
        "light" if st.session_state.get("theme", "dark") == "dark" else "dark"
    )
    st.session_state["theme"] = theme
    st.query_params["theme"] = theme


def get_enrollment_db() -> EnrollmentDB:
    """Load the app's local template store."""
    return EnrollmentDB(ENROLLMENT_DB_PATH)


def decode_upload(uploaded_file) -> np.ndarray:
    """Decode an uploaded image into OpenCV BGR pixels."""
    if cv2 is None:
        raise RuntimeError("OpenCV is unavailable in this deployment runtime.")
    image = cv2.imdecode(np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read uploaded image: {uploaded_file.name}")
    return image


def show_face_engine_controls() -> str:
    """Expose available runtime backends without hiding unavailable GPU options."""
    providers = ort.get_available_providers() if ort is not None else []
    cuda_available = "CUDAExecutionProvider" in providers
    directml_available = "DmlExecutionProvider" in providers
    options = ["CPU"]
    if os.name == "nt":
        options.append("Intel / DirectML GPU")
    options.append("NVIDIA GPU (CUDA)")
    if directml_available:
        default = "Intel / DirectML GPU"
    elif cuda_available:
        default = "NVIDIA GPU (CUDA)"
    else:
        default = "CPU"
    selected_device = st.sidebar.radio(
        "Inference device",
        options,
        index=options.index(default),
    )
    if selected_device == "CPU":
        st.sidebar.info("CPU inference selected.")
    elif selected_device == "Intel / DirectML GPU" and directml_available:
        st.sidebar.success("ONNX DirectML provider is available.")
    elif selected_device == "NVIDIA GPU (CUDA)" and cuda_available:
        st.sidebar.success("ONNX CUDA provider is available.")
    elif selected_device == "Intel / DirectML GPU":
        st.sidebar.error(
            "DirectML is selected, but ONNX Runtime has no DmlExecutionProvider. "
            "On Windows, install the project's DirectML extra, then restart the app."
        )
    else:
        st.sidebar.error(
            "CUDA is selected, but ONNX Runtime has no CUDAExecutionProvider. "
            "Install a compatible onnxruntime-gpu build and NVIDIA CUDA/cuDNN drivers."
        )
    return (
        "DirectML" if selected_device == "Intel / DirectML GPU" else
        "CUDA" if selected_device == "NVIDIA GPU (CUDA)" else
        "CPU"
    )


def show_home(device: str) -> None:
    """Render a task-oriented home screen with the current local state."""
    db = get_enrollment_db()
    identity_count = len(db.entries)
    template_count = sum(len(vectors) for vectors in db.entries.values())
    available_datasets = sum(project_path(path).is_dir() for path in DATASET_OPTIONS.values())
    run_count = sum(1 for path in RUNS_ROOT.iterdir() if path.is_dir()) if RUNS_ROOT.is_dir() else 0
    showcase = get_showcase_run()

    st.title("AI-Driven Facial Biometric Security Framework")
    st.markdown(
        """
        <div class="hero">
            <div class="hero-kicker">FINAL-YEAR RESEARCH PROJECT · LOCAL WORKSPACE</div>
            <div class="hero-title">for Authentication, Deepfake Detection, and Anti-Spoofing</div>
            <div class="hero-copy">
                A layered research framework for assessing facial-authentication security
                through identity verification, presentation-attack detection, behavioral
                liveness, deepfake analysis, and transparent reporting.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.expander("Project objectives and current implementation status"):
        st.markdown(
            """
            The project follows the seven objectives in the mid-year report. These statuses
            describe the local code and available evidence; they are not claims of measured
            security effectiveness.

            - **Vulnerability study:** the report documents a review of 25 studies. The
              application does not scan or test third-party authentication systems.
            - **Presentation-attack detection:** training and evaluation code exists, but
              no labeled PAD dataset or trained checkpoint is supplied.
            - **Behavioral liveness:** a temporal head-turn challenge is integrated in the
              dashboard and blink analysis has a utility; neither is validated against
              replay attacks, and the dashboard does not use blink evidence.
            - **Deepfake detection:** classifier training and evaluation code exists, but
              no labeled deepfake dataset or trained checkpoint is supplied.
            - **Robustness evaluation:** recognition and detector evaluation workflows
              exist; controlled, held-out attack-scenario results are not established.
            - **Security reports and risk scores:** evidence-based reports and a
              factor-based score are implemented; the score is a preliminary heuristic,
              not a calibrated probability.
            - **Layer integration:** the local dashboard combines identity checks with
              configured PAD, deepfake, and motion checks, and fails closed when evidence
              is missing. This prototype has not established end-to-end attack resistance.

            The report names CASIA-FASD as a candidate presentation-attack dataset. It is
            different from CASIA-WebFace, which is an identity-recognition dataset.
            """
        )
    if showcase:
        st.subheader("Showcase run snapshot · simulated")
        demo_metrics = st.columns(4)
        demo_metrics[0].metric("Sample identities", len(SHOWCASE_IDENTITIES))
        demo_metrics[1].metric(
            "Sample templates",
            sum(identity["Templates"] for identity in SHOWCASE_IDENTITIES),
        )
        demo_metrics[2].metric(
            "Sample dataset images",
            sum(identity["Images"] for identity in SHOWCASE_DATASET),
        )
        demo_metrics[3].metric("Showcase run", showcase["run_number"])
        st.caption(
            "These are walkthrough fixtures only. The real local workspace below "
            "remains unchanged."
        )
        st.subheader("Actual local workspace")
    else:
        st.caption(
            "The local workbench supports the framework’s recognition and evaluation "
            "workflows. PAD, deepfake, and liveness performance must be established "
            "separately with authorized data and held-out experiments."
        )
    metrics = st.columns(4)
    metrics[0].metric("Enrolled identities", identity_count)
    metrics[1].metric("Face templates", template_count)
    metrics[2].metric("Datasets available", available_datasets)
    metrics[3].metric("Saved experiment runs", run_count)
    if not identity_count and not showcase:
        st.info(
            "No local identities are enrolled yet. Add consented images to begin a "
            "real workflow, or run the labelled showcase for a simulated walkthrough."
        )
    st.divider()

    st.subheader("Choose a task")
    tasks = (
        ("Enroll a person", "Add consented face images to the local template store.", "Enroll", "Open enrollment"),
        ("Verify a claim", "Compare a probe image with one claimed identity and its threshold.", "Verify", "Open verification"),
        ("Identify a face", "Search enrolled templates and reject below-threshold matches.", "Identify", "Open identification"),
        ("Dataset experiment", "Inspect a dataset and run a calibrated, held-out recognition experiment.", "Dataset lab", "Open dataset lab"),
        ("Review reports", "Inspect saved experiment summaries, metrics, and confusion counts.", "Reports", "Open reports"),
    )

    def render_task_card(column, task: tuple[str, str, str, str]) -> None:
        title, description, page, action_label = task
        with column:
            with st.container(
                border=True,
                key=f"home-task-card-{page.lower().replace(' ', '-')}",
            ):
                st.markdown(f"#### {title}")
                st.write(description)
                st.button(
                    action_label,
                    key=f"home_{page}",
                    use_container_width=True,
                    on_click=navigate_to,
                    args=(page,),
                )

    first_row = st.columns(3, gap="medium")
    for column, task in zip(first_row, tasks[:3]):
        render_task_card(column, task)
    second_row = st.columns([1, 2, 2, 1], gap="medium")
    for column, task in zip(second_row[1:3], tasks[3:]):
        render_task_card(column, task)

    st.divider()
    left, right = st.columns(2, gap="medium")
    with left:
        with st.container(border=True):
            st.markdown("#### Research scope")
            st.write(
                "The workbench evaluates face matching. It does not establish "
                "presentation-attack resistance or secure liveness."
            )
    with right:
        with st.container(border=True):
            st.markdown("#### Evidence and runtime")
            st.write(f"Inference device: {device}")
            st.write(
                "Use consented data and validation-selected thresholds. "
                "Image-level splits do not establish subject/session independence."
            )
            st.caption(
                f"Local template store: {ENROLLMENT_DB_PATH.relative_to(PROJECT_ROOT)}"
            )


def show_enroll(device: str) -> None:
    """Enroll one person from uploaded images and/or webcam captures."""
    st.title("Enroll a person")
    if cv2 is None:
        st.error("Image processing is unavailable in this cloud runtime. Use the local GPU workbench for real enrollment and verification.")
        show_empty_state("The deployed cloud UI cannot process facial images in this runtime.", "Dataset lab", "Dataset lab")
        return
    st.write("Add face photos from files, your camera, or both in the same enrollment.")
    st.info(
        "Images are processed locally. Only face templates are stored; source photos "
        "are not written to disk."
    )
    if get_showcase_run():
        st.subheader("Showcase enrollment · simulated")
        st.success(
            "Sample enrollment completed for demo_subject_001: 3 illustrative "
            "templates. No image was captured or processed, and no template was saved."
        )
        st.dataframe(
            [{"Identity": "demo_subject_001", "Sample templates": 3, "Saved to real store": "No"}],
            use_container_width=True,
            hide_index=True,
        )
        st.caption("Use the form below to create a real enrollment from consented images.")
    identity = st.text_input("Person / identity label", placeholder="e.g. participant_001")
    upload_tab, camera_tab = st.tabs(["Upload photos", "Live camera"])
    with upload_tab:
        uploads = st.file_uploader(
            "Select one or more face images",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            accept_multiple_files=True,
            key="enroll_uploads",
        )
    with camera_tab:
        st.caption(
            "Allow camera access, frame one face, and capture a few different views "
            "for a stronger enrollment template set."
        )
        if "enroll_camera_frames" not in st.session_state:
            st.session_state["enroll_camera_frames"] = []
        if "enroll_camera_index" not in st.session_state:
            st.session_state["enroll_camera_index"] = 0
        camera_frame = st.camera_input(
            "Live camera preview and capture",
            key=f"enroll_camera_{st.session_state['enroll_camera_index']}",
        )
        if camera_frame and len(st.session_state["enroll_camera_frames"]) < 10:
            if st.button("Add this camera capture", key="add_camera_capture"):
                st.session_state["enroll_camera_frames"].append(
                    (camera_frame.name or "camera_capture.jpg", camera_frame.getvalue())
                )
                st.session_state["enroll_camera_index"] += 1
                st.rerun()
        elif camera_frame and len(st.session_state["enroll_camera_frames"]) >= 10:
            st.warning("Up to 10 webcam captures can be added per enrollment.")

        camera_frames = st.session_state["enroll_camera_frames"]
        if camera_frames:
            st.write(f"Saved camera captures for this enrollment: **{len(camera_frames)} / 10**")
            for frame_index, (frame_name, frame_bytes) in enumerate(camera_frames):
                preview_col, remove_col = st.columns([4, 1])
                preview_col.image(frame_bytes, caption=frame_name, width=220)
                if remove_col.button("Remove", key=f"remove_camera_{frame_index}"):
                    camera_frames.pop(frame_index)
                    st.rerun()

    existing_db = get_enrollment_db()
    if identity.strip() in existing_db.entries:
        st.warning("This identity already exists. Enrolling will add templates to that identity.")
    consent = st.checkbox("I have permission to enroll these images.")
    camera_frames = st.session_state.get("enroll_camera_frames", [])
    sources_available = bool(uploads or camera_frames)
    if st.button("Create / update enrollment", type="primary", disabled=not sources_available):
        if not identity.strip():
            st.error("Enter an identity label.")
            return
        if not consent:
            st.error("Confirm permission before enrolling images.")
            return
        image_sources = [
            (image_file.name, image_file.getvalue())
            for image_file in uploads or []
        ]
        image_sources.extend(camera_frames)
        try:
            engine = get_face_engine(device)
            embeddings = []
            progress = st.progress(0, text="Processing face images...")
            for index, (image_name, image_bytes) in enumerate(image_sources):
                image = cv2.imdecode(
                    np.frombuffer(image_bytes, dtype=np.uint8),
                    cv2.IMREAD_COLOR,
                )
                if image is None:
                    raise ValueError(f"Could not read image: {image_name}")
                try:
                    sample = engine.analyze(image)
                except (ValueError, RuntimeError) as exc:
                    raise ValueError(f"Could not process {image_name}: {exc}") from exc
                embeddings.append(sample.embedding)
                progress.progress(
                    (index + 1) / len(image_sources),
                    text=f"Processed {index + 1} of {len(image_sources)} images",
                )
            get_enrollment_db().enroll(identity.strip(), embeddings)
        except (OSError, ValueError, RuntimeError) as exc:
            st.error(f"Enrollment failed: {exc}")
            return
        st.success(
            f"Enrolled {identity.strip()} with {len(embeddings)} face template(s) "
            f"from {len(uploads or [])} upload(s) and {len(camera_frames)} camera capture(s). "
            f"Saved in `{ENROLLMENT_DB_PATH.relative_to(PROJECT_ROOT)}`."
        )
        st.session_state["enroll_camera_frames"] = []
        st.session_state["enroll_camera_index"] += 1
        st.rerun()

    if existing_db.entries:
        st.subheader("Current enrollments")
        st.dataframe(
            [
                {"Identity": person, "Templates": len(vectors)}
                for person, vectors in sorted(existing_db.entries.items())
            ],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.caption("No identities enrolled yet.")


def run_single_image_check(
    action: str,
    device: str,
    *,
    identity: str | None = None,
    threshold: float,
) -> None:
    """Run verification or identification for a single uploaded face."""
    upload = st.file_uploader(
        "Face image",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        key=f"{action}_upload",
    )
    if upload:
        st.image(upload.getvalue(), caption=upload.name, width=260)
    if not st.button(action, type="primary", disabled=upload is None):
        return

    db = get_enrollment_db()
    if not db.entries:
        st.error("No enrolled identities found. Enroll a person first.")
        return
    try:
        engine = get_face_engine(device)
        embedding = engine.analyze(decode_upload(upload)).embedding
        result = db.verify(identity, embedding, threshold) if identity else db.identify(embedding, threshold)
    except (OSError, ValueError, RuntimeError) as exc:
        st.error(f"{action} failed: {exc}")
        return

    st.session_state[f"latest_{action.lower()}_result"] = result
    accepted = result["accepted"]
    if accepted:
        st.success(f"Match: {result.get('identity', identity)}")
    elif result.get("reason") == "identity_not_enrolled":
        st.error(f"{identity} is not enrolled.")
    else:
        st.warning(f"No match above threshold. Closest: {result.get('closest_identity', identity)}")
    score, cutoff, outcome = st.columns(3)
    score.metric("Cosine similarity", result["similarity"] if result["similarity"] is not None else "N/A")
    cutoff.metric("Threshold", threshold)
    outcome.metric("Decision", "Accepted" if accepted else "Rejected")
    st.caption(
        "Threshold is an experimental setting. Calibrate it with suitable held-out data; "
        "it is not a security guarantee."
    )


def show_verify(device: str) -> None:
    """Render claimed-identity verification."""
    st.title("Verify an identity")
    if get_showcase_run():
        st.subheader("Showcase verification · simulated")
        result = st.columns(3)
        result[0].metric("Claimed identity", "demo_subject_001")
        result[1].metric("Sample similarity", "0.840")
        result[2].metric("Sample decision", "Accepted")
        st.caption(
            "Illustrative fixture score against a sample threshold of 0.430; "
            "this is not a face-model result."
        )
    db = get_enrollment_db()
    if not db.entries:
        show_empty_state(
            "No identities are enrolled yet. Enroll a person before verifying an identity.",
            "Enroll a person",
            "Enroll",
        )
        return
    identity = st.selectbox("Claimed identity", sorted(db.entries))
    threshold = st.slider(
        "Similarity threshold",
        min_value=-1.0,
        max_value=1.0,
        value=float(RESEARCH_REFERENCE_THRESHOLD),
        step=0.01,
        help="Reference default only; calibrate using your validation data.",
    )
    run_single_image_check("Verify", device, identity=identity, threshold=threshold)


def show_identify(device: str) -> None:
    """Render open-set identification against the local enrollment store."""
    st.title("Identify a face")
    if get_showcase_run():
        st.subheader("Showcase identification · simulated")
        st.success("Sample query matched demo_subject_002 (illustrative similarity: 0.780).")
        st.dataframe(
            [
                {"Rank": 1, "Sample identity": "demo_subject_002", "Similarity": 0.780},
                {"Rank": 2, "Sample identity": "demo_subject_001", "Similarity": 0.310},
                {"Rank": 3, "Sample identity": "demo_subject_003", "Similarity": 0.180},
            ],
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            "Illustrative fixture values only; no face image or model inference was used."
        )
    db = get_enrollment_db()
    if not db.entries:
        show_empty_state(
            "No identities are enrolled yet. Enroll a person before identifying a face.",
            "Enroll a person",
            "Enroll",
        )
        return
    st.write(f"Search across **{len(db.entries)}** enrolled identities.")
    threshold = st.slider(
        "Minimum similarity to accept",
        min_value=-1.0,
        max_value=1.0,
        value=float(RESEARCH_REFERENCE_THRESHOLD),
        step=0.01,
        help="Queries below this score are returned as unknown.",
    )
    run_single_image_check("Identify", device, threshold=threshold)


def show_dataset_lab(device: str) -> None:
    """Inspect datasets and execute the existing dynamic recognition workflow."""
    st.title("Dataset lab")
    st.write("Inspect a person-folder dataset or run a separate recognition experiment.")
    if get_showcase_run():
        st.subheader("Showcase experiment · simulated")
        demo_metrics = st.columns(3)
        demo_metrics[0].metric("Sample identities", len(SHOWCASE_DATASET))
        demo_metrics[1].metric(
            "Sample images",
            sum(identity["Images"] for identity in SHOWCASE_DATASET),
        )
        demo_metrics[2].metric("Sample held-out comparisons", 40)
        st.dataframe(SHOWCASE_DATASET, use_container_width=True, hide_index=True)
        st.caption(
            "The following sample metrics are illustrative fixtures, not a measured "
            "result. Use the real dataset controls below to run the model."
        )
        render_showcase_metrics()
        st.divider()
        st.subheader("Run a real dataset experiment")
    selected = st.selectbox("Dataset", list(DATASET_OPTIONS))
    custom_root = st.text_input("Custom dataset root", placeholder="datasets/custom_faces")
    dataset_root = project_path(custom_root.strip() or DATASET_OPTIONS[selected])
    st.caption(f"Dataset root: `{dataset_root}`")

    if st.button("Inspect dataset", use_container_width=True):
        if not dataset_root.is_dir():
            st.error(f"Dataset directory does not exist: {dataset_root}")
        else:
            try:
                with st.spinner("Counting identity folders and images..."):
                    identities = discover_identity_dataset(dataset_root)
            except (OSError, ValueError) as exc:
                st.error(f"Dataset inspection failed: {exc}")
            else:
                st.metric("Identity folders", len(identities))
                st.metric("Image files", sum(len(paths) for paths in identities.values()))
                st.dataframe(
                    [{"Identity": name, "Images": len(paths)} for name, paths in identities.items()],
                    use_container_width=True,
                    hide_index=True,
                )

    st.divider()
    st.subheader("Run a recognition experiment")
    is_casia = dataset_root.resolve() == project_path("datasets/casia_webface").resolve()
    if is_casia:
        st.warning(
            "CASIA-WebFace is a large dataset. A full recognition evaluation may take "
            "a long time and consume substantial compute."
        )
        confirm_casia = st.checkbox("Confirm that I want to run the full CASIA-WebFace dataset.")
    else:
        confirm_casia = True
    default_name = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_name = st.text_input("Experiment name", value=default_name)
    seed = st.number_input("Split seed", min_value=0, max_value=2**31 - 1, value=42)
    st.caption("The pipeline creates an image-level split, validation calibration, and held-out test report.")
    if st.button("Start experiment", type="primary"):
        if not dataset_root.is_dir():
            st.error(f"Dataset directory does not exist: {dataset_root}")
            return
        if is_casia and not confirm_casia:
            st.error("Confirm the full dataset run before starting.")
            return
        if not run_name.strip() or Path(run_name).name != run_name.strip():
            st.error("Use a non-empty experiment name without path separators.")
            return
        output_dir = RUNS_ROOT / run_name.strip()
        if output_dir.exists():
            st.error(f"Output already exists: {output_dir.relative_to(PROJECT_ROOT)}. Choose another name.")
            return
        try:
            with st.spinner("Loading InsightFace and running the experiment..."):
                engine = get_face_engine(device)
                result = run_dynamic_recognition(
                    dataset_root=dataset_root,
                    out_dir=output_dir,
                    engine=engine,
                    seed=int(seed),
                )
        except (OSError, ValueError, RuntimeError) as exc:
            st.error(f"Experiment failed: {exc}")
            if output_dir.is_dir():
                st.caption(f"Partial files, if any, are in `{output_dir.relative_to(PROJECT_ROOT)}`.")
            return
        st.session_state["latest_experiment"] = str(output_dir)
        st.success("Experiment completed.")
        render_report(result, output_dir)


def render_report(result: dict, output_dir: Path) -> None:
    """Show key experiment metrics and provide report downloads."""
    calibration = result.get("calibration", {})
    scenarios = result.get("scenarios", {})
    evaluation_metrics = result.get("evaluation_metrics")
    if evaluation_metrics is None and scenarios:
        evaluation_metrics = binary_verification_metrics(scenarios)
    summary = st.columns(3)
    summary[0].metric("Identities", result.get("dataset_identity_count", 0))
    summary[1].metric("Images", result.get("dataset_images_count", 0))
    summary[2].metric("Enrolled", result.get("enrolled_identity_count", 0))
    if evaluation_metrics:
        st.subheader("Held-out verification performance")
        metric_values = [
            ("Accuracy", "accuracy"),
            ("Precision", "precision"),
            ("Recall / sensitivity", "recall"),
            ("Specificity", "specificity"),
            ("F1 score", "f1_score"),
            ("Balanced accuracy", "balanced_accuracy"),
            ("False acceptance rate (FAR)", "false_acceptance_rate"),
            ("False rejection rate (FRR)", "false_rejection_rate"),
        ]
        for start in range(0, len(metric_values), 4):
            columns = st.columns(4)
            for column, (label, key) in zip(columns, metric_values[start:start + 4]):
                value = evaluation_metrics.get(key)
                column.metric(label, f"{value:.3f}" if value is not None else "N/A")

        counts = evaluation_metrics["counts"]
        st.caption(
            "Confusion matrix: rows are actual labels; columns are predicted outcomes. "
            "Only held-out genuine/impostor comparisons are included; failed inferences "
            "are excluded. Since each probe can create many impostor comparisons, "
            "interpret accuracy alongside balanced accuracy, FAR, and FRR."
        )
        st.dataframe(
            [
                {
                    "Actual": "Genuine",
                    "Accepted (TP)": f'{counts["true_positive"]:,}',
                    "Rejected (FN)": f'{counts["false_negative"]:,}',
                },
                {
                    "Actual": "Impostor",
                    "Accepted (FP)": f'{counts["false_positive"]:,}',
                    "Rejected (TN)": f'{counts["true_negative"]:,}',
                },
            ],
            use_container_width=True,
            hide_index=True,
        )
    if calibration.get("warning"):
        st.warning(calibration["warning"])
    st.write(f"Calibration: **{calibration.get('source', 'unknown')}**")
    st.json(result)
    for filename in ("recognition_summary.json", "dataset_inventory.json", "calibration.json"):
        report_path = output_dir / filename
        if report_path.is_file():
            st.download_button(
                f"Download {filename}",
                data=report_path.read_bytes(),
                file_name=filename,
                mime="application/json",
                key=f"download_{output_dir.name}_{filename}",
            )


def show_reports() -> None:
    """Browse existing dataset experiment reports."""
    st.title("Reports")
    showcase = get_showcase_run()
    if showcase:
        st.subheader("Showcase report · simulated, not model output")
        st.caption(
            f"Sample run {showcase['run_number']} · updated {showcase['updated_at']}. "
            "The sample report is session-only and is kept separate from saved experiments."
        )
        render_showcase_metrics()
        st.divider()
        st.subheader("Real experiment reports")

    if not RUNS_ROOT.is_dir():
        show_empty_state(
            "No experiments saved yet. Start one from Dataset lab to create a report.",
            "Start an experiment",
            "Dataset lab",
        )
        return
    runs = sorted((path for path in RUNS_ROOT.iterdir() if path.is_dir()), reverse=True)
    reports = []
    for run_dir in runs:
        summary_path = run_dir / "recognition_summary.json"
        if not summary_path.is_file():
            continue
        try:
            data = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            st.warning(f"Could not read {summary_path.name} in {run_dir.name}: {exc}")
            continue
        reports.append((run_dir, data))
    if not reports:
        show_empty_state(
            "No completed experiment summaries found. Start an experiment in Dataset lab.",
            "Start an experiment",
            "Dataset lab",
        )
        return
    selected_name = st.selectbox("Experiment", [run_dir.name for run_dir, _ in reports])
    run_dir, data = next(item for item in reports if item[0].name == selected_name)
    st.caption(f"Saved in `{run_dir.relative_to(PROJECT_ROOT)}`")
    render_report(data, run_dir)


def main() -> None:
    """Run the Streamlit app."""
    st.set_page_config(
        page_title=(
            "AI-Driven Facial Biometric Security Framework for Authentication, "
            "Deepfake Detection, and Anti-Spoofing"
        ),
        page_icon=":material/face:",
        layout="wide",
    )
    if "theme" not in st.session_state:
        requested_theme = st.query_params.get("theme", "dark")
        st.session_state["theme"] = requested_theme if requested_theme in {"light", "dark"} else "dark"
    showcase = get_showcase_run()
    theme = st.session_state["theme"]
    is_light = theme == "light"
    page_background = "#f3f6ff" if is_light else "#11131c"
    text_color = "#202842" if is_light else "#eef0ff"
    secondary_background = "#ffffff" if is_light else "#1b2030"
    sidebar_background = (
        "linear-gradient(175deg, #ffffff 0%, #e9efff 58%, #e8e4ff 100%)"
        if is_light else
        "linear-gradient(175deg, #121b39 0%, #202c56 58%, #302764 100%)"
    )
    sidebar_text = "#27345b" if is_light else "#f3f5ff"
    sidebar_caption = "#53658d" if is_light else "#bdc9ef"
    breadcrumb_muted = "#53658d" if is_light else "#bdc9ef"
    sidebar_status_background = "#d9f5e8" if is_light else "#123a32"
    sidebar_status_text = "#123c32" if is_light else "#e5fff5"
    alert_background = "#e8f0ff" if is_light else "#1c2940"
    card_background = "#ffffff" if is_light else "#171b29"
    card_border = "rgba(112, 88, 232, .24)" if is_light else "rgba(147, 164, 255, .28)"
    radio_accent = "#7058e8" if is_light else "#b1a5ff"
    control_surface = "#ffffff" if is_light else "#202a49"
    control_hover_surface = "#f4f6ff" if is_light else "#29365d"
    control_text = "#202842" if is_light else "#f3f5ff"
    control_border = "rgba(112, 88, 232, .4)" if is_light else "rgba(147, 164, 255, .35)"
    control_selected_border = "rgba(112, 88, 232, .75)" if is_light else "rgba(171, 157, 255, .85)"
    light_control_styles = """
        [data-testid="stMain"] [data-testid="stTextInputRootElement"],
        [data-testid="stMain"] [data-testid="stNumberInputContainer"],
        [data-testid="stMain"] [data-testid="stSelectbox"] [role="group"],
        [data-testid="stMain"] [data-testid="stMultiSelect"] [role="group"] {
            background: transparent !important;
            border: 1px solid rgba(112, 88, 232, .25) !important;
            box-shadow: none !important;
            outline: none !important;
        }
        [data-testid="stMain"] [data-testid="stTextInputRootElement"] input,
        [data-testid="stMain"] [data-testid="stNumberInputContainer"] input,
        [data-testid="stMain"] [data-testid="stSelectbox"] [role="group"] input,
        [data-testid="stMain"] [data-testid="stMultiSelect"] [role="group"] input {
            background: transparent !important;
            box-shadow: none !important;
            outline: none !important;
        }
        [data-testid="stMain"] [data-testid="stTextInputRootElement"]:focus-within,
        [data-testid="stMain"] [data-testid="stNumberInputContainer"]:focus-within,
        [data-testid="stMain"] [data-testid="stSelectbox"] [role="group"]:focus-within,
        [data-testid="stMain"] [data-testid="stMultiSelect"] [role="group"]:focus-within {
            border-color: #7058e8 !important;
            box-shadow: 0 0 0 2px rgba(112, 88, 232, .12) !important;
        }
        [data-testid="stMain"] [data-testid="stJson"] .react-json-view {
            background: #ffffff !important;
            color: #202842 !important;
            border: 1px solid rgba(112, 88, 232, .2);
            border-radius: .75rem;
            padding: .75rem;
        }
        [data-testid="stMain"] [data-testid="stJson"] .react-json-view * {
            background-color: transparent !important;
            color: #202842 !important;
            border-color: rgba(112, 88, 232, .2) !important;
        }
        [data-testid="stMain"] {
            --table-surface: #ffffff;
            --table-text: #202842;
            --table-border: rgba(112, 88, 232, .4);
            --table-cell-border: rgba(112, 88, 232, .32);
        }
        [data-testid="stMain"] [data-testid="stTable"] > div,
        [data-testid="stMain"] [data-testid="stDataFrame"] {
            background: var(--table-surface) !important;
            border: 1px solid var(--table-border) !important;
            border-radius: .65rem;
            overflow: hidden;
            box-shadow: 0 2px 8px rgba(48, 56, 100, .06);
        }
        [data-testid="stMain"] [data-testid="stTable"] table {
            background: var(--table-surface) !important;
            border-collapse: collapse;
            color: var(--table-text) !important;
            border: 0 !important;
        }
        [data-testid="stMain"] [data-testid="stTable"] th,
        [data-testid="stMain"] [data-testid="stTable"] td {
            background: var(--table-surface) !important;
            color: var(--table-text) !important;
            border: 1px solid var(--table-cell-border) !important;
        }
        [data-testid="stMain"] [data-testid="stDataFrame"] .stDataFrameResizable {
            border: 0 !important;
            border-radius: inherit;
            background: var(--table-surface) !important;
        }
        [data-testid="stMain"] .stDataFrameGlideDataEditor {
            --gdg-text-dark: var(--table-text) !important;
            --gdg-text-medium: rgba(32, 40, 66, .78) !important;
            --gdg-text-light: rgba(32, 40, 66, .55) !important;
            --gdg-text-bubble: #53658d !important;
            --gdg-text-header: #53658d !important;
            --gdg-text-group-header: #53658d !important;
            --gdg-text-header-selected: var(--table-text) !important;
            --gdg-bg-cell: var(--table-surface) !important;
            --gdg-bg-cell-medium: var(--table-surface) !important;
            --gdg-bg-header: var(--table-surface) !important;
            --gdg-bg-header-has-focus: var(--table-surface) !important;
            --gdg-bg-header-hovered: var(--table-surface) !important;
            --gdg-bg-group-header: var(--table-surface) !important;
            --gdg-bg-group-header-hovered: var(--table-surface) !important;
            --gdg-bg-bubble: var(--table-surface) !important;
            --gdg-bg-bubble-selected: var(--table-surface) !important;
            --gdg-bg-search-result: rgba(112, 88, 232, .12) !important;
            --gdg-bg-icon-header: rgba(83, 101, 141, .7) !important;
            --gdg-fg-icon-header: var(--table-text) !important;
            --gdg-border-color: var(--table-border) !important;
            --gdg-horizontal-border-color: var(--table-cell-border) !important;
            --gdg-drilldown-border: var(--table-border) !important;
            --gdg-link-color: #5543b8 !important;
        }
        [data-testid="stMain"] [data-testid="stDataFrame"] canvas {
            filter: invert(1) hue-rotate(180deg) brightness(1.1);
        }
        [data-testid="stMain"] [data-testid="stElementToolbarButtonContainer"] {
            background: var(--table-surface) !important;
            border: 1px solid var(--table-border);
            border-radius: .5rem;
        }
    """ if is_light else ""
    styles = """
        <style>
        :root {
            color-scheme: __COLOR_SCHEME__;
            --background-color: __PAGE_BACKGROUND__;
            --secondary-background-color: __SECONDARY_BACKGROUND__;
            --text-color: __TEXT_COLOR__;
            --primary-color: #7058e8;
        }
        #root, body, [data-testid="stAppViewContainer"] {
            color: __TEXT_COLOR__;
        }
        body, [data-testid="stAppViewContainer"] {
            background-color: __PAGE_BACKGROUND__;
            color: __TEXT_COLOR__;
        }
        [data-testid="stHeader"] {
            background: __PAGE_BACKGROUND__;
        }
        .block-container {max-width: 1320px; padding-top: 2rem; padding-bottom: 3rem;}
        [data-testid="stAppViewContainer"] {
            background:
                radial-gradient(ellipse at 92% 3%, rgba(119, 92, 255, .11), transparent 34rem),
                radial-gradient(ellipse at 4% 28%, rgba(32, 181, 221, .09), transparent 30rem),
                var(--background-color);
        }
        [data-testid="stSidebar"] {
            background: __SIDEBAR_BACKGROUND__;
        }
        [data-testid="stSidebar"] * {color: __SIDEBAR_TEXT__;}
        [data-testid="stSidebar"] [data-testid="stRadio"] label {font-weight: 600;}
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {color: __SIDEBAR_CAPTION__;}
        [data-testid="stSidebar"] [data-testid="stAlertContainer"] {
            background: __SIDEBAR_STATUS_BACKGROUND__;
            border-radius: .8rem;
        }
        [data-testid="stSidebar"] [data-testid="stAlertContainer"] * {color: __SIDEBAR_STATUS_TEXT__;}
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
            opacity: 1;
        }
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {
            color: __SIDEBAR_CAPTION__ !important;
        }
        [data-testid="stMain"] :is(
            p, span, label, small, strong, em, li, summary, a, code, pre,
            blockquote, input, textarea, option,
            h1, h2, h3, h4, [data-testid="stWidgetLabel"],
            [data-testid="stCaptionContainer"]
        ) {
            color: __TEXT_COLOR__ !important;
            opacity: 1 !important;
        }
        [data-testid="stMain"] [data-testid="stAlertContainer"] {
            background-color: __ALERT_BACKGROUND__;
        }
        [data-testid="stMain"] [data-testid="stAlertContainer"] * {
            color: __TEXT_COLOR__ !important;
            opacity: 1 !important;
        }
        .st-key-page_breadcrumb {
            margin-top: 1.25rem;
            margin-bottom: 1rem;
        }
        .workspace-breadcrumb {
            display: flex;
            align-items: center;
            gap: .55rem;
            min-height: 40px;
            color: __TEXT_COLOR__;
            font-size: .95rem;
            line-height: 1.3;
        }
        .workspace-breadcrumb > span:first-child,
        .workspace-breadcrumb-separator {
            color: __BREADCRUMB_MUTED__;
        }
        .workspace-breadcrumb strong {
            color: __TEXT_COLOR__;
            font-weight: 700;
        }
        [data-testid="stMain"] [data-testid="stHeaderActionElements"] {
            display: none !important;
        }
        .hero, .hero * {
            color: #fff !important;
            opacity: 1 !important;
        }
        .hero-kicker {color: #d7edff !important;}
        .hero-copy {color: #e4e6ff !important;}
        [data-testid="stMain"] .hero-title {color: #fff !important;}
        #stApp button {
            background: transparent !important;
            background-image: none !important;
            color: inherit !important;
            opacity: 1;
        }
        [data-testid="stMain"] [data-testid="stCameraInputWebcamStyledBox"] {
            background: transparent !important;
            box-shadow: none !important;
        }
        [data-testid="stMain"] [data-testid="stCameraInputButton"] {
            background: transparent !important;
            color: __TEXT_COLOR__ !important;
        }
        .hero {
            padding: 1.8rem 2rem; margin-bottom: 1.25rem; border-radius: 1.25rem;
            color: #fff;
            background: linear-gradient(115deg, #126b91 0%, #4c4aaf 55%, #853ca4 100%);
            border: 1px solid rgba(208, 221, 255, .28);
            box-shadow: 0 16px 38px rgba(31, 48, 111, .24);
        }
        .hero-kicker {
            color: #d7edff; font-size: .74rem; font-weight: 750;
            letter-spacing: .16em; margin-bottom: .45rem;
        }
        .hero-title {
            color: #fff; font-size: clamp(1.75rem, 3.2vw, 2.5rem);
            font-weight: 800; letter-spacing: -.035em; line-height: 1.14;
        }
        .hero-copy {color: #e4e6ff; margin-top: .55rem; font-size: 1.02rem;}
        h1 {
            font-weight: 800 !important; letter-spacing: -.035em;
        }
        h2, h3 {letter-spacing: -.02em;}
        [data-testid="stMetric"] {
            background: linear-gradient(145deg, rgba(48, 107, 193, .22), rgba(118, 72, 179, .18));
            border: 1px solid rgba(135, 157, 255, .30);
            padding: 1rem 1.1rem; border-radius: 1rem;
            box-shadow: 0 8px 26px rgba(34, 48, 96, .08);
        }
        [data-testid="stMain"] [class*="st-key-home-task-card-"] {
            background: __CARD_BACKGROUND__ !important;
            border: 1px solid __CARD_BORDER__ !important;
            border-radius: 1rem !important;
            padding: 1rem;
            min-height: 13.5rem;
            display: flex;
            flex-direction: column;
        }
        [data-testid="stMain"] [class*="st-key-home-task-card-"] [data-testid="stElementContainer"]:has([data-testid="stButton"]) {
            margin-top: auto !important;
        }
        [data-testid="stSidebar"] input[type="radio"],
        [data-testid="stMain"] input[type="radio"] {
            accent-color: __RADIO_ACCENT__ !important;
        }
        [data-testid="stTextInput"] input,
        [data-testid="stNumberInput"] input,
        [data-testid="stSelectbox"] [role="group"],
        [data-testid="stMultiSelect"] [role="group"],
        [data-testid="stNumberInputContainer"] {
            background-color: __SECONDARY_BACKGROUND__;
            color: __TEXT_COLOR__ !important;
            border-color: rgba(112, 88, 232, .35);
        }
        [data-testid="stMain"] input,
        [data-testid="stMain"] textarea,
        [data-testid="stMain"] [data-testid="stSelectbox"] *,
        [data-testid="stMain"] [data-testid="stMultiSelect"] *,
        [data-testid="stMain"] [data-testid^="stNumberInputStep"] {
            color: __TEXT_COLOR__ !important;
        }
        [data-testid="stMain"] [data-testid="stNumberInputStepDown"],
        [data-testid="stMain"] [data-testid="stNumberInputStepUp"] {
            background: transparent !important;
            border-color: transparent !important;
        }
        [data-testid="stMain"] input::placeholder,
        [data-testid="stMain"] textarea::placeholder {
            color: __BREADCRUMB_MUTED__ !important;
            opacity: 1;
        }
        [data-testid="stMain"] code,
        [data-testid="stMain"] pre {
            color: __TEXT_COLOR__ !important;
            background-color: __CODE_BACKGROUND__;
            border-color: rgba(112, 88, 232, .2);
        }
        [role="listbox"], [role="option"] {
            color: __TEXT_COLOR__ !important;
            background-color: __SECONDARY_BACKGROUND__ !important;
        }
        [data-testid="stMain"] [data-testid="stWidgetLabel"] {
            color: __TEXT_COLOR__ !important;
        }
        [data-testid="stMain"] [data-testid="stDataFrame"],
        [data-testid="stMain"] [data-testid="stTable"] {
            background: __SECONDARY_BACKGROUND__;
        }
        [data-testid="stMetricValue"] {font-weight: 750;}
        div[data-testid="stButton"] > button {
            background: transparent !important;
            color: __TEXT_COLOR__ !important;
            border-color: rgba(112, 88, 232, .45);
            border-radius: .75rem; font-weight: 650;
            transition: transform .15s ease, box-shadow .15s ease;
        }
        div[data-testid="stButton"] > button:hover {
            transform: translateY(-1px);
            box-shadow: 0 6px 18px rgba(105, 88, 225, .18);
        }
        div[data-testid="stButton"] > button[kind="primary"] {
            border: 1px solid rgba(112, 88, 232, .65);
            color: __TEXT_COLOR__ !important;
            background: transparent !important;
        }
        [data-testid="stMain"] button[data-testid^="stBaseButton"],
        [data-testid="stSidebar"] button[data-testid^="stBaseButton"],
        [data-testid="stMain"] [data-testid="stCameraInputButton"] {
            background: __CONTROL_SURFACE__ !important;
            background-color: __CONTROL_SURFACE__ !important;
            background-image: none !important;
            color: __CONTROL_TEXT__ !important;
            border: 1px solid __CONTROL_BORDER__ !important;
            border-radius: .65rem;
            min-height: 36px;
        }
        [data-testid="stMain"] button[data-testid^="stBaseButton"]:hover,
        [data-testid="stSidebar"] button[data-testid^="stBaseButton"]:hover,
        [data-testid="stMain"] [data-testid="stCameraInputButton"]:hover,
        [data-testid="stMain"] button[data-testid^="stBaseButton"]:focus,
        [data-testid="stSidebar"] button[data-testid^="stBaseButton"]:focus {
            background: __CONTROL_HOVER_SURFACE__ !important;
            background-color: __CONTROL_HOVER_SURFACE__ !important;
            color: __CONTROL_TEXT__ !important;
        }
        [data-testid="stSidebar"] [data-testid="stElementContainer"]:has([data-testid="stRadio"]),
        [data-testid="stSidebar"] [data-testid="stRadio"],
        [data-testid="stSidebar"] [data-testid="stRadioGroup"],
        [data-testid="stSidebar"] [role="radiogroup"] > div,
        [data-testid="stSidebar"] [data-testid="stRadioOption"] {
            box-sizing: border-box;
            width: 100% !important;
        }
        [data-testid="stSidebar"] [data-testid="stRadioOption"] {
            display: flex !important;
            align-items: center !important;
            min-height: 36px !important;
            padding: 6px 10px !important;
            margin: 0 0 6px !important;
            background: __CONTROL_SURFACE__ !important;
            background-color: __CONTROL_SURFACE__ !important;
            border: 1px solid __CONTROL_BORDER__ !important;
            border-radius: .65rem !important;
            color: __CONTROL_TEXT__ !important;
        }
        [data-testid="stSidebar"] [data-testid="stRadioOption"] > div {
            display: flex !important;
            align-items: center !important;
            width: 100% !important;
            min-height: 22px;
            gap: 9px !important;
            padding: 0 !important;
        }
        [data-testid="stSidebar"] [data-testid="stRadioOption"] [data-testid="stMarkdownContainer"] {
            flex: 1;
            line-height: 1.25;
        }
        [data-testid="stSidebar"] [data-testid="stRadioOption"]:hover {
            background: __CONTROL_HOVER_SURFACE__ !important;
            background-color: __CONTROL_HOVER_SURFACE__ !important;
        }
        [data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] {
            border-color: __CONTROL_SELECTED_BORDER__ !important;
            box-shadow: 0 0 0 1px __CONTROL_SELECTED_BORDER__;
        }
        [data-testid="stFileUploader"], [data-testid="stCameraInput"] {
            border-radius: 1rem;
        }
        [data-testid="stTabs"] button[aria-selected="true"] {
            color: #7058e8 !important; border-bottom-color: #7058e8;
        }
        [data-testid="stAlert"] {
            border-radius: .9rem;
            background-color: __ALERT_BACKGROUND__;
        }
        __LIGHT_CONTROL_STYLES__
        [data-testid="stExpander"] {border-radius: .9rem;}
        @media (max-width: 1100px) {
            [data-testid="stMain"] [data-testid="stHorizontalBlock"]:has([class*="st-key-home-task-card-"]) {
                display: grid !important;
                grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
                gap: 1rem !important;
            }
            [data-testid="stMain"] [data-testid="stHorizontalBlock"]:has([class*="st-key-home-task-card-"]) > [data-testid="stColumn"] {
                width: auto !important;
                min-width: 0 !important;
                flex: none !important;
            }
            [data-testid="stMain"] [data-testid="stHorizontalBlock"]:has([class*="st-key-home-task-card-"]) > [data-testid="stColumn"]:not(:has([class*="st-key-home-task-card-"])) {
                display: none !important;
            }
        }
        @media (max-width: 640px) {
            [data-testid="stMain"] [data-testid="stHorizontalBlock"]:has([class*="st-key-home-task-card-"]) {
                grid-template-columns: minmax(0, 1fr) !important;
            }
        }
        @media (prefers-reduced-motion: reduce) {
            div[data-testid="stButton"] > button {transition: none;}
        }
        </style>
        """
    replacements = {
        "__COLOR_SCHEME__": "light" if is_light else "dark",
        "__PAGE_BACKGROUND__": page_background,
        "__SECONDARY_BACKGROUND__": secondary_background,
        "__TEXT_COLOR__": text_color,
        "__SIDEBAR_BACKGROUND__": sidebar_background,
        "__SIDEBAR_TEXT__": sidebar_text,
        "__SIDEBAR_CAPTION__": sidebar_caption,
        "__SIDEBAR_STATUS_BACKGROUND__": sidebar_status_background,
        "__SIDEBAR_STATUS_TEXT__": sidebar_status_text,
        "__CARD_BACKGROUND__": card_background,
        "__CARD_BORDER__": card_border,
        "__RADIO_ACCENT__": radio_accent,
        "__CONTROL_SURFACE__": control_surface,
        "__CONTROL_HOVER_SURFACE__": control_hover_surface,
        "__CONTROL_TEXT__": control_text,
        "__CONTROL_BORDER__": control_border,
        "__CONTROL_SELECTED_BORDER__": control_selected_border,
        "__ALERT_BACKGROUND__": alert_background,
        "__BREADCRUMB_MUTED__": breadcrumb_muted,
        "__CODE_BACKGROUND__": "#e8ecf8" if is_light else "#20263a",
        "__LIGHT_CONTROL_STYLES__": light_control_styles,
    }
    for placeholder, value in replacements.items():
        styles = styles.replace(placeholder, value)
    st.markdown(styles, unsafe_allow_html=True)
    page = st.sidebar.radio("Workspace", PAGES, key="active_page")
    st.sidebar.divider()
    st.sidebar.button(
        "☀️ Switch to light mode" if not is_light else "🌙 Switch to dark mode",
        key="theme_toggle",
        use_container_width=True,
        on_click=toggle_theme,
    )
    st.sidebar.divider()
    st.sidebar.button(
        "Run / refresh showcase",
        key="run_showcase",
        use_container_width=True,
        on_click=start_showcase_run,
    )
    if showcase:
        st.sidebar.button(
            "Exit showcase",
            key="clear_showcase",
            use_container_width=True,
            on_click=clear_showcase_run,
        )
        st.sidebar.caption("A simulated walkthrough is active. Real workflows remain separate.")
    else:
        st.sidebar.caption("Showcase mode uses labeled sample data only.")
    device = show_face_engine_controls()
    st.sidebar.caption("Local only · Recognition is not liveness detection")

    if page != "Home":
        with st.container(key="page_breadcrumb"):
            back, breadcrumb = st.columns([1, 5])
            back.button(
                "← Home",
                key="back_to_home",
                on_click=navigate_to,
                args=("Home",),
            )
            breadcrumb.markdown(
                "<div class=\"workspace-breadcrumb\">"
                f"<span>Workspace</span><span class=\"workspace-breadcrumb-separator\">/</span>"
                f"<strong>{page}</strong></div>",
                unsafe_allow_html=True,
            )

    if showcase:
        show_showcase_notice(showcase)

    if page == "Home":
        show_home(device)
    elif page == "Enroll":
        show_enroll(device)
    elif page == "Verify":
        show_verify(device)
    elif page == "Identify":
        show_identify(device)
    elif page == "Dataset lab":
        show_dataset_lab(device)
    elif page == "Reports":
        show_reports()


if __name__ == "__main__":
    main()
