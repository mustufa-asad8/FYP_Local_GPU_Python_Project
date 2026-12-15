"""Public, showcase-only Streamlit entry point with no biometric data handling."""

from __future__ import annotations

import streamlit as st


PROJECT_TITLE = (
    "AI-Driven Facial Biometric Security Framework for Authentication, "
    "Deepfake Detection, and Anti-Spoofing"
)
PAGES = ("Overview", "Enrollment", "Verification", "Dataset experiment", "Reports")

st.set_page_config(page_title=PROJECT_TITLE, page_icon=":material/face:", layout="wide")

st.markdown(
    """
    <style>
    .stApp {background: #f5f7fc; color: #202842;}
    [data-testid="stSidebar"] {
        background: linear-gradient(175deg, #ffffff 0%, #e9efff 58%, #e8e4ff 100%);
    }
    [data-testid="stMetric"] {
        background: #ffffff; border: 1px solid rgba(112, 88, 232, .25);
        border-radius: 14px; padding: 1rem;
    }
    [data-testid="stDataFrame"], [data-testid="stTable"] {
        background: #ffffff; border: 1px solid rgba(112, 88, 232, .25);
        border-radius: 12px;
    }
    h1, h2, h3 {color: #202842;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("AI-Driven Facial Biometric Security")
st.subheader("Authentication, Deepfake Detection, and Anti-Spoofing")
st.caption(f"{PROJECT_TITLE} · Final-year research prototype · Public showcase")
st.warning(
    "**Simulated evaluation demo.** All displayed identities, counts, and metrics are "
    "illustrative fixtures. This deployment does not accept or process facial images, "
    "run biometric inference, or save enrollment data."
)

page = st.sidebar.radio("Showcase page", PAGES, label_visibility="visible")
st.sidebar.caption("Public showcase only · No real biometric inputs are collected")

if page == "Overview":
    st.header("Layered research framework")
    st.write(
        "The project studies how identity verification, presentation-attack detection, "
        "behavioral liveness, deepfake analysis, and transparent reporting can be "
        "organized into a controlled facial-authentication security assessment."
    )
    metrics = st.columns(4)
    metrics[0].metric("Sample identities", "3")
    metrics[1].metric("Sample templates", "8")
    metrics[2].metric("Sample images", "36")
    metrics[3].metric("Showcase run", "1")
    st.subheader("Objectives and implementation evidence")
    st.dataframe(
        [
            {"Research objective": "Face verification", "Code status": "Implemented; performance needs held-out evaluation"},
            {"Research objective": "Presentation-attack detection", "Code status": "Experimental training path; no trained checkpoint supplied"},
            {"Research objective": "Behavioral liveness", "Code status": "Replay-susceptible head-turn prototype"},
            {"Research objective": "Deepfake detection", "Code status": "Experimental training path; no trained checkpoint supplied"},
            {"Research objective": "Attack robustness and risk reporting", "Code status": "Evaluation tools exist; effectiveness is not established"},
        ],
        use_container_width=True,
        hide_index=True,
    )
    st.info(
        "The mid-year report is a proposal and methodology document. This demonstration "
        "does not claim that its proposed security effectiveness has been experimentally verified."
    )

elif page == "Enrollment":
    st.header("Enrollment workflow")
    st.caption("Simulated screen · no upload control or enrollment store is enabled.")
    st.dataframe(
        [{"Sample identity": "demo_subject_001", "Illustrative templates": 3, "Persisted": "No"}],
        use_container_width=True,
        hide_index=True,
    )
    st.success("Illustrative enrollment completed. No image was captured or processed.")

elif page == "Verification":
    st.header("Verification workflow")
    st.caption("Simulated screen · sample figures are not model output.")
    metrics = st.columns(4)
    metrics[0].metric("Accuracy", "92.5%")
    metrics[1].metric("Precision", "94.7%")
    metrics[2].metric("Recall", "90.0%")
    metrics[3].metric("F1 score", "92.3%")
    st.dataframe(
        [
            {"Comparison": "Genuine", "Evaluated": 20, "Accepted": 18},
            {"Comparison": "Impostor", "Evaluated": 20, "Accepted": 1},
        ],
        use_container_width=True,
        hide_index=True,
    )
    st.info("Illustrative confusion counts: TP 18 · FN 2 · FP 1 · TN 19.")

elif page == "Dataset experiment":
    st.header("Dataset experiment")
    st.caption("Simulated screen · no dataset is bundled or analyzed by this app.")
    st.dataframe(
        [
            {"Stage": "Validation", "Purpose": "Select an operating threshold", "Sample records": 12},
            {"Stage": "Held-out test", "Purpose": "Report final verification metrics", "Sample records": 24},
        ],
        use_container_width=True,
        hide_index=True,
    )
    st.warning(
        "The project’s current recognition split is image-level and does not guarantee "
        "subject/session independence. Treat generalization claims accordingly."
    )

else:
    st.header("Research report")
    st.caption("Simulated report preview · no experiment artifacts were generated.")
    st.dataframe(
        [
            {"Evidence area": "Recognition", "Status": "Workflow implemented; local evaluation required"},
            {"Evidence area": "PAD / deepfake", "Status": "No project checkpoints or measured results supplied"},
            {"Evidence area": "Liveness", "Status": "Prototype cue only; replay may pass"},
            {"Evidence area": "Risk score", "Status": "Preliminary heuristic; not a calibrated probability"},
        ],
        use_container_width=True,
        hide_index=True,
    )
    st.info(
        "CASIA-WebFace is an identity-recognition dataset and is distinct from "
        "CASIA-FASD, a candidate presentation-attack dataset named in the report."
    )
