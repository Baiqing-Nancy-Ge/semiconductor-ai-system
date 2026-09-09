"""Streamlit Web Demo for semiconductor wafer manufacturing AI system.

This single-file demo integrates three existing modules in the same project:
1. RAG question answering based on `rag_system.py`
2. Agent warning scan based on `rag_system.py --agent`
3. ML defect prediction based on `ml_classifier.py`

It is designed for simple local use and Hugging Face Spaces deployment with the
standard Streamlit configuration.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from ml_classifier import load_and_predict
from rag_system import WaferRAG


APP_DIR = Path(__file__).resolve().parent
CSV_PATH = APP_DIR / "semiconductor_wafer_defect_dataset.csv"
INDEX_DIR = APP_DIR / "rag_index"
INDEX_FILE = INDEX_DIR / "wafer.faiss"
METADATA_FILE = INDEX_DIR / "metadata.json"
MODEL_FILE = APP_DIR / "best_model.pkl"
OPTIONAL_COLUMNS = ["voltage_v", "current_ma"]
PROCESS_STEPS = ["Etching", "CMP", "Lithography", "Deposition", "Oxidation"]


st.set_page_config(
    page_title="Semiconductor Wafer Manufacturing AI System",
    page_icon="🧪",
    layout="wide",
)


def build_status_summary() -> dict[str, Any]:
    """Return a summary of current filesystem and environment status."""
    csv_exists = CSV_PATH.is_file()
    index_ready = INDEX_FILE.is_file() and METADATA_FILE.is_file()
    model_exists = MODEL_FILE.is_file()
    api_key_ready = bool(os.environ.get("GEMINI_API_KEY"))

    return {
        "csv_exists": csv_exists,
        "index_ready": index_ready,
        "model_exists": model_exists,
        "api_key_ready": api_key_ready,
    }


def render_card(title: str, accent: str, content: callable) -> None:
    """Render a bordered card-style block."""
    st.markdown(
        f"<div style='border:1px solid #dfe3e8; border-left:5px solid {accent}; "
        f"border-radius:12px; padding:16px; margin-bottom:16px; background:#ffffff;'>"
        f"<div style='font-size:1.05rem; font-weight:700; color:{accent}; margin-bottom:8px;'>{title}</div>",
        unsafe_allow_html=True,
    )
    content()
    st.markdown("</div>", unsafe_allow_html=True)


def render_footer_status() -> None:
    """Render a compact footer status panel."""
    status = build_status_summary()

    st.markdown("---")
    st.markdown(
        "<div style='border:1px solid #dfe3e8; border-radius:10px; padding:12px; background:#f8fafc;'>"
        f"<strong>Current status</strong>: "
        f"CSV {'ready' if status['csv_exists'] else 'missing'} | "
        f"Index {'loaded' if status['index_ready'] else 'pending build'} | "
        f"Model {'ready' if status['model_exists'] else 'pending training'} | "
        f"API Key {'set' if status['api_key_ready'] else 'not set'}"
        "</div>",
        unsafe_allow_html=True,
    )


def ensure_required_files() -> tuple[bool, bool]:
    """Check whether the CSV, FAISS index, and trained ML model are present."""
    status = build_status_summary()

    if not status["csv_exists"]:
        st.error(f"Data file not found: {CSV_PATH}. Please verify the filename and try again.")
    if not status["index_ready"]:
        st.warning("FAISS index file not found. Please run: python rag_system.py --build")
    if not status["model_exists"]:
        st.warning("Model file best_model.pkl not found. Please run: python ml_classifier.py")

    return status["csv_exists"], status["model_exists"] and status["index_ready"]


@st.cache_data(show_spinner=False)
def load_csv_data() -> pd.DataFrame:
    """Load and cache the dataset for all tabs."""
    if not CSV_PATH.is_file():
        raise FileNotFoundError(f"Data file not found: {CSV_PATH}")

    dataframe = pd.read_csv(CSV_PATH)
    if dataframe.empty:
        raise ValueError("CSV file is empty")
    return dataframe


@st.cache_resource(show_spinner=False)
def get_rag_instance() -> WaferRAG:
    """Return a reusable RAG instance."""
    return WaferRAG(CSV_PATH, INDEX_DIR)


@st.cache_data(show_spinner=False)
def get_model_bundle() -> dict[str, Any]:
    """Load the saved ML bundle and cache it for quick prediction."""
    if not MODEL_FILE.is_file():
        raise FileNotFoundError(f"Model file not found: {MODEL_FILE}")
    bundle = joblib.load(MODEL_FILE)
    return bundle


@st.cache_data(show_spinner=False)
def get_optional_feature_medians() -> dict[str, float]:
    """Compute medians for optional features once."""
    dataframe = load_csv_data()
    medians: dict[str, float] = {}
    for column in OPTIONAL_COLUMNS:
        if column in dataframe.columns:
            medians[column] = float(dataframe[column].median())
    return medians


def handle_gemini_api_key() -> None:
    """Read Gemini API key from environment or the sidebar input field."""
    if os.environ.get("GEMINI_API_KEY"):
        return

    api_key = st.sidebar.text_input(
        "Gemini API Key (optional)",
        type="password",
        help="If the GEMINI_API_KEY environment variable is not set, you can enter it here temporarily.",
        key="gemini_api_key_input",
    )
    if api_key:
        os.environ["GEMINI_API_KEY"] = api_key


def build_agent_summary(
    dataframe: pd.DataFrame,
    batch_size: int = 10,
    threshold: float = 0.05,
) -> pd.DataFrame:
    """Summarize the recent three batches for each process step."""
    rows: list[dict[str, Any]] = []

    for process_step, step_data in dataframe.groupby("process_step", sort=False):
        step_data = step_data.reset_index(drop=True)
        batches = [
            step_data.iloc[start : start + batch_size]
            for start in range(0, len(step_data), batch_size)
        ]
        recent_batches = batches[-3:]
        rates = []
        for batch in recent_batches:
            defect_count = int(
                batch["defect_label"].astype(str).str.strip().isin({"1", "true", "yes"}).sum()
            )
            rates.append(defect_count / len(batch))

        rows.append(
            {
                "process_step": process_step,
                "latest_batch_1_defect_rate": float(rates[0]) if len(rates) > 0 else 0.0,
                "latest_batch_2_defect_rate": float(rates[1]) if len(rates) > 1 else 0.0,
                "latest_batch_3_defect_rate": float(rates[2]) if len(rates) > 2 else 0.0,
                "three_consecutive_batches_above_threshold": len(rates) == 3 and all(rate > threshold for rate in rates),
            }
        )

    return pd.DataFrame(rows)


def get_supplementary_records(rag: WaferRAG, process_step: str) -> list[dict[str, Any]]:
    """Retrieve defect-related records for a specific process step."""
    query = (
        f"{process_step} process step: recent defective wafers with temperature, pressure, gas flow, etch rate, "
        "and corresponding defect pattern information"
    )
    retrieved = rag.retrieve(query, top_k=10)
    matching = [
        result
        for result in retrieved
        if str(result.get("row", {}).get("process_step", "")) == process_step
        and str(result.get("row", {}).get("defect_label", "0")).strip().lower()
        in {"1", "true", "yes"}
    ]
    return matching[:5]


def load_agent_dataframe(uploaded_file: Any | None = None) -> pd.DataFrame:
    """Load the Agent scan dataset, preferring the uploaded CSV when provided."""
    if uploaded_file is not None:
        try:
            uploaded_file.seek(0)
            dataframe = pd.read_csv(uploaded_file)
        except Exception as exc:
            raise ValueError(f"Failed to read uploaded CSV: {exc}") from exc
        if dataframe.empty:
            raise ValueError("Uploaded CSV file is empty")
        return dataframe

    return load_csv_data()


def render_rag_tab() -> None:
    """Render the RAG question answering tab."""
    st.header("Tab 1: RAG Intelligent Q&A", divider="blue")
    st.caption("Based on the existing FAISS retrieval index, answer questions related to wafer process data.")

    render_card("RAG Query", "#1f77b4", lambda: None)
    question = st.text_input(
        "Please enter your question, for example: which process step has the smallest temperature fluctuation?",
        placeholder="Example: which process step has the smallest temperature fluctuation?",
        key="rag_question_input",
    )

    if st.button("Ask", use_container_width=True, key="rag_ask_button"):
        if not question or not question.strip():
            st.warning("Please enter a valid question.")
            return

        try:
            csv_exists, _ = ensure_required_files()
            if not csv_exists:
                st.stop()

            if not INDEX_FILE.is_file() or not METADATA_FILE.is_file():
                st.warning("FAISS index not found. Please run rag_system.py --build first.")
                st.stop()

            if not os.environ.get("GEMINI_API_KEY"):
                st.warning("GEMINI_API_KEY was not detected. Please enter a temporary API key in the sidebar or configure it in the environment.")
                st.stop()

            rag = get_rag_instance()
            with st.spinner("Loading index and retrieving related records..."):
                rag.load()
                results = rag.retrieve(question, top_k=5)

            with st.spinner("Calling Gemini to generate the answer..."):
                answer = rag.generate(question, results, llm="gemini")

            st.markdown("### Answer")
            st.markdown(answer)
            st.info(f"Answered based on {len(results)} relevant records")

            with st.expander("View retrieved related records", expanded=False):
                if results:
                    for item in results:
                        st.markdown(f"- Similarity: {item['score']:.4f}\n  {item['text']}")
                else:
                    st.write("No related records were retrieved.")

        except Exception as exc:
            st.error(f"RAG query failed: {exc}")
            st.info("If failures continue, please check the FAISS index, model files, and Gemini API Key configuration.")


def render_agent_tab() -> None:
    """Render the Agent warning detection tab."""
    st.header("Tab 2: Agent Warning Scan", divider="red")
    st.caption("Group by process step, treat every 10 records as one batch, and check whether the defect rate in the latest 3 batches stays above 5%.")

    uploaded_file = st.file_uploader(
        "Upload CSV file (optional)",
        type=["csv"],
        key="agent_csv_uploader",
    )

    render_card("Agent Scan", "#d90429", lambda: None)
    if st.button("Run warning scan", use_container_width=True, key="agent_scan_button"):
        try:
            if uploaded_file is not None:
                st.caption(f"Current data source: uploaded file {uploaded_file.name}")
                dataframe = load_agent_dataframe(uploaded_file)
            else:
                csv_exists, _ = ensure_required_files()
                if not csv_exists:
                    st.stop()
                dataframe = load_agent_dataframe()
                st.caption("Current data source: default CSV file semiconductor_wafer_defect_dataset.csv")

            if {"process_step", "defect_label"} - set(dataframe.columns):
                st.error("CSV is missing process_step or defect_label columns and cannot run the Agent scan.")
                st.stop()

            with st.spinner("Scanning defect rates for the latest three batches of each process step..."):
                summary = build_agent_summary(dataframe, batch_size=10, threshold=0.05)

            st.dataframe(summary, use_container_width=True)

            alerts = summary[summary["three_consecutive_batches_above_threshold"] == True]
            if alerts.empty:
                st.success("No process steps have defect rates above 5% for three consecutive batches.")
                return

            st.warning(f"Detected alerts for {len(alerts)} process steps. Please focus engineering attention there.")

            rag = None
            if INDEX_FILE.is_file() and METADATA_FILE.is_file():
                rag = get_rag_instance()
                try:
                    rag.load()
                except Exception as exc:
                    st.warning(f"Alerts were found, but RAG retrieval is unavailable: {exc}")
                    rag = None

            for _, row in alerts.iterrows():
                process_step = str(row["process_step"])
                st.markdown(
                    f"<div style='color:#d90429; font-weight:bold; font-size:1.05rem;'>"
                    f"[Alert] Process step {process_step} had defect rates above 5% in its latest three batches.</div>",
                    unsafe_allow_html=True,
                )

                if rag is not None:
                    with st.expander(f"View RAG supplemental information for {process_step}", expanded=False):
                        records = get_supplementary_records(rag, process_step)
                        if records:
                            for item in records:
                                st.markdown(f"- Similarity: {item['score']:.4f}\n  {item['text']}")
                        else:
                            st.write("No related defect records were retrieved for this process step.")

        except Exception as exc:
            st.error(f"Agent scan failed: {exc}")
            st.info("Please check the uploaded CSV file, default CSV file, index files, and data format.")


def render_ml_tab() -> None:
    """Render the ML prediction tab."""
    st.header("Tab 3: ML Defect Prediction", divider="green")
    st.caption("Enter the key wafer process parameters to predict whether the wafer is defective.")

    render_card("ML Prediction Parameters", "#2ca02c", lambda: None)
    try:
        csv_exists, _ = ensure_required_files()
        if not csv_exists:
            st.stop()

        dataframe = load_csv_data()
        optional_medians = get_optional_feature_medians()

        if not MODEL_FILE.is_file():
            st.warning("best_model.pkl not found. Please run ml_classifier.py first to train and save the model.")
            st.stop()

        col1, col2 = st.columns(2)
        with col1:
            temperature = st.number_input(
                "Temperature (temperature_c)",
                min_value=400.0,
                max_value=500.0,
                value=457.0,
                step=0.1,
                key="ml_temp",
            )
            pressure = st.number_input(
                "Pressure (pressure_torr)",
                min_value=700.0,
                max_value=800.0,
                value=733.0,
                step=0.1,
                key="ml_pressure",
            )
        with col2:
            gas_flow = st.number_input(
                "Gas flow (gas_flow_sccm)",
                min_value=50.0,
                max_value=200.0,
                value=95.0,
                step=0.1,
                key="ml_gas_flow",
            )
            etch_rate = st.number_input(
                "Etch rate (etch_rate_nm_min)",
                min_value=50.0,
                max_value=150.0,
                value=102.0,
                step=0.1,
                key="ml_etch_rate",
            )

        process_step = st.selectbox(
            "Process step (process_step)",
            options=PROCESS_STEPS,
            index=0,
            key="ml_process_step",
        )

        if st.button("Predict", use_container_width=True, key="ml_predict_button"):
            with st.spinner("Loading the model and running prediction..."):
                try:
                    bundle = get_model_bundle()
                    sample = {
                        "temperature_c": float(temperature),
                        "pressure_torr": float(pressure),
                        "gas_flow_sccm": float(gas_flow),
                        "etch_rate_nm_min": float(etch_rate),
                        "process_step": process_step,
                    }

                    for column in OPTIONAL_COLUMNS:
                        if column in dataframe.columns:
                            sample[column] = float(optional_medians.get(column, 0.0))

                    prediction_df = load_and_predict(sample, MODEL_FILE)
                    result = prediction_df.iloc[0]
                    predicted_label = int(result["predicted_label"])
                    defect_probability = float(result["defect_probability"])
                    probability_text = f"{defect_probability * 100:.2f}%"

                    st.metric(
                        label="Prediction result",
                        value="Good product" if predicted_label == 0 else "Defective product",
                        delta=f"Probability {probability_text}",
                    )

                    if predicted_label == 0:
                        st.success(f"Prediction result: Good product (probability {probability_text})")
                    else:
                        st.error(f"Prediction result: Defective product (probability {probability_text})")

                    st.caption(f"Current model in use: {bundle.get('model_name', 'unknown')}")

                    if hasattr(bundle["pipeline"].named_steps["classifier"], "feature_importances_"):
                        preprocessor = bundle["pipeline"].named_steps["preprocessor"]
                        feature_names = preprocessor.get_feature_names_out()
                        importances = np.asarray(
                            bundle["pipeline"].named_steps["classifier"].feature_importances_
                        )
                        importance_df = pd.DataFrame(
                            {
                                "feature": feature_names,
                                "importance": importances,
                            }
                        ).sort_values("importance", ascending=False)
                        top_features = importance_df.head(10)
                        st.subheader("Feature importance (Top 10)")
                        st.bar_chart(top_features.set_index("feature")["importance"])
                    else:
                        st.info("The current best model does not support feature_importances_, so the feature importance bar chart cannot be displayed.")

                except Exception as exc:
                    st.error(f"Prediction failed: {exc}")
                    st.info("Please confirm that best_model.pkl exists and the training script has completed successfully.")

    except Exception as exc:
        st.error(f"ML prediction page failed to load: {exc}")
        st.info("Please check the CSV file, model file, and dependency installation status.")


def main() -> None:
    """Main entry point of the Streamlit app."""
    st.markdown(
        "<h1 style='text-align:center; color:#1f77b4; margin-bottom:0;'>Semiconductor Wafer Manufacturing AI System</h1>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<h3 style='text-align:center; color:#4B5563; margin-top:0;'>"
        "Intelligent Q&A and prediction system based on RAG + Agent + ML</h3>",
        unsafe_allow_html=True,
    )

    st.sidebar.title("System status")
    st.sidebar.caption("This demo reuses the existing CSV, FAISS index, and ML model.")

    status = build_status_summary()
    st.sidebar.caption(f"CSV status: {'ready' if status['csv_exists'] else 'missing'}")
    st.sidebar.caption(f"Index status: {'loaded' if status['index_ready'] else 'pending build'}")
    st.sidebar.caption(f"Model status: {'ready' if status['model_exists'] else 'pending training'}")
    st.sidebar.caption(f"API Key: {'set' if status['api_key_ready'] else 'not set'}")

    handle_gemini_api_key()

    tabs = st.tabs(["RAG Intelligent Q&A", "Agent Warning Scan", "ML Defect Prediction"])

    with tabs[0]:
        render_rag_tab()

    with tabs[1]:
        render_agent_tab()

    with tabs[2]:
        render_ml_tab()

    render_footer_status()


if __name__ == "__main__":
    main()
