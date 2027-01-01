"""
Professional Streamlit interface for plant disease detection.
Run from the project root: streamlit run app/app.py
"""
from __future__ import annotations

from datetime import datetime
from io import BytesIO
from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "plant_disease_model.keras"
CLASS_PATH = ROOT / "models" / "class_names.json"
METRICS_PATH = ROOT / "results" / "metrics.json"
REPORT_PATH = ROOT / "results" / "classification_report.json"
CONFUSION_PATH = ROOT / "results" / "confusion_matrix.png"

IMG_SIZE = (224, 224)

GUIDANCE = {
    "Healthy": {
        "title": "No disease signatures detected",
        "level": "Low concern",
        "actions": [
            "Continue routine monitoring.",
            "Maintain balanced watering and fertilization.",
            "Inspect the leaf again if symptoms appear.",
        ],
    },
    "Leaf_Rust": {
        "title": "Possible rust-like disease",
        "level": "Medium concern",
        "actions": [
            "Isolate the affected plant or leaf from healthy plants.",
            "Remove severely infected leaves and destroy them safely.",
            "Avoid overhead watering and improve air circulation.",
            "Seek local agricultural guidance for approved fungicide options.",
        ],
    },
    "Powdery_Mildew": {
        "title": "Possible powdery mildew",
        "level": "Medium concern",
        "actions": [
            "Increase air circulation and reduce leaf humidity.",
            "Remove heavily infected tissue when appropriate.",
            "Avoid overhead irrigation and water in the morning.",
            "Consult a crop specialist before applying treatment.",
        ],
    },
}

DISEASE_LIBRARY = {
    "Healthy": {
        "description": "No visible disease signature was identified by the selected model.",
        "symptoms": "Uniform leaf color, normal shape, and no localized lesions.",
        "management": "Maintain balanced watering, fertilization, and routine monitoring.",
    },
    "Leaf_Rust": {
        "description": "Rust-like diseases commonly produce small pustules or orange-brown lesions.",
        "symptoms": "Raised orange, yellow, or brown spots, often concentrated on leaf surfaces.",
        "management": "Improve airflow, avoid overhead watering, isolate affected tissue, and seek crop-specific guidance.",
    },
    "Powdery_Mildew": {
        "description": "Powdery mildew commonly appears as a pale powder-like growth on leaves.",
        "symptoms": "White or gray powdery patches, leaf distortion, and premature tissue damage.",
        "management": "Reduce humidity, improve airflow, and consult an agricultural specialist before treatment.",
    },
}

TREATMENT_REFERENCE = {
    "Healthy": {
        "categories": "No fungicide or medicine is indicated for the model's healthy classification.",
        "examples": "None.",
        "steps": [
            "Continue routine monitoring.",
            "Maintain balanced watering, nutrition, and airflow.",
            "Recheck if symptoms appear or progress.",
        ],
        "expert": "Consult an agricultural specialist if unexplained symptoms develop.",
    },
    "Leaf_Rust": {
        "categories": "Rust-management programs may include locally approved protectant or systemic fungicides.",
        "examples": "Examples of active ingredients used in some rust programs include mancozeb or triazoles such as tebuconazole.",
        "steps": [
            "Isolate severely affected plants or leaves.",
            "Remove and safely dispose of heavily infected tissue.",
            "Improve airflow and avoid overhead watering.",
            "Ask a local crop specialist to confirm diagnosis and approved products.",
        ],
        "expert": "Seek expert guidance before applying any fungicide, especially on edible crops.",
    },
    "Powdery_Mildew": {
        "categories": "Powdery-mildew programs may include locally approved sulfur, biological, or fungicidal options.",
        "examples": "Examples of active ingredients used in some mildew programs include sulfur or triazoles such as tebuconazole.",
        "steps": [
            "Improve air circulation and reduce leaf humidity.",
            "Remove heavily infected tissue when appropriate.",
            "Avoid overhead irrigation and water at a suitable time.",
            "Ask a local crop specialist to confirm diagnosis and approved products.",
        ],
        "expert": "Seek expert guidance before treatment; crop, plant stage, weather, and region affect suitability.",
    },
}

st.set_page_config(
    page_title="LeafAI Plant Diagnostics",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] { background: #f4f7f2; }
    [data-testid="stHeader"] { background: rgba(244,247,242,0.8); }
    .block-container { padding-top: 2rem; padding-bottom: 3rem; }
    .hero {
        background: linear-gradient(135deg, #153f31 0%, #2f7659 70%, #77a66a 100%);
        color: white; border-radius: 18px; padding: 28px 32px; margin-bottom: 20px;
        box-shadow: 0 10px 30px rgba(27,70,53,0.15);
    }
    .hero h1 { margin: 0 0 6px 0; color: white; }
    .hero p { margin: 0; color: #e5f1e8; }
    .card {
        background: white; border: 1px solid #e4ebdf; border-radius: 14px;
        padding: 18px; box-shadow: 0 4px 16px rgba(40,70,50,0.05);
    }
    .risk-low { color: #247a43; font-weight: 700; }
    .risk-medium { color: #a15f16; font-weight: 700; }
    .small-muted { color: #728078; font-size: 0.88rem; }
    div[data-testid="stMetric"] {
        background: white; border: 1px solid #e4ebdf; border-radius: 12px;
        padding: 14px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if not MODEL_PATH.exists() or not CLASS_PATH.exists():
    st.error("A trained model and class configuration are required.")
    st.info("Generate the dataset, train the model, then restart this app.")
    st.code("python src/generate_demo_dataset.py\npython src/train.py\nstreamlit run app/app.py")
    st.stop()


@st.cache_resource
def load_model():
    class TFOpLambda(tf.keras.layers.Lambda):
        @classmethod
        def from_config(cls, config):
            function_name = config.get("function")
            functions = {
                "math.truediv": lambda value, divisor: value / divisor,
                "math.subtract": lambda value, other: value - other,
            }
            config["function"] = functions.get(function_name, function_name)
            return cls(**config)

    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False,
        custom_objects={"TFOpLambda": TFOpLambda},
    )


@st.cache_resource
def load_classes():
    with open(CLASS_PATH, encoding="utf-8") as file:
        return json.load(file)


def load_json(path: Path, default):
    if not path.exists():
        return default
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def prepare_image(image: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    image = ImageOps.exif_transpose(image).convert("RGB")
    resized = image.resize(IMG_SIZE, Image.Resampling.LANCZOS)
    pixels = np.array(resized, dtype=np.float32)
    return preprocess_input(pixels), np.array(image)


def predict(model, pixels: np.ndarray) -> tuple[int, float, np.ndarray]:
    batch = np.expand_dims(pixels, axis=0)
    probabilities = model.predict(batch, verbose=0)[0]
    index = int(np.argmax(probabilities))
    return index, float(probabilities[index]), probabilities


def image_quality(image: Image.Image) -> dict:
    rgb = np.array(ImageOps.exif_transpose(image).convert("RGB"))
    gray = (
        0.299 * rgb[:, :, 0]
        + 0.587 * rgb[:, :, 1]
        + 0.114 * rgb[:, :, 2]
    )
    laplacian = np.var(np.diff(gray, n=2, axis=0)) + np.var(np.diff(gray, n=2, axis=1))
    mean_brightness = float(np.mean(gray))
    return {
        "width": rgb.shape[1],
        "height": rgb.shape[0],
        "sharpness": float(laplacian),
        "brightness": mean_brightness,
        "quality": "Good" if laplacian > 90 and 35 < mean_brightness < 220 else "Review",
    }


def export_json_result(result: dict) -> bytes:
    return json.dumps(result, indent=2).encode("utf-8")


def export_pdf_report(result: dict) -> bytes:
    output = BytesIO()
    pdf = canvas.Canvas(output, pagesize=letter)
    pdf.setTitle("LeafAI Analysis Report")
    pdf.drawString(72, 740, "LeafAI Plant Diagnosis Report")
    pdf.drawString(72, 710, f"Timestamp: {result['timestamp']}")
    pdf.drawString(72, 690, f"Source: {result['source']}")
    pdf.drawString(72, 670, f"Prediction: {result['prediction'].replace('_', ' ')}")
    pdf.drawString(72, 650, f"Confidence: {result['confidence'] * 100:.2f}%")
    pdf.drawString(72, 630, f"Decision status: {result.get('decision_status', 'N/A')}")
    pdf.drawString(72, 610, f"Image check: {result['image_quality']['quality']}")
    pdf.drawString(72, 590, "Recommended next steps:")
    y = 570
    for action in result["guidance"]["actions"]:
        pdf.drawString(82, y, f"- {action[:90]}")
        y -= 22
    pdf.drawString(72, y - 20, result["disclaimer"])
    pdf.save()
    return output.getvalue()


model = load_model()
class_names = load_classes()

if "history" not in st.session_state:
    st.session_state.history = []
if "feedback" not in st.session_state:
    st.session_state.feedback = []

with st.sidebar:
    st.markdown("## 🌿 LeafAI")
    st.caption("B.Tech Major Project")
    st.caption("AI-Based Plant Leaf Disease Detection")
    page = st.radio(
        "Workspace",
        [
            "Dashboard overview",
            "Single analysis",
            "Camera analysis",
            "Batch analysis",
            "Before/after comparison",
            "Disease library",
            "Model performance",
            "Model comparison",
            "Admin and data statistics",
            "Retraining controls",
            "About",
        ],
        label_visibility="collapsed",
    )
    confidence_threshold = st.slider(
        "Confidence threshold",
        min_value=50,
        max_value=95,
        value=70,
        step=5,
        help="Predictions below this threshold are labeled as review required.",
    )
    language = st.selectbox("Interface language", ["English", "Hindi"])
    dark_mode = st.toggle("Dark mode", value=False)
    st.divider()
    st.markdown("### Model status")
    st.success("Model loaded")
    st.caption(f"{len(class_names)} disease and health classes")
    if METRICS_PATH.exists():
        metrics = load_json(METRICS_PATH, {})
        st.metric("Test accuracy", f"{float(metrics.get('test_accuracy', 0) * 100):.2f}%")
    st.divider()
    st.caption("AI assistance — confirm important diagnoses with an agricultural expert.")

st.markdown(
    """
    <div class="hero">
      <h1>AI-Based Plant Leaf Disease Detection</h1>
      <p>LeafAI · B.Tech Major Project · Deep learning diagnostics and batch screening</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if dark_mode:
    st.markdown(
        """
        <style>
        [data-testid="stAppViewContainer"] { background: #14211c; color: #eef5f0; }
        [data-testid="stSidebar"] { background: #102019; }
        .card, div[data-testid="stMetric"] { background: #1d3329; border-color: #365849; }
        </style>
        """,
        unsafe_allow_html=True,
    )

if language == "Hindi":
    st.caption("Hindi interface mode: major labels are shown in English until full localization is finalized.")

def threshold_status(confidence: float) -> str:
    return "Accepted" if confidence * 100 >= confidence_threshold else "Review required"


if page == "Dashboard overview":
    st.subheader("Project dashboard")
    metrics = load_json(METRICS_PATH, {})
    history_count = len(st.session_state.history)
    healthy_count = sum(
        item["prediction"] == "Healthy" for item in st.session_state.history
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Test accuracy", f"{float(metrics.get('test_accuracy', 0) * 100):.2f}%")
    c2.metric("Model classes", len(class_names))
    c3.metric("Session analyses", history_count)
    c4.metric("Healthy predictions", healthy_count)
    st.divider()
    st.markdown("### Active major-project capabilities")
    st.markdown(
        "- MobileNetV2 transfer learning and softmax classification\n"
        "- Single-image, camera, and batch diagnosis workflows\n"
        "- Confidence thresholding and image-quality checks\n"
        "- Session history, JSON/CSV export, and disease guidance\n"
        "- Model metrics, confusion matrix, and classification report"
    )

elif page == "Single analysis":
    left, right = st.columns([1.05, 1], gap="large")

    with left:
        st.subheader("1. Upload leaf image")
        uploaded = st.file_uploader(
            "Upload a JPG or PNG image",
            type=["jpg", "jpeg", "png"],
            key="single_upload",
        )
        if uploaded:
            image = Image.open(uploaded)
            st.image(image, caption=uploaded.name, use_container_width=True)

    with right:
        st.subheader("2. Diagnosis")
        if uploaded:
            quality = image_quality(image)
            c1, c2, c3 = st.columns(3)
            c1.metric("Resolution", f"{quality['width']} × {quality['height']}")
            c2.metric("Brightness", f"{quality['brightness']:.0f}")
            c3.metric("Image check", quality["quality"])

            if st.button("Analyze image", type="primary", use_container_width=True):
                pixels, _ = prepare_image(image)
                index, confidence, probabilities = predict(model, pixels)
                label = class_names[index]
                status = threshold_status(confidence)
                guidance = GUIDANCE.get(label, {
                    "title": "Classification detected",
                    "level": "Review",
                    "actions": ["Consult a qualified agricultural specialist."],
                })

                risk_class = "risk-low" if guidance["level"] == "Low concern" else "risk-medium"
                st.markdown(
                    f"""
                    <div class="card">
                      <div class="small-muted">Primary prediction</div>
                      <h2 style="margin:5px 0;">{label.replace('_', ' ')}</h2>
                      <div style="font-size:1.6rem;font-weight:750;">{confidence * 100:.2f}% confidence</div>
                      <div class="small-muted">Decision status: {status}</div>
                      <div class="{risk_class}">{guidance["level"]}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.write("")
                st.markdown("**Probability breakdown**")
                probability_data = pd.DataFrame({
                    "Class": [name.replace("_", " ") for name in class_names],
                    "Confidence": probabilities * 100,
                }).sort_values("Confidence", ascending=True)
                fig, ax = plt.subplots(figsize=(7, 2.8))
                ax.barh(probability_data["Class"], probability_data["Confidence"], color="#4f8c66")
                ax.set_xlim(0, 100)
                ax.set_xlabel("Confidence (%)")
                ax.spines[["top", "right"]].set_visible(False)
                fig.tight_layout()
                st.pyplot(fig, clear_figure=True)

                st.markdown("**Recommended next steps**")
                st.markdown(f"**{guidance['title']}**")
                for action in guidance["actions"]:
                    st.markdown(f"- {action}")

                result = {
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "source": uploaded.name,
                    "prediction": label,
                    "confidence": round(confidence, 6),
                    "decision_status": status,
                    "probabilities": {
                        name: round(float(value), 6)
                        for name, value in zip(class_names, probabilities)
                    },
                    "image_quality": quality,
                    "guidance": guidance,
                    "disclaimer": "AI assistance only; confirm important diagnoses with an agricultural expert.",
                }
                st.session_state.history.insert(0, result)

                col1, col2 = st.columns(2)
                col1.download_button(
                    "Download result JSON",
                    export_json_result(result),
                    file_name=f"leafai_result_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json",
                    use_container_width=True,
                )
                col2.download_button(
                    "Download PDF report",
                    export_pdf_report(result),
                    file_name=f"leafai_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
                actual_disease = st.text_input(
                    "Actual disease name (after expert verification/testing)",
                    placeholder="Enter the confirmed disease name",
                    key=f"actual_disease_{uploaded.name}_{datetime.now().timestamp()}",
                )
                feedback = st.selectbox(
                    "Was this prediction useful?",
                    ["Not reviewed", "Correct", "Incorrect", "Needs expert review"],
                    key=f"feedback_{uploaded.name}_{datetime.now().timestamp()}",
                )
                if st.button("Save feedback"):
                    feedback_entry = {
                        "timestamp": datetime.now().isoformat(timespec="seconds"),
                        "source": uploaded.name,
                        "prediction": label,
                        "confidence": confidence,
                        "feedback": feedback,
                        "actual_disease": actual_disease.strip() or "Not provided",
                    }
                    st.session_state.feedback.append(feedback_entry)
                    result["actual_disease"] = feedback_entry["actual_disease"]
                    result["feedback"] = feedback
                    st.success("Feedback saved for this session.")
        else:
            st.info("Upload a clear image of one leaf for a focused diagnosis.")

    st.divider()
    st.subheader("Recent analysis history")
    if st.session_state.history:
        history_df = pd.DataFrame([
            {
                "Time": item["timestamp"],
                "Image": item["source"],
                "Prediction": item["prediction"].replace("_", " "),
                "Confidence": f"{item['confidence'] * 100:.2f}%",
            }
            for item in st.session_state.history[:10]
        ])
        st.dataframe(history_df, use_container_width=True, hide_index=True)
        history_csv = pd.DataFrame([
        {
            "Timestamp": item["timestamp"],
            "Source": item["source"],
            "Prediction": item["prediction"],
            "Confidence": item["confidence"],
            "Decision status": item.get("decision_status", "Accepted"),
            "Actual disease": item.get("actual_disease", "Not provided"),
        }
        for item in st.session_state.history
        ]).to_csv(index=False).encode("utf-8")
        st.download_button(
        "Export analysis history CSV",
        history_csv,
        file_name=f"leafai_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv",
        )
        if st.button("Clear history"):
            st.session_state.history = []
            st.rerun()
    else:
        st.caption("No analyses in this session yet.")

elif page == "Camera analysis":
    st.subheader("Camera-based leaf analysis")
    camera_image = st.camera_input("Capture a clear image of one leaf")
    if camera_image:
        image = Image.open(camera_image)
        st.image(image, use_container_width=True)
        if st.button("Analyze captured image", type="primary"):
            pixels, _ = prepare_image(image)
            index, confidence, probabilities = predict(model, pixels)
            label = class_names[index]
            status = threshold_status(confidence)
            st.metric("Prediction", label.replace("_", " "))
            st.metric("Confidence", f"{confidence * 100:.2f}%")
            st.info(f"Decision status: {status}")

elif page == "Before/after comparison":
    st.subheader("Before/after image comparison")
    before_file = st.file_uploader("Before image", type=["jpg", "jpeg", "png"], key="before")
    after_file = st.file_uploader("After image", type=["jpg", "jpeg", "png"], key="after")
    if before_file and after_file:
        before = Image.open(before_file)
        after = Image.open(after_file)
        left, right = st.columns(2)
        left.image(before, caption="Before", use_container_width=True)
        right.image(after, caption="After", use_container_width=True)
        st.caption("Use this comparison to document treatment response or disease progression.")

elif page == "Batch analysis":
    st.subheader("Batch leaf screening")
    uploads = st.file_uploader(
        "Upload multiple leaf images",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        key="batch_upload",
    )

    if uploads:
        st.caption(f"{len(uploads)} images ready")
        if st.button("Run batch analysis", type="primary"):
            rows = []
            previews = []
            progress = st.progress(0)

            for position, uploaded in enumerate(uploads):
                try:
                    image = Image.open(uploaded)
                    pixels, _ = prepare_image(image)
                    index, confidence, probabilities = predict(model, pixels)
                    quality = image_quality(image)
                    label = class_names[index]
                    status = threshold_status(confidence)
                    rows.append({
                        "Image": uploaded.name,
                        "Prediction": label.replace("_", " "),
                        "Confidence": round(confidence * 100, 2),
                        "Decision Status": status,
                        "Image Check": quality["quality"],
                        "Width": quality["width"],
                        "Height": quality["height"],
                    })
                    previews.append((image, label.replace("_", " "), confidence))
                except Exception as error:
                    rows.append({
                        "Image": uploaded.name,
                        "Prediction": "Processing error",
                        "Confidence": 0,
                        "Decision Status": "Error",
                        "Image Check": "Error",
                        "Width": None,
                        "Height": None,
                    })
                progress.progress((position + 1) / len(uploads))

            dataframe = pd.DataFrame(rows)
            st.success("Batch analysis complete")
            st.dataframe(dataframe, use_container_width=True, hide_index=True)

            csv = dataframe.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download batch CSV",
                csv,
                file_name=f"leafai_batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
            )

            if previews:
                preview_count = min(8, len(previews))
                columns = st.columns(min(4, preview_count))
                for index, (image, label, confidence) in enumerate(previews[:preview_count]):
                    with columns[index % len(columns)]:
                        st.image(image, use_container_width=True)
                        st.caption(f"{label} · {confidence * 100:.1f}%")
    else:
        st.info("Select two or more leaf images to start batch screening.")

elif page == "Disease library":
    st.subheader("Disease information library")
    selected = st.selectbox("Select a class", list(DISEASE_LIBRARY))
    info = DISEASE_LIBRARY[selected]
    treatment = TREATMENT_REFERENCE[selected]
    st.markdown(f"### {selected.replace('_', ' ')}")
    st.markdown(info["description"])
    c1, c2 = st.columns(2)
    c1.markdown("**Common signs**")
    c1.markdown(info["symptoms"])
    c2.markdown("**Management guidance**")
    c2.markdown(info["management"])
    st.divider()
    st.markdown("### Treatment reference")
    st.warning(
        "This is general academic information, not a prescription. No dosage or application "
        "instructions are provided. Use only products approved locally for the specific crop "
        "and follow the label and qualified agricultural advice."
    )
    st.markdown(f"**Common fungicide categories:** {treatment['categories']}")
    st.markdown(f"**Medicine reference examples:** {treatment['examples']}")
    st.caption(
        "Active-ingredient examples are for identification and discussion only. "
        "Availability and approval vary by crop and country. No product, brand, dose, "
        "mixing ratio, or application schedule is recommended."
    )
    st.markdown("**General steps**")
    for step in treatment["steps"]:
        st.markdown(f"- {step}")
    st.markdown(f"**When to consult an expert:** {treatment['expert']}")
    st.caption("General academic guidance only; consult a qualified agricultural specialist.")

elif page == "Model comparison":
    st.subheader("Model comparison")
    metrics = load_json(METRICS_PATH, {})
    comparison = pd.DataFrame([
        {
            "Version": "Current model",
            "Test accuracy": float(metrics.get("test_accuracy", 0)),
            "Test loss": float(metrics.get("test_loss", 0)),
            "Architecture": "MobileNetV2",
        }
    ])
    st.dataframe(comparison, use_container_width=True, hide_index=True)
    st.info("Add baseline metrics files to results/ for side-by-side model-version comparison.")

elif page == "Admin and data statistics":
    st.subheader("Admin and data statistics")
    train_count = sum(1 for path in (ROOT / "dataset" / "train").glob("*/*") if path.is_file())
    val_count = sum(1 for path in (ROOT / "dataset" / "validation").glob("*/*") if path.is_file())
    test_count = sum(1 for path in (ROOT / "dataset" / "test").glob("*/*") if path.is_file())
    c1, c2, c3 = st.columns(3)
    c1.metric("Training images", train_count)
    c2.metric("Validation images", val_count)
    c3.metric("Test images", test_count)
    st.metric("Session feedback entries", len(st.session_state.feedback))
    if st.session_state.feedback:
        st.dataframe(pd.DataFrame(st.session_state.feedback), use_container_width=True, hide_index=True)
        feedback_csv = pd.DataFrame(st.session_state.feedback).to_csv(index=False).encode("utf-8")
        st.download_button("Export feedback CSV", feedback_csv, "leafai_feedback.csv", "text/csv")

elif page == "Model performance":
    st.subheader("Model performance")
    metrics = load_json(METRICS_PATH, {})
    report = load_json(REPORT_PATH, {})

    st.markdown(
        """
        **Model architecture:** MobileNetV2 transfer learning with ImageNet weights,
        global average pooling, dropout regularization, and a softmax classifier.
        Training uses augmentation, early stopping, learning-rate reduction, and
        best-checkpoint selection.
        """
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Test accuracy", f"{float(metrics.get('test_accuracy', 0) * 100):.2f}%")
    c2.metric("Test loss", f"{float(metrics.get('test_loss', 0)):.4f}")
    c3.metric("Classes", str(len(class_names)))

    st.divider()
    left, right = st.columns([1, 1], gap="large")
    with left:
        st.markdown("### Confusion matrix")
        if CONFUSION_PATH.exists():
            st.image(str(CONFUSION_PATH), use_container_width=True)
        else:
            st.info("Run src/evaluate.py to generate the confusion matrix.")
    with right:
        st.markdown("### Classification report")
        if report:
            rows = []
            for label in class_names:
                values = report.get(label, {})
                rows.append({
                    "Class": label.replace("_", " "),
                    "Precision": values.get("precision"),
                    "Recall": values.get("recall"),
                    "F1-score": values.get("f1-score"),
                    "Support": values.get("support"),
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.info("Run src/evaluate.py to generate the classification report.")

elif page == "Retraining controls":
    st.subheader("Controlled model retraining")
    st.warning(
        "Retraining is resource-intensive and changes the active model. "
        "Run it from the project terminal after reviewing the dataset."
    )
    train_count = sum(1 for path in (ROOT / "dataset" / "train").glob("*/*") if path.is_file())
    val_count = sum(1 for path in (ROOT / "dataset" / "validation").glob("*/*") if path.is_file())
    c1, c2 = st.columns(2)
    c1.metric("Training images", train_count)
    c2.metric("Validation images", val_count)
    st.code(
        "python src/generate_demo_dataset.py\n"
        "python src/train.py\n"
        "python src/evaluate.py",
        language="bash",
    )
    st.markdown(
        "Recommended controls: verify labeled folders, keep a backup of the current "
        "model, record metrics, and restart Streamlit after retraining."
    )

else:
    st.subheader("About this system")
    st.markdown(
        """
        **LeafAI is a B.Tech major project** for academic plant-leaf image classification.
        It uses MobileNetV2 transfer learning, TensorFlow/Keras, image quality checks,
        confidence estimation, batch screening, and local session analysis history.

        **Processing flow**
        1. RGB conversion and EXIF orientation correction
        2. Resize to 224 × 224 pixels
        3. MobileNetV2-compatible preprocessing
        4. Transfer-learned feature extraction and softmax classification
        5. Confidence, quality, and disease-guidance reporting

        **Limitations**
        - A strong test result does not guarantee reliable field performance.
        - Lighting, crop species, camera quality, and unseen diseases affect predictions.
        - Recommendations are general guidance, not medical or professional treatment advice.
        """
    )
