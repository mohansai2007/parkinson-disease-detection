"""
NeuroHelix 3D AI — Parkinson's Disease Detection
Streamlit App with 3D DNA/Neuron animated theme
"""

import streamlit as st
import numpy as np
from PIL import Image
import io
import os
import json
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# PAGE CONFIG  (must be FIRST streamlit call)
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NeuroHelix 3D AI — Parkinson's Detection",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────────────────────
# 3D DNA / NEURON ANIMATED BACKGROUND + GLOBAL CSS
# ─────────────────────────────────────────────────────────────
BG_CSS = """
<style>
/* ── Reset & base ── */
html, body, [data-testid="stApp"] {
    background: #03091a !important;
    color: #e2e8f0 !important;
    font-family: 'Segoe UI', system-ui, sans-serif !important;
}
[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stSidebar"] { background: #060f28 !important; }
.block-container { padding-top: 1rem !important; }

/* ── Full-screen fixed animated background ── */
#neuro-bg {
    position: fixed;
    top: 0; left: 0;
    width: 100vw; height: 100vh;
    z-index: 0;
    pointer-events: none;
    overflow: hidden;
}

/* ── Neuron SVG network layer ── */
#neuron-svg {
    position: absolute;
    top: 0; left: 0;
    width: 100%; height: 100%;
    opacity: 0.18;
    animation: pulse-net 6s ease-in-out infinite alternate;
}
@keyframes pulse-net {
    from { opacity: 0.12; } to { opacity: 0.25; }
}

/* ── Left DNA helix ── */
.dna-side {
    position: absolute;
    top: 50%;
    transform: translateY(-50%);
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 6px;
    perspective: 400px;
    animation: dna-float 8s ease-in-out infinite alternate;
}
.dna-side.left  { left: 12px; }
.dna-side.right { right: 12px; }
@keyframes dna-float {
    from { transform: translateY(-52%) rotateY(0deg); }
    to   { transform: translateY(-48%) rotateY(360deg); }
}
.rung {
    display: flex;
    align-items: center;
    gap: 2px;
    transform-style: preserve-3d;
}
.rung .ball {
    width: 7px; height: 7px;
    border-radius: 50%;
    animation: ball-glow 2s ease-in-out infinite alternate;
}
.rung .ball.a { background: #00f5d4; box-shadow: 0 0 6px #00f5d4; }
.rung .ball.b { background: #a78bfa; box-shadow: 0 0 6px #a78bfa; }
.rung .bar {
    width: 22px; height: 2px;
    border-radius: 1px;
}
.rung .bar.ab { background: linear-gradient(90deg, #00f5d4, #a78bfa); }
@keyframes ball-glow {
    from { box-shadow: 0 0 4px currentColor; }
    to   { box-shadow: 0 0 12px currentColor; }
}

/* ── Foreground content sits above bg ── */
.main-content {
    position: relative;
    z-index: 10;
}

/* ── Header ── */
.nh-header {
    text-align: center;
    padding: 1.4rem 1rem 0.6rem;
    background: linear-gradient(135deg, rgba(0,245,212,0.08) 0%, rgba(167,139,250,0.08) 100%);
    border: 1px solid rgba(0,245,212,0.2);
    border-radius: 16px;
    margin-bottom: 1.2rem;
    backdrop-filter: blur(10px);
}
.nh-title {
    font-size: 2rem;
    font-weight: 800;
    background: linear-gradient(90deg, #00f5d4, #38bdf8, #a78bfa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0;
}
.nh-sub {
    color: #94a3b8;
    font-size: 0.9rem;
    margin-top: 0.3rem;
}

/* ── Upload zone ── */
[data-testid="stFileUploader"] {
    background: rgba(0,245,212,0.04) !important;
    border: 2px dashed rgba(0,245,212,0.35) !important;
    border-radius: 12px !important;
    padding: 0.5rem !important;
}
[data-testid="stFileUploader"] label {
    color: #00f5d4 !important;
    font-weight: 600 !important;
}

/* ── Metric cards ── */
.metric-row { display: flex; gap: 12px; margin: 0.8rem 0; flex-wrap: wrap; }
.metric-card {
    flex: 1; min-width: 130px;
    background: rgba(10, 20, 50, 0.75);
    border-radius: 14px;
    border: 1px solid rgba(56, 189, 248, 0.25);
    padding: 14px 10px;
    text-align: center;
    backdrop-filter: blur(10px);
    transition: transform 0.3s, border-color 0.3s;
}
.metric-card:hover { transform: translateY(-3px); border-color: rgba(0,245,212,0.5); }
.metric-card .mc-label { font-size: 0.72rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.07em; }
.metric-card .mc-value { font-size: 1.9rem; font-weight: 800; margin: 4px 0 2px; }
.metric-card .mc-sub   { font-size: 0.65rem; color: #64748b; }
.mc-acc  .mc-value { color: #00f5d4; text-shadow: 0 0 10px rgba(0,245,212,0.5); }
.mc-prec .mc-value { color: #38bdf8; text-shadow: 0 0 10px rgba(56,189,248,0.5); }
.mc-rec  .mc-value { color: #a78bfa; text-shadow: 0 0 10px rgba(167,139,250,0.5); }
.mc-f1   .mc-value { color: #fb7185; text-shadow: 0 0 10px rgba(251,113,133,0.5); }

/* ── Result banner ── */
.result-pd {
    background: linear-gradient(135deg, rgba(251,113,133,0.15), rgba(251,113,133,0.05));
    border: 1px solid rgba(251,113,133,0.4);
    border-radius: 12px;
    padding: 14px 18px;
    text-align: center;
    color: #fb7185;
    font-size: 1.3rem;
    font-weight: 700;
    margin: 0.8rem 0;
}
.result-healthy {
    background: linear-gradient(135deg, rgba(0,245,212,0.15), rgba(0,245,212,0.05));
    border: 1px solid rgba(0,245,212,0.4);
    border-radius: 12px;
    padding: 14px 18px;
    text-align: center;
    color: #00f5d4;
    font-size: 1.3rem;
    font-weight: 700;
    margin: 0.8rem 0;
}

/* ── Probability bar ── */
.prob-bar-wrap { margin: 0.5rem 0 1rem; }
.prob-label { font-size: 0.8rem; color: #94a3b8; margin-bottom: 4px; }
.prob-bar-bg {
    height: 10px; border-radius: 6px;
    background: rgba(255,255,255,0.08);
    overflow: hidden;
}
.prob-bar-fill {
    height: 100%; border-radius: 6px;
    background: linear-gradient(90deg, #00f5d4, #fb7185);
    transition: width 0.6s ease;
}

/* ── Section titles ── */
.sec-title {
    font-size: 0.85rem;
    font-weight: 700;
    color: #38bdf8;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin: 1rem 0 0.4rem;
    border-bottom: 1px solid rgba(56,189,248,0.2);
    padding-bottom: 4px;
}

/* ── Model comparison table ── */
.bench-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.82rem;
}
.bench-table th {
    background: rgba(0,245,212,0.1);
    color: #00f5d4;
    padding: 8px 10px;
    text-align: center;
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}
.bench-table td {
    padding: 8px 10px;
    text-align: center;
    border-bottom: 1px solid rgba(255,255,255,0.05);
    color: #e2e8f0;
}
.bench-table tr:hover td { background: rgba(56,189,248,0.07); }
.best-cell { color: #00f5d4; font-weight: 700; }

/* ── Disclaimer ── */
.disclaimer {
    background: rgba(251,113,133,0.06);
    border-left: 3px solid #fb7185;
    border-radius: 0 8px 8px 0;
    padding: 10px 14px;
    font-size: 0.75rem;
    color: #94a3b8;
    margin-top: 1.2rem;
}

/* ── Streamlit elements override ── */
[data-testid="stTabs"] [role="tab"] {
    color: #94a3b8 !important;
    font-weight: 600 !important;
}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
    color: #00f5d4 !important;
    border-bottom: 2px solid #00f5d4 !important;
}
[data-testid="stButton"] > button {
    background: linear-gradient(135deg, #00f5d4, #38bdf8) !important;
    color: #03091a !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 8px !important;
}
[data-testid="stButton"] > button:hover {
    opacity: 0.88 !important;
    transform: translateY(-1px) !important;
}
div[data-testid="stSelectbox"] label,
div[data-testid="stSlider"] label { color: #94a3b8 !important; }
</style>
"""

# Build DNA helix side bars
def _dna_side(cls):
    rungs = ""
    colors = [("#00f5d4","#a78bfa"), ("#38bdf8","#fb7185"), ("#a78bfa","#00f5d4"),
              ("#fb7185","#38bdf8"), ("#00f5d4","#fb7185"), ("#38bdf8","#a78bfa")]
    for i in range(24):
        ca, cb = colors[i % len(colors)]
        rungs += f"""
        <div class="rung" style="transform:rotateY({i*15}deg) translateZ(14px)">
          <div class="ball a" style="background:{ca};box-shadow:0 0 6px {ca}"></div>
          <div class="bar ab"></div>
          <div class="ball b" style="background:{cb};box-shadow:0 0 6px {cb}"></div>
        </div>"""
    return f'<div class="dna-side {cls}">{rungs}</div>'

NEURON_SVG = """
<svg id="neuron-svg" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 700">
  <defs>
    <radialGradient id="ng" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="#38bdf8" stop-opacity="0.9"/>
      <stop offset="100%" stop-color="#38bdf8" stop-opacity="0"/>
    </radialGradient>
    <filter id="glow"><feGaussianBlur stdDeviation="2.5" result="b"/>
      <feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
  </defs>
  <!-- axons -->
  <line x1="600" y1="350" x2="200" y2="150" stroke="#00f5d4" stroke-width="1.2" opacity="0.5">
    <animate attributeName="opacity" values="0.3;0.8;0.3" dur="3s" repeatCount="indefinite"/>
  </line>
  <line x1="600" y1="350" x2="950" y2="120" stroke="#a78bfa" stroke-width="1.2" opacity="0.5">
    <animate attributeName="opacity" values="0.5;0.2;0.5" dur="4s" repeatCount="indefinite"/>
  </line>
  <line x1="600" y1="350" x2="1100" y2="400" stroke="#38bdf8" stroke-width="1.2" opacity="0.5">
    <animate attributeName="opacity" values="0.4;0.9;0.4" dur="2.5s" repeatCount="indefinite"/>
  </line>
  <line x1="600" y1="350" x2="100" y2="500" stroke="#fb7185" stroke-width="1.2" opacity="0.5">
    <animate attributeName="opacity" values="0.6;0.2;0.6" dur="3.8s" repeatCount="indefinite"/>
  </line>
  <line x1="600" y1="350" x2="700" y2="620" stroke="#00f5d4" stroke-width="1.2" opacity="0.5">
    <animate attributeName="opacity" values="0.3;0.7;0.3" dur="5s" repeatCount="indefinite"/>
  </line>
  <line x1="600" y1="350" x2="300" y2="600" stroke="#a78bfa" stroke-width="1" opacity="0.4">
    <animate attributeName="opacity" values="0.2;0.6;0.2" dur="4.5s" repeatCount="indefinite"/>
  </line>
  <!-- secondary connections -->
  <line x1="200" y1="150" x2="80" y2="80" stroke="#00f5d4" stroke-width="0.8" opacity="0.3"/>
  <line x1="200" y1="150" x2="350" y2="60" stroke="#38bdf8" stroke-width="0.8" opacity="0.3"/>
  <line x1="950" y1="120" x2="1050" y2="40" stroke="#a78bfa" stroke-width="0.8" opacity="0.3"/>
  <line x1="1100" y1="400" x2="1180" y2="280" stroke="#38bdf8" stroke-width="0.8" opacity="0.3"/>
  <line x1="1100" y1="400" x2="1150" y2="560" stroke="#fb7185" stroke-width="0.8" opacity="0.3"/>
  <!-- nodes -->
  <circle cx="600" cy="350" r="12" fill="url(#ng)" filter="url(#glow)">
    <animate attributeName="r" values="10;14;10" dur="2s" repeatCount="indefinite"/>
  </circle>
  <circle cx="200" cy="150" r="6" fill="#00f5d4" opacity="0.7" filter="url(#glow)">
    <animate attributeName="opacity" values="0.4;1;0.4" dur="2.8s" repeatCount="indefinite"/>
  </circle>
  <circle cx="950" cy="120" r="6" fill="#a78bfa" opacity="0.7" filter="url(#glow)">
    <animate attributeName="opacity" values="0.6;1;0.6" dur="3.2s" repeatCount="indefinite"/>
  </circle>
  <circle cx="1100" cy="400" r="6" fill="#38bdf8" opacity="0.7" filter="url(#glow)">
    <animate attributeName="opacity" values="0.5;1;0.5" dur="2.3s" repeatCount="indefinite"/>
  </circle>
  <circle cx="100" cy="500" r="5" fill="#fb7185" opacity="0.6" filter="url(#glow)">
    <animate attributeName="opacity" values="0.3;0.9;0.3" dur="4s" repeatCount="indefinite"/>
  </circle>
  <circle cx="700" cy="620" r="5" fill="#00f5d4" opacity="0.6" filter="url(#glow)">
    <animate attributeName="opacity" values="0.4;0.8;0.4" dur="3.5s" repeatCount="indefinite"/>
  </circle>
  <circle cx="300" cy="600" r="4" fill="#a78bfa" opacity="0.5" filter="url(#glow)">
    <animate attributeName="opacity" values="0.2;0.7;0.2" dur="5s" repeatCount="indefinite"/>
  </circle>
  <!-- synaptic pulses -->
  <circle cx="600" cy="350" r="20" fill="none" stroke="#38bdf8" stroke-width="1" opacity="0.4">
    <animate attributeName="r" values="12;60;12" dur="4s" repeatCount="indefinite"/>
    <animate attributeName="opacity" values="0.6;0;0.6" dur="4s" repeatCount="indefinite"/>
  </circle>
</svg>"""

BG_HTML = f"""
<div id="neuro-bg">
  {NEURON_SVG}
  {_dna_side("left")}
  {_dna_side("right")}
</div>
"""

st.markdown(BG_CSS, unsafe_allow_html=True)
st.markdown(BG_HTML, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# MODEL LOADING — trained models + genuine evaluation metrics
# ─────────────────────────────────────────────────────────────
IMG_SIZE = (224, 224)
MODEL_NAMES = ["Scratch CNN", "VGG16", "ResNet50"]
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATHS = {
    "Scratch CNN": os.path.join(BASE_DIR, "models", "scratch_cnn.keras"),
    "VGG16": os.path.join(BASE_DIR, "models", "vgg16_pd.keras"),
    "ResNet50": os.path.join(BASE_DIR, "models", "resnet50_pd.keras"),
}
METRICS_PATH = os.path.join(BASE_DIR, "models", "model_metrics.json")
METRIC_KEYS = {
    "Scratch CNN": "Scratch_CNN",
    "VGG16": "VGG16",
    "ResNet50": "ResNet50",
}


@st.cache_data(show_spinner=False)
def load_metrics():
    """Read the actual held-out test-set metrics exported from Colab."""
    if not os.path.exists(METRICS_PATH):
        return {}
    try:
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            payload = json.load(f)
        return payload.get("models", payload)
    except (OSError, json.JSONDecodeError, TypeError):
        return {}


@st.cache_resource(show_spinner=False)
def load_models():
    """Load each trained model independently; never substitute a demo model."""
    import tensorflow as tf

    # This custom layer is embedded in the exported VGG16 and ResNet50 models.
    # It converts RGB to BGR and subtracts ImageNet channel means.
    class ImageNetCaffePreprocess(tf.keras.layers.Layer):
        def call(self, inputs):
            bgr = tf.reverse(inputs, axis=[-1])
            means = tf.constant([103.939, 116.779, 123.68], dtype=bgr.dtype)
            return bgr - means

        def get_config(self):
            return super().get_config()

    custom_objects = {"ImageNetCaffePreprocess": ImageNetCaffePreprocess}
    loaded = {}
    errors = {}

    for name, path in MODEL_PATHS.items():
        if not os.path.isfile(path):
            errors[name] = f"Model file not found: {os.path.relpath(path, BASE_DIR)}"
            continue
        try:
            loaded[name] = tf.keras.models.load_model(
                path, custom_objects=custom_objects, compile=False
            )
        except Exception as exc:
            errors[name] = f"{type(exc).__name__}: {exc}"

    return loaded, errors


def predict_image(img_pil, model, threshold=0.5):
    """Predict from raw RGB pixels; preprocessing is already inside each model."""
    img = img_pil.convert("RGB").resize(IMG_SIZE)
    arr = np.asarray(img, dtype=np.float32)  # keep pixel range 0–255
    arr = np.expand_dims(arr, axis=0)
    prediction = np.asarray(model.predict(arr, verbose=0)).reshape(-1)
    if prediction.size == 0:
        raise ValueError("The model returned an empty prediction.")
    prob = float(prediction[0])
    if not np.isfinite(prob):
        raise ValueError("The model returned an invalid probability.")
    prob = float(np.clip(prob, 0.0, 1.0))
    label = "Parkinson's Detected" if prob >= threshold else "Healthy"
    return prob, label


def get_model_metrics(metrics_payload, display_name):
    """Return the metric dictionary for a display name, if available."""
    source_key = METRIC_KEYS[display_name]
    metrics = metrics_payload.get(source_key, {})
    if not isinstance(metrics, dict):
        return {}
    return metrics


def metric_value(metrics, key):
    """Format a metric as a percentage; show unavailable values honestly."""
    value = metrics.get(key)
    try:
        value = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if not np.isfinite(value):
        return "N/A"
    return f"{value:.1%}"


# ─────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────
st.markdown("""
<div class="nh-header">
  <p class="nh-title">🧬 NeuroHelix 3D AI</p>
  <p class="nh-sub">Parkinson's Disease Detection · Deep Learning · Spiral & Wave Analysis</p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# LOAD MODELS + METRICS
# ─────────────────────────────────────────────────────────────
with st.spinner("🔬 Initialising neural models…"):
    try:
        models, model_errors = load_models()
        metrics_payload = load_metrics()
        load_ok = True
    except Exception as exc:
        models, model_errors, metrics_payload = {}, {"Application": str(exc)}, {}
        load_ok = False

available_models = [name for name in MODEL_NAMES if name in models]
if model_errors:
    with st.expander("Model loading details", expanded=not available_models):
        for model_name, error in model_errors.items():
            st.warning(f"**{model_name}:** {error}")

if not available_models:
    st.error(
        "No trained models could be loaded. Check that the three .keras files "
        "are present in the repository's models/ folder and that requirements.txt "
        "contains a compatible TensorFlow version."
    )

if not metrics_payload:
    st.warning(
        "The evaluation metrics file (models/model_metrics.json) could not be read. "
        "Predictions may still run, but benchmark metrics will show as unavailable."
    )

if "history" not in st.session_state:
    st.session_state.history = []

# ─────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["🧬 Synaptic Screening", "📊 Cohort Benchmark"])

# ═════════════════════════════════════════════════════════════
# TAB 1 — MULTI-IMAGE SCREENING + SESSION HISTORY
# ═════════════════════════════════════════════════════════════
with tab1:
    col_upload, col_results = st.columns([1, 1.4], gap="large")

    with col_upload:
        st.markdown('<p class="sec-title">🖼️ Upload Drawings</p>', unsafe_allow_html=True)
        uploaded_files = st.file_uploader(
            "Upload one or more spiral or wave drawings (PNG / JPG)",
            type=["png", "jpg", "jpeg"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )

        st.markdown('<p class="sec-title">⚙️ Settings</p>', unsafe_allow_html=True)
        if available_models:
            sel_model = st.selectbox("Active Model", available_models, index=0)
            selected_metrics = get_model_metrics(metrics_payload, sel_model)
            recommended_threshold = float(selected_metrics.get("opt_threshold", 0.5))
            recommended_threshold = float(np.clip(recommended_threshold, 0.1, 0.9))
            threshold = st.slider(
                "Classification Threshold",
                0.1, 0.9, recommended_threshold, 0.01,
                key=f"threshold_{sel_model}",
                help="The default is the model's optimal threshold from Colab evaluation. "
                     "You can adjust it for experimentation.",
            )
        else:
            sel_model = None
            threshold = 0.5
            st.info("Model settings are unavailable until a trained model loads.")

        analyse_btn = st.button(
            "🔬 Analyse Uploaded Drawings",
            use_container_width=True,
            disabled=not uploaded_files or not available_models,
        )

        if uploaded_files:
            st.caption(f"{len(uploaded_files)} image(s) selected.")
            for file in uploaded_files:
                try:
                    preview = Image.open(io.BytesIO(file.getvalue())).convert("RGB")
                    st.image(preview, caption=file.name, use_container_width=True)
                except Exception:
                    st.warning(f"Could not preview {file.name}.")

        if analyse_btn and uploaded_files and sel_model:
            completed = 0
            with st.spinner("Synaptic analysis in progress…"):
                for file in uploaded_files:
                    try:
                        image_bytes = file.getvalue()
                        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
                        probability, prediction_label = predict_image(
                            image, models[sel_model], threshold
                        )
                        st.session_state.history.append({
                            "filename": file.name,
                            "image_bytes": image_bytes,
                            "model": sel_model,
                            "prob": probability,
                            "label": prediction_label,
                            "pred": 1 if prediction_label.startswith("Parkinson") else 0,
                            "threshold": threshold,
                            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        })
                        completed += 1
                    except Exception as exc:
                        st.error(f"Could not analyse {file.name}: {exc}")
            if completed:
                st.success(f"Analysis completed for {completed} image(s).")

    with col_results:
        st.markdown('<p class="sec-title">📡 Latest Diagnosis</p>', unsafe_allow_html=True)

        if st.session_state.history:
            latest = st.session_state.history[-1]
            st.image(
                Image.open(io.BytesIO(latest["image_bytes"])).convert("RGB"),
                caption=f"Latest image: {latest['filename']}",
                use_container_width=True,
            )
            is_pd = latest["pred"] == 1
            pd_prob = latest["prob"]
            healthy_prob = 1.0 - pd_prob
            label = latest["label"]

            if is_pd:
                st.markdown(
                    f'<div class="result-pd">⚠️ {label}<br>'
                    f'<span style="font-size:0.85rem;font-weight:400;">'
                    f'PD probability: {pd_prob:.1%}</span></div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div class="result-healthy">✅ {label}<br>'
                    f'<span style="font-size:0.85rem;font-weight:400;">'
                    f'Healthy probability: {healthy_prob:.1%}</span></div>',
                    unsafe_allow_html=True,
                )

            fill_pct = int(pd_prob * 100)
            st.markdown(
                f"""<div class="prob-bar-wrap">
                  <div class="prob-label">Parkinson's probability — {pd_prob:.1%}</div>
                  <div class="prob-bar-bg">
                    <div class="prob-bar-fill" style="width:{fill_pct}%"></div>
                  </div>
                </div>""",
                unsafe_allow_html=True,
            )
            st.caption(
                f"Model: {latest['model']} · Threshold: {latest['threshold']:.3f} "
                f"· Analysed: {latest['time']}"
            )

            # These are held-out test-set metrics, not values calculated from one upload.
            latest_metrics = get_model_metrics(metrics_payload, latest["model"])
            st.markdown(
                '<p class="sec-title">📈 Model Performance Metrics</p>',
                unsafe_allow_html=True,
            )
            st.markdown(f"""
            <div class="metric-row">
              <div class="metric-card mc-acc">
                <div class="mc-label">Accuracy</div>
                <div class="mc-value">{metric_value(latest_metrics, 'accuracy')}</div>
                <div class="mc-sub">{latest['model']} · test set</div>
              </div>
              <div class="metric-card mc-prec">
                <div class="mc-label">Precision (PD)</div>
                <div class="mc-value">{metric_value(latest_metrics, 'precision')}</div>
                <div class="mc-sub">positive class = PD</div>
              </div>
              <div class="metric-card mc-rec">
                <div class="mc-label">Recall (PD)</div>
                <div class="mc-value">{metric_value(latest_metrics, 'recall')}</div>
                <div class="mc-sub">sensitivity</div>
              </div>
              <div class="metric-card mc-f1">
                <div class="mc-label">F1 Score</div>
                <div class="mc-value">{metric_value(latest_metrics, 'f1')}</div>
                <div class="mc-sub">harmonic mean</div>
              </div>
            </div>""", unsafe_allow_html=True)
            st.caption(
                "Benchmark metrics are measured on the labelled test set during model "
                "evaluation. A single uploaded image provides a prediction and probability, "
                "not enough information to calculate accuracy, precision, recall or F1."
            )

            history = st.session_state.history
            total = len(history)
            pd_count = sum(item["pred"] for item in history)
            mean_pd_probability = sum(item["prob"] for item in history) / total
            st.markdown(f"""
            <div style="margin-top:0.6rem;padding:10px 14px;
                        background:rgba(56,189,248,0.07);border-radius:10px;
                        border:1px solid rgba(56,189,248,0.15);
                        font-size:0.78rem;color:#94a3b8;">
              🔬 <b style="color:#38bdf8;">Session:</b>
              {total} image(s) analysed &nbsp;·&nbsp;
              PD predictions: <b style="color:#fb7185;">{pd_count}</b> &nbsp;·&nbsp;
              Healthy predictions: <b style="color:#00f5d4;">{total - pd_count}</b> &nbsp;·&nbsp;
              Average PD probability: <b style="color:#a78bfa;">{mean_pd_probability:.1%}</b>
            </div>""", unsafe_allow_html=True)

        else:
            st.markdown("""
            <div style="text-align:center;padding:3rem 1rem;color:#475569;">
              <div style="font-size:3rem;margin-bottom:1rem;">🧬</div>
              <div style="font-size:1rem;font-weight:600;color:#64748b;">
                Upload drawings and click Analyse
              </div>
              <div style="font-size:0.8rem;margin-top:0.5rem;color:#475569;">
                The latest prediction will remain visible during this session.
              </div>
            </div>
            """, unsafe_allow_html=True)

    # History remains available after later uploads; newest entry appears first.
    st.markdown('<p class="sec-title">🗂️ Analysis History</p>', unsafe_allow_html=True)
    if st.session_state.history:
        history_rows = [
            {
                "Time": item["time"],
                "Image": item["filename"],
                "Model": item["model"],
                "Prediction": item["label"],
                "PD Probability": f"{item['prob']:.1%}",
                "Threshold": f"{item['threshold']:.3f}",
            }
            for item in reversed(st.session_state.history)
        ]
        st.dataframe(history_rows, use_container_width=True, hide_index=True)
        if st.button("🗑️ Clear Session History"):
            st.session_state.history = []
            st.rerun()
    else:
        st.caption("No images analysed in this session yet.")

# ═════════════════════════════════════════════════════════════
# TAB 2 — COHORT BENCHMARK
# ═════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<p class="sec-title">🏆 Model Performance Benchmark</p>', unsafe_allow_html=True)

    bench_rows = []
    for model_name in MODEL_NAMES:
        metrics = get_model_metrics(metrics_payload, model_name)
        bench_rows.append({
            "Model": model_name,
            "Accuracy": metric_value(metrics, "accuracy"),
            "Precision (PD)": metric_value(metrics, "precision"),
            "Recall (PD)": metric_value(metrics, "recall"),
            "F1 Score": metric_value(metrics, "f1"),
            "AUC": metric_value(metrics, "auc"),
        })

    st.dataframe(bench_rows, use_container_width=True, hide_index=True)
    st.caption(
        "All values above come from the exported Colab test-set evaluation. "
        "They do not change when a new image is uploaded."
    )

    st.markdown(
        '<p class="sec-title" style="margin-top:1.5rem;">🔬 Architecture Details</p>',
        unsafe_allow_html=True,
    )
    arch_col1, arch_col2, arch_col3 = st.columns(3)
    for col, name, detail, color in zip(
        [arch_col1, arch_col2, arch_col3],
        ["Scratch CNN", "VGG16", "ResNet50"],
        [
            "4-block convolutional network\nGlobalAveragePooling2D\nDropout\nTrained from scratch",
            "ImageNet pre-trained backbone\nFine-tuned for drawing classification\nCaffe-style preprocessing",
            "ImageNet pre-trained backbone\nFine-tuned for drawing classification\nCaffe-style preprocessing",
        ],
        ["#00f5d4", "#38bdf8", "#a78bfa"],
    ):
        with col:
            st.markdown(f"""
            <div style="background:rgba(10,20,50,0.7);border:1px solid {color}44;
                        border-radius:12px;padding:14px;text-align:center;
                        backdrop-filter:blur(8px);">
              <div style="color:{color};font-weight:700;font-size:0.9rem;margin-bottom:8px;">{name}</div>
              <pre style="color:#94a3b8;font-size:0.72rem;margin:0;
                          font-family:monospace;white-space:pre-wrap;">{detail}</pre>
            </div>""", unsafe_allow_html=True)

    st.markdown("""
    <div class="disclaimer" style="margin-top:1.5rem;">
      ⚕️ <strong>Medical Disclaimer:</strong> This tool is for educational and research purposes only.
      It is NOT a certified medical device and should NOT replace professional medical advice,
      diagnosis, or treatment. Always consult a qualified neurologist.
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────
st.markdown("""
<hr style="border:none;border-top:1px solid rgba(255,255,255,0.08);margin:1.5rem 0 0.5rem"/>
<p style="text-align:center;color:#334155;font-size:0.72rem;">
  NeuroHelix 3D AI · Dataset: kmader/parkinsons-drawings (Kaggle) ·
  Built with TensorFlow & Streamlit · MIT License
</p>
""", unsafe_allow_html=True)
