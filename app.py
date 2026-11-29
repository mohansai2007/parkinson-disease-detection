"""
NeuroHelix 3D AI — Parkinson's Disease Detection
Streamlit App with 3D DNA/Neuron animated theme
"""

import streamlit as st
import numpy as np
from PIL import Image
import io
import json
import os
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
# MODEL LOADING
# ─────────────────────────────────────────────────────────────
IMG_SIZE = (224, 224)

MODEL_NAMES = ["Scratch CNN", "VGG16", "ResNet50", "YOLO11n"]
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATHS = {
    "Scratch CNN": os.path.join(BASE_DIR, "models", "scratch_cnn.keras"),
    "VGG16": os.path.join(BASE_DIR, "models", "vgg16_pd.keras"),
    "ResNet50": os.path.join(BASE_DIR, "models", "resnet50_pd.keras"),
    "YOLO11n": os.path.join(BASE_DIR, "models", "yolo_parkinson.pt"),
}

METRICS_PATH = os.path.join(BASE_DIR, "models", "model_metrics.json")

@st.cache_data(show_spinner=False)
def load_metrics():
    try:
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            return json.load(f).get("models", {})
    except (OSError, json.JSONDecodeError):
        return {}

@st.cache_resource(show_spinner=False)
def load_models():
    import tensorflow as tf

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

    for name in ["Scratch CNN", "VGG16", "ResNet50"]:
        model_path = MODEL_PATHS[name]
        try:
            if not os.path.isfile(model_path):
                raise FileNotFoundError(model_path)
            loaded[name] = tf.keras.models.load_model(
                model_path, custom_objects=custom_objects, compile=False
            )
        except Exception as exc:
            errors[name] = f"{type(exc).__name__}: {exc}"

    try:
        from ultralytics import YOLO
        yolo_path = MODEL_PATHS["YOLO11n"]
        if not os.path.isfile(yolo_path):
            raise FileNotFoundError(yolo_path)
        loaded["YOLO11n"] = YOLO(yolo_path)
    except Exception as exc:
        errors["YOLO11n"] = f"{type(exc).__name__}: {exc}"

    return loaded, errors

def predict_image(img_pil, model, threshold=0.50, model_name=None):
    img = img_pil.convert("RGB").resize(IMG_SIZE)

    if model_name == "YOLO11n":
        result = model.predict(source=img, imgsz=224, verbose=False)[0]
        if result.probs is None:
            raise ValueError("YOLO returned no classification probabilities.")

        probabilities = result.probs.data.detach().cpu().numpy()
        names = result.names
        pd_index = next(
            (int(i) for i, name in names.items()
             if str(name).lower() == "parkinson"),
            None
        )
        if pd_index is None:
            raise ValueError("Parkinson class not found in YOLO model.")
        prob = float(probabilities[pd_index])
    else:
        arr = np.asarray(img, dtype=np.float32)[None, ...]
        prediction = np.asarray(model.predict(arr, verbose=0)).reshape(-1)
        if prediction.size == 0:
            raise ValueError("The model returned an empty prediction.")
        prob = float(prediction[0])

    if not np.isfinite(prob):
        raise ValueError("The model returned an invalid probability.")

    prob = float(np.clip(prob, 0.0, 1.0))
    label = "Parkinson's Detected" if prob >= threshold else "Healthy"
    return prob, label

metrics_payload = load_metrics()
MODEL_METRICS = {}

for display_name, key in {
    "Scratch CNN": "Scratch_CNN",
    "VGG16": "VGG16",
    "ResNet50": "ResNet50",
    "YOLO11n": "YOLO11n",
}.items():
    values = metrics_payload.get(key, {})
    MODEL_METRICS[display_name] = {
        "acc": values.get("accuracy", 0.0),
        "prec": values.get("precision", 0.0),
        "rec": values.get("recall", 0.0),
        "f1": values.get("f1", 0.0),
    }

with st.spinner("🔬 Initialising neural models…"):
    try:
        models, model_errors = load_models()
        load_ok = True
    except Exception as exc:
        models, model_errors = {}, {"General": str(exc)}
        load_ok = False

available_models = [name for name in MODEL_NAMES if name in models]
demo_mode = not bool(available_models)

if model_errors:
    st.subheader("Model loading diagnostics")
    for name, error in model_errors.items():
        st.error(f"{name} loading failed: {error}")
else:
    st.success("All four models loaded successfully.")

if demo_mode:
    st.error("No trained models could be loaded. Check the model files and dependencies.")

# HEADER
# ─────────────────────────────────────────────────────────────
st.markdown("""
<div class="nh-header">
  <p class="nh-title">🧬 NeuroHelix 3D AI</p>
  <p class="nh-sub">Parkinson's Disease Detection · Deep Learning · Spiral & Wave Analysis</p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# Models were already loaded above. Do not load them a second time.
if not available_models:
    st.error("No trained models could be loaded. Check the model files and dependencies.")
    st.stop()

# TABS
# ─────────────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["🧬 Synaptic Screening", "📊 Cohort Benchmark"])

# ═════════════════════════════════════════════════════════════
# TAB 1 — LIVE SCREENING
# ═════════════════════════════════════════════════════════════
with tab1:
    col_upload, col_results = st.columns([1, 1.4], gap="large")

    with col_upload:
        st.markdown('<p class="sec-title">🖼️ Upload Drawings</p>',
                    unsafe_allow_html=True)

        uploaded_files = st.file_uploader(
            "Upload up to 3 spiral or wave drawings (PNG / JPG)",
            type=["png", "jpg", "jpeg"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )

        if len(uploaded_files) > 3:
            st.warning("Maximum 3 images allowed. Only the first 3 will be analysed.")
            uploaded_files = uploaded_files[:3]

        if uploaded_files:
            st.caption(f"{len(uploaded_files)} image(s) selected")
            preview_columns = st.columns(min(len(uploaded_files), 3))

            for i, file in enumerate(uploaded_files):
                with preview_columns[i % len(preview_columns)]:
                    preview = Image.open(file).convert("RGB")
                    st.image(preview, caption=file.name, use_container_width=True)

        st.markdown('<p class="sec-title">⚙️ Settings</p>',
                    unsafe_allow_html=True)

        default_model_index = (
            available_models.index("ResNet50")
            if "ResNet50" in available_models else 0
        )

        sel_model = st.selectbox(
            "Active Model",
            available_models,
            index=default_model_index
        )

        threshold = st.slider(
            "Classification Threshold", 0.1, 0.9, 0.50, 0.01,
            help="Probability ≥ threshold → Parkinson's Detected"
        )

        run_btn = st.button(
            "🔬 Analyse Drawings",
            use_container_width=True
        )

    with col_results:
        st.markdown('<p class="sec-title">📡 Live Analysis Results</p>',
                    unsafe_allow_html=True)

        if uploaded_files and run_btn:
            results = []

            for file in uploaded_files:
                try:
                    img_pil = Image.open(file).convert("RGB")

                    with st.spinner(f"Analysing {file.name}..."):
                        prob, label = predict_image(
                            img_pil, models[sel_model], threshold, sel_model
                        )

                    results.append({
                        "name": file.name,
                        "prob": prob,
                        "label": label,
                        "image": img_pil,
                    })

                    if "history" not in st.session_state:
                        st.session_state.history = []

                    st.session_state.history.append({
                        "prob": prob,
                        "pred": 1 if label.startswith("Parkinson") else 0
                    })

                except Exception as exc:
                    st.error(f"Could not analyse {file.name}: {exc}")

            for result in results:
                prob = result["prob"]
                label = result["label"]
                is_pd = label.startswith("Parkinson")
                heal_prob = 1.0 - prob

                st.markdown(f"**📄 {result['name']}**")

                if is_pd:
                    st.markdown(
                        f'<div class="result-pd">⚠️ {label}<br>'
                        f'<span style="font-size:0.85rem;font-weight:400;">'
                        f'PD probability: {prob:.1%}</span></div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f'<div class="result-healthy">✅ {label}<br>'
                        f'<span style="font-size:0.85rem;font-weight:400;">'
                        f'Healthy probability: {heal_prob:.1%}</span></div>',
                        unsafe_allow_html=True,
                    )

                st.markdown(
                    f"""<div class="prob-bar-wrap">
                      <div class="prob-label">Parkinson's probability — {prob:.1%}</div>
                      <div class="prob-bar-bg">
                        <div class="prob-bar-fill" style="width:{int(prob * 100)}%"></div>
                      </div>
                    </div>""",
                    unsafe_allow_html=True,
                )

                st.divider()

            if results:
                st.caption(
                    f"Completed {len(results)} of {len(uploaded_files)} image analysis(es) "
                    f"using {sel_model}."
                )

        elif not uploaded_files:
            st.markdown("""
            <div style="text-align:center;padding:3rem 1rem;color:#475569;">
              <div style="font-size:3rem;margin-bottom:1rem;">🧬</div>
              <div style="font-size:1rem;font-weight:600;color:#64748b;">
                Upload up to 3 drawings to begin
              </div>
              <div style="font-size:0.8rem;margin-top:0.5rem;color:#475569;">
                Accepts PNG/JPG spiral or wave drawings
              </div>
            </div>
            """, unsafe_allow_html=True)

        elif not run_btn:
            st.info("Click **Analyse Drawings** to process the selected images.")

        # Model reference metrics
        m = MODEL_METRICS.get(sel_model, {})

        if m:
            st.markdown('<p class="sec-title">📈 Model Performance Metrics</p>',
                        unsafe_allow_html=True)

            st.markdown(f"""
            <div class="metric-row">
              <div class="metric-card mc-acc">
                <div class="mc-label">Accuracy</div>
                <div class="mc-value">{m['acc']:.1%}</div>
                <div class="mc-sub">{sel_model} · test set</div>
              </div>
              <div class="metric-card mc-prec">
                <div class="mc-label">Precision (PD)</div>
                <div class="mc-value">{m['prec']:.3f}</div>
                <div class="mc-sub">pos_label = PD class</div>
              </div>
              <div class="metric-card mc-rec">
                <div class="mc-label">Recall (PD)</div>
                <div class="mc-value">{m['rec']:.3f}</div>
                <div class="mc-sub">sensitivity</div>
              </div>
              <div class="metric-card mc-f1">
                <div class="mc-label">F1 Score</div>
                <div class="mc-value">{m['f1']:.3f}</div>
                <div class="mc-sub">harmonic mean</div>
              </div>
            </div>""", unsafe_allow_html=True)

        # Session scan summary
        if "history" not in st.session_state:
            st.session_state.history = []

        hist = st.session_state.history
        if hist:
            total = len(hist)
            pd_ct = sum(1 for item in hist if item["pred"] == 1)
            avg_conf = sum(item["prob"] for item in hist) / total

            st.markdown(f"""
            <div style="margin-top:0.6rem;padding:10px 14px;
                        background:rgba(56,189,248,0.07);border-radius:10px;
                        border:1px solid rgba(56,189,248,0.15);
                        font-size:0.78rem;color:#94a3b8;">
              🔬 <b style="color:#38bdf8;">Session:</b>
              {total} scan(s) &nbsp;·&nbsp;
              PD detected: <b style="color:#fb7185;">{pd_ct}</b> &nbsp;·&nbsp;
              Healthy: <b style="color:#00f5d4;">{total - pd_ct}</b> &nbsp;·&nbsp;
              Avg PD confidence: <b style="color:#a78bfa;">{avg_conf:.1%}</b>
            </div>""", unsafe_allow_html=True)

        if st.button("🔄 Reset Session"):
            st.session_state.history = []
            st.rerun()

# TAB 2 — COHORT BENCHMARK

with tab2:
    st.markdown('<p class="sec-title">🏆 Model Performance Benchmark</p>',
                unsafe_allow_html=True)

    bench_data = []
    for name in MODEL_NAMES:
        metrics = MODEL_METRICS.get(name, {})
        bench_data.append({
            "Model": name,
            "Accuracy": float(metrics.get("acc", 0)),
            "Precision": float(metrics.get("prec", 0)),
            "Recall": float(metrics.get("rec", 0)),
            "F1": float(metrics.get("f1", 0)),
        })

    best_accuracy = max((d["Accuracy"] for d in bench_data), default=0)

    rows = ""
    for d in bench_data:
        best = "best-cell" if d["Accuracy"] == best_accuracy else ""
        rows += f"""
        <tr>
          <td class="{best}" style="text-align:left;padding-left:14px;">{d['Model']}</td>
          <td class="{best}">{d['Accuracy']:.3f}</td>
          <td class="{best}">{d['Precision']:.3f}</td>
          <td class="{best}">{d['Recall']:.3f}</td>
          <td class="{best}">{d['F1']:.3f}</td>
        </tr>"""

    st.markdown(f"""
    <table class="bench-table">
      <thead>
        <tr>
          <th style="text-align:left;padding-left:14px;">Model</th>
          <th>Accuracy</th>
          <th>Precision (PD)</th>
          <th>Recall (PD)</th>
          <th>F1 Score</th>
        </tr>
      </thead>
      <tbody>{rows}</tbody>
    </table>
    """, unsafe_allow_html=True)

    st.markdown('<p class="sec-title" style="margin-top:1.5rem;">🔬 Architecture Details</p>',
                unsafe_allow_html=True)

    arch_columns = st.columns(4)

    architectures = [
        ("Scratch CNN", "4-block convolutional network\nGlobalAvgPool2D\nDropout\nTrained from scratch", "#00f5d4"),
        ("VGG16", "ImageNet pre-trained\nFine-tuned backbone\nCaffe preprocessing", "#38bdf8"),
        ("ResNet50", "ImageNet pre-trained\nResidual connections\nCaffe preprocessing", "#a78bfa"),
        ("YOLO11n", "YOLO11 nano\nImage classification\nHealthy / Parkinson classes", "#fb7185"),
    ]

    for col, (name, detail, color) in zip(arch_columns, architectures):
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

# FOOTER
# ─────────────────────────────────────────────────────────────
st.markdown("""
<hr style="border:none;border-top:1px solid rgba(255,255,255,0.08);margin:1.5rem 0 0.5rem"/>
<p style="text-align:center;color:#334155;font-size:0.72rem;">
  NeuroHelix 3D AI · Dataset: kmader/parkinsons-drawings (Kaggle) ·
  Built with TensorFlow & Streamlit · MIT License
</p>
""", unsafe_allow_html=True)
