"""
╔══════════════════════════════════════════════════════════════╗
║         Car Damage Detection AI — Streamlit Frontend         ║
║         Built for portfolio / production showcase            ║
╚══════════════════════════════════════════════════════════════╝
"""
import time
import numpy as np
import streamlit as st
st.cache_resource.clear()

import tensorflow as tf
from PIL import Image

# ──────────────────────────────────────────────
# PAGE CONFIG  (must be the very first st call)
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="Car Damage Detection AI",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ══════════════════════════════════════════════
# 1.  MODEL LOADING  (cached — runs once only)
# ══════════════════════════════════════════════
@st.cache_resource
def load_model():
    """
    يحمّل الموديل مرة واحدة بس ويحتفظ بيه في الذاكرة.
    ضع ملف الموديل في نفس مجلد app.py باسم: model.keras
    """
    model = tf.keras.models.load_model(r"C:\Users\MOHAMED ELSAYED\OneDrive\Desktop\Deep_Learning\Car_Damage_Detection\model.h5")
    return model


# ══════════════════════════════════════════════
# 2.  PREDICTION FUNCTION
# ══════════════════════════════════════════════
def predict_damage(uploaded_file):
    model = load_model()

    # 1) فتح الصورة والتأكد تماماً إنها RGB (حتى لو الموديل أبيض وأسود)
    img = Image.open(uploaded_file).convert("RGB")

    # 2) تغيير الحجم لـ 224x224 (الحجم القياسي لـ EfficientNet)
    # ملحوظة: الخطأ عندك بيقول 225، لو الموديل بتاعك متدرب على 225 خليها 225
    img = img.resize((224, 224))

    # 3) تحويلها لـ Numpy Array
    img_array = np.array(img, dtype=np.float32)

    # 4) إضافة بعد الـ Batch لتصبح (1, 224, 224, 3)
    img_array = np.expand_dims(img_array, axis=0)

    
    raw = model.predict(img_array, verbose=0)
    score = float(raw[0][0])

    # باقي الكود كما هو (فك التشفير)
    if score < 0.5:
        label = "Damaged"
        confidence = 1 - score
    else:
        label = "Not Damaged"
        confidence = score

    return label, confidence


# ══════════════════════════════════════════════
# 2.  CUSTOM CSS
# ══════════════════════════════════════════════
def load_custom_css():
    st.markdown(
        """
        <style>
        /* ── Google Fonts ── */
        @import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:ital,opsz,wght@0,9..40,300;0,9..40,400;0,9..40,500;1,9..40,300&display=swap');

        /* ── Global Reset ── */
        html, body, [class*="css"] {
            font-family: 'DM Sans', sans-serif;
            background: #0A0F1E;
            color: #E2E8F0;
        }

        /* Remove Streamlit default padding */
        .block-container { padding: 2rem 3rem 4rem 3rem !important; }
        #MainMenu, footer, header { visibility: hidden; }

        /* ── Animated gradient background ── */
        .stApp {
            background:
                radial-gradient(ellipse at 10% 20%, rgba(37,99,235,0.18) 0%, transparent 55%),
                radial-gradient(ellipse at 90% 80%, rgba(16,185,129,0.12) 0%, transparent 55%),
                radial-gradient(ellipse at 60% 10%, rgba(99,102,241,0.10) 0%, transparent 45%),
                #0A0F1E;
        }

        /* ── Hero Section ── */
        .hero-wrapper {
            text-align: center;
            padding: 3.5rem 1rem 2.5rem;
            position: relative;
        }
        .hero-badge {
            display: inline-block;
            background: rgba(37,99,235,0.18);
            border: 1px solid rgba(37,99,235,0.45);
            border-radius: 999px;
            padding: 0.35rem 1.1rem;
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: #93C5FD;
            margin-bottom: 1.2rem;
        }
        .hero-title {
            font-family: 'Syne', sans-serif;
            font-size: clamp(2.4rem, 5vw, 4rem);
            font-weight: 800;
            line-height: 1.1;
            background: linear-gradient(135deg, #FFFFFF 0%, #93C5FD 50%, #6EE7B7 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            margin-bottom: 1rem;
        }
        .hero-subtitle {
            font-size: 1.05rem;
            color: #94A3B8;
            max-width: 640px;
            margin: 0 auto 0.6rem;
            line-height: 1.7;
            font-weight: 300;
        }
        .hero-divider {
            width: 60px;
            height: 3px;
            background: linear-gradient(90deg, #2563EB, #10B981);
            border-radius: 999px;
            margin: 1.6rem auto 0;
        }

        /* ── Feature Cards ── */
        .cards-row {
            display: flex;
            gap: 1.2rem;
            margin: 2.5rem 0;
            flex-wrap: wrap;
        }
        .feat-card {
            flex: 1;
            min-width: 180px;
            background: rgba(255,255,255,0.045);
            border: 1px solid rgba(255,255,255,0.10);
            border-radius: 16px;
            padding: 1.4rem 1.3rem;
            backdrop-filter: blur(12px);
            transition: transform 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease;
            cursor: default;
        }
        .feat-card:hover {
            transform: translateY(-4px);
            border-color: rgba(37,99,235,0.4);
            box-shadow: 0 12px 40px rgba(37,99,235,0.15);
        }
        .feat-icon {
            font-size: 1.9rem;
            margin-bottom: 0.7rem;
            display: block;
        }
        .feat-title {
            font-family: 'Syne', sans-serif;
            font-weight: 700;
            font-size: 0.95rem;
            color: #F1F5F9;
            margin-bottom: 0.35rem;
        }
        .feat-desc {
            font-size: 0.82rem;
            color: #64748B;
            line-height: 1.55;
        }

        /* ── Section Labels ── */
        .section-label {
            font-family: 'Syne', sans-serif;
            font-size: 1.35rem;
            font-weight: 700;
            color: #F1F5F9;
            margin-bottom: 0.9rem;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }
        .section-label::after {
            content: '';
            flex: 1;
            height: 1px;
            background: rgba(255,255,255,0.08);
            margin-left: 0.8rem;
        }

        /* ── Upload Box ── */
        .upload-hint {
            background: rgba(37,99,235,0.07);
            border: 1.5px dashed rgba(37,99,235,0.4);
            border-radius: 16px;
            padding: 1.6rem;
            text-align: center;
            color: #64748B;
            font-size: 0.88rem;
            margin-bottom: 0.8rem;
            transition: border-color 0.2s;
        }
        .upload-hint:hover { border-color: rgba(37,99,235,0.7); }

        /* ── Image Preview Frame ── */
        .img-frame {
            border-radius: 16px;
            overflow: hidden;
            border: 1px solid rgba(255,255,255,0.10);
            box-shadow: 0 8px 32px rgba(0,0,0,0.4);
            background: rgba(0,0,0,0.3);
        }

        /* ── Analyze Button ── */
        .stButton > button {
            width: 100% !important;
            background: linear-gradient(135deg, #1D4ED8 0%, #2563EB 50%, #0EA5E9 100%) !important;
            color: white !important;
            border: none !important;
            border-radius: 12px !important;
            padding: 0.85rem 2rem !important;
            font-family: 'Syne', sans-serif !important;
            font-weight: 700 !important;
            font-size: 1.05rem !important;
            letter-spacing: 0.03em !important;
            transition: opacity 0.2s, transform 0.2s, box-shadow 0.2s !important;
            box-shadow: 0 6px 24px rgba(37,99,235,0.35) !important;
            cursor: pointer !important;
        }
        .stButton > button:hover {
            opacity: 0.92 !important;
            transform: translateY(-2px) !important;
            box-shadow: 0 10px 32px rgba(37,99,235,0.45) !important;
        }
        .stButton > button:active { transform: translateY(0) !important; }

        /* ── Result Card – Damaged ── */
        .result-damaged {
            background: linear-gradient(135deg, rgba(239,68,68,0.12) 0%, rgba(239,68,68,0.05) 100%);
            border: 1px solid rgba(239,68,68,0.35);
            border-radius: 20px;
            padding: 2rem 2.2rem;
            box-shadow: 0 0 40px rgba(239,68,68,0.08);
            animation: fadeSlideUp 0.45s ease;
        }
        /* ── Result Card – Not Damaged ── */
        .result-intact {
            background: linear-gradient(135deg, rgba(16,185,129,0.12) 0%, rgba(16,185,129,0.05) 100%);
            border: 1px solid rgba(16,185,129,0.35);
            border-radius: 20px;
            padding: 2rem 2.2rem;
            box-shadow: 0 0 40px rgba(16,185,129,0.08);
            animation: fadeSlideUp 0.45s ease;
        }
        .result-icon {
            font-size: 3.2rem;
            margin-bottom: 0.5rem;
            display: block;
        }
        .result-title {
            font-family: 'Syne', sans-serif;
            font-size: 1.7rem;
            font-weight: 800;
            margin-bottom: 0.3rem;
        }
        .result-label-damaged  { color: #F87171; }
        .result-label-intact   { color: #34D399; }
        .result-desc {
            font-size: 0.9rem;
            color: #94A3B8;
            margin-top: 0.5rem;
            line-height: 1.6;
        }

        /* ── Confidence Bar ── */
        .conf-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin: 1.2rem 0 0.4rem;
            font-size: 0.82rem;
            color: #94A3B8;
            font-weight: 500;
        }
        .conf-track {
            height: 8px;
            background: rgba(255,255,255,0.08);
            border-radius: 999px;
            overflow: hidden;
        }
        .conf-fill-damaged {
            height: 100%;
            background: linear-gradient(90deg, #EF4444, #F87171);
            border-radius: 999px;
            transition: width 1s ease;
        }
        .conf-fill-intact {
            height: 100%;
            background: linear-gradient(90deg, #10B981, #34D399);
            border-radius: 999px;
            transition: width 1s ease;
        }

        /* ── Tech Stack Cards ── */
        .tech-grid {
            display: flex;
            flex-wrap: wrap;
            gap: 0.9rem;
            margin-top: 0.8rem;
        }
        .tech-pill {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            background: rgba(255,255,255,0.04);
            border: 1px solid rgba(255,255,255,0.10);
            border-radius: 10px;
            padding: 0.55rem 1rem;
            font-size: 0.83rem;
            color: #CBD5E1;
            font-weight: 500;
            transition: border-color 0.2s, background 0.2s;
        }
        .tech-pill:hover {
            background: rgba(37,99,235,0.10);
            border-color: rgba(37,99,235,0.35);
        }

        /* ── Footer ── */
        .footer {
            text-align: center;
            padding: 2.5rem 1rem 1rem;
            border-top: 1px solid rgba(255,255,255,0.06);
            margin-top: 3rem;
            color: #475569;
            font-size: 0.82rem;
            letter-spacing: 0.03em;
        }
        .footer span { color: #2563EB; }

        /* ── Sidebar Overrides ── */
        [data-testid="stSidebar"] {
            background: rgba(10,15,30,0.95) !important;
            border-right: 1px solid rgba(255,255,255,0.07) !important;
        }
        [data-testid="stSidebar"] .block-container {
            padding: 1.5rem 1.2rem !important;
        }
        .sidebar-title {
            font-family: 'Syne', sans-serif;
            font-weight: 800;
            font-size: 1.05rem;
            color: #F1F5F9;
            margin-bottom: 0.2rem;
        }
        .sidebar-section {
            margin-top: 1.4rem;
            margin-bottom: 0.3rem;
            font-size: 0.7rem;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: #475569;
            font-weight: 600;
        }
        .sidebar-item {
            display: flex;
            align-items: flex-start;
            gap: 0.55rem;
            font-size: 0.83rem;
            color: #94A3B8;
            padding: 0.28rem 0;
            line-height: 1.5;
        }
        .sidebar-item b { color: #CBD5E1; }
        .map-pill {
            background: rgba(37,99,235,0.12);
            border: 1px solid rgba(37,99,235,0.25);
            border-radius: 8px;
            padding: 0.5rem 0.85rem;
            font-size: 0.82rem;
            margin-bottom: 0.4rem;
            color: #93C5FD;
        }
        .step-row {
            display: flex;
            gap: 0.7rem;
            align-items: flex-start;
            margin-bottom: 0.5rem;
            font-size: 0.83rem;
            color: #94A3B8;
        }
        .step-num {
            background: rgba(37,99,235,0.25);
            color: #93C5FD;
            border-radius: 999px;
            width: 20px;
            height: 20px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 0.7rem;
            font-weight: 700;
            flex-shrink: 0;
            margin-top: 1px;
        }

        /* ── Keyframes ── */
        @keyframes fadeSlideUp {
            from { opacity: 0; transform: translateY(18px); }
            to   { opacity: 1; transform: translateY(0);    }
        }
        @keyframes pulse {
            0%, 100% { opacity: 1; }
            50%       { opacity: 0.55; }
        }
        .pulse { animation: pulse 1.8s ease-in-out infinite; }

        /* ── Streamlit file-uploader cosmetics ── */
        [data-testid="stFileUploader"] {
            background: rgba(37,99,235,0.05) !important;
            border: 1.5px dashed rgba(37,99,235,0.35) !important;
            border-radius: 14px !important;
            padding: 0.5rem !important;
        }
        [data-testid="stFileUploader"]:hover {
            border-color: rgba(37,99,235,0.65) !important;
        }

        /* Progress bar color */
        .stProgress > div > div > div > div {
            background: linear-gradient(90deg, #2563EB, #10B981) !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════
# 3.  HERO HEADER
# ══════════════════════════════════════════════
def render_header():
    st.markdown(
        """
        <div class="hero-wrapper">
            <div class="hero-badge">🔬 Computer Vision &nbsp;·&nbsp; Deep Learning</div>
            <div class="hero-title">🚗 Car Damage Detection AI</div>
            <div class="hero-subtitle">
                Advanced Computer Vision System for Automated Vehicle Damage Assessment.
                Upload any vehicle image and let our deep-learning model instantly determine
                whether the vehicle is damaged or intact.
            </div>
            <div class="hero-divider"></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════
# 4.  FEATURE CARDS
# ══════════════════════════════════════════════
def render_feature_cards():
    cards = [
        ("⚡", "Instant Analysis",
        "Results delivered in milliseconds — no waiting, no queues."),
        ("🧠", "Deep Learning Powered",
        "CNN architecture trained on thousands of real vehicle images."),
        ("🎯", "High Accuracy Detection",
        "Robust classification validated across diverse lighting & angles."),
    ]
    cols = st.columns(len(cards), gap="medium")
    for col, (icon, title, desc) in zip(cols, cards):
        with col:
            st.markdown(
                f"""
                <div class="feat-card">
                    <span class="feat-icon">{icon}</span>
                    <div class="feat-title">{title}</div>
                    <div class="feat-desc">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ══════════════════════════════════════════════
# 5.  UPLOAD SECTION
# ══════════════════════════════════════════════
def render_upload_section():
    st.markdown('<div class="section-label">📤 Upload Vehicle Image</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader(
        label="Drag & drop a vehicle photo here, or click to browse",
        type=["jpg", "jpeg", "png"],
        label_visibility="visible",
    )
    return uploaded


# ══════════════════════════════════════════════
# 6.  RESULT CARD
# ══════════════════════════════════════════════
def render_result_card(prediction: str, confidence: float):
    pct      = int(confidence * 100)
    is_dmg   = (prediction == "Damaged")
    card_cls = "result-damaged"     if is_dmg else "result-intact"
    lbl_cls  = "result-label-damaged" if is_dmg else "result-label-intact"
    icon     = "🚨"                 if is_dmg else "✅"
    title    = "Vehicle Damage Detected" if is_dmg else "Vehicle Appears Intact"
    desc     = (
        "The AI system identified visible damage indicators in the uploaded vehicle image."
        if is_dmg else
        "No significant damage patterns were detected in the uploaded vehicle image."
    )
    fill_cls = "conf-fill-damaged" if is_dmg else "conf-fill-intact"

    st.markdown(
        f"""
        <div class="{card_cls}">
            <span class="result-icon">{icon}</span>
            <div class="result-title {lbl_cls}">{title}</div>
            <div class="result-desc">{desc}</div>
            <div class="conf-row">
                <span>Model Confidence</span>
                <span><b>{pct}%</b></span>
            </div>
            <div class="conf-track">
                <div class="{fill_cls}" style="width:{pct}%"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════
# 7.  TECH STACK SECTION
# ══════════════════════════════════════════════
def render_tech_stack():
    st.markdown(
        '<div class="section-label" style="margin-top:2.5rem;">⚙️ Technology Stack</div>',
        unsafe_allow_html=True,
    )
    techs = [
        ("🧩", "Streamlit"),
        ("🔥", "TensorFlow / Keras"),
        ("👁️", "Computer Vision"),
        ("🏗️", "CNN / Transfer Learning"),
        ("🐍", "Python 3.10+"),
        ("🖼️", "Pillow / OpenCV"),
        ("📊", "NumPy"),
    ]
    html = '<div class="tech-grid">'
    for icon, name in techs:
        html += f'<div class="tech-pill">{icon} {name}</div>'
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)


# ══════════════════════════════════════════════
# 8.  SIDEBAR
# ══════════════════════════════════════════════
def render_sidebar():
    with st.sidebar:
        st.markdown('<div class="sidebar-title">🚗 Car Damage AI</div>', unsafe_allow_html=True)
        st.markdown(
            '<div style="font-size:0.78rem;color:#475569;margin-bottom:1rem;">'
            'Automated Vehicle Inspection System</div>',
            unsafe_allow_html=True,
        )
        st.divider()

        # ── Project Info ──
        st.markdown('<div class="sidebar-section">Project Info</div>', unsafe_allow_html=True)
        items = [
            ("🤖", "Model Type",      "CNN / Transfer Learning"),
            ("📦", "Framework",       "TensorFlow 2.x / Keras"),
            ("🖼️", "Input Size",      "224 × 224 px"),
            ("📂", "Output Classes",  "2  (Binary)"),
        ]
        for icon, label, val in items:
            st.markdown(
                f'<div class="sidebar-item">{icon} <span><b>{label}:</b> {val}</span></div>',
                unsafe_allow_html=True,
            )

        # ── Class Mapping ──
        st.markdown('<div class="sidebar-section">Class Mapping</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="map-pill">🔴 &nbsp; Class 0 &nbsp;→&nbsp; <b>Damaged</b></div>'
            '<div class="map-pill">🟢 &nbsp; Class 1 &nbsp;→&nbsp; <b>Not Damaged</b></div>',
            unsafe_allow_html=True,
        )

        # ── Supported Formats ──
        st.markdown('<div class="sidebar-section">Supported Formats</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="sidebar-item">📄 JPG &nbsp;·&nbsp; JPEG &nbsp;·&nbsp; PNG</div>',
            unsafe_allow_html=True,
        )

        # ── Quick Steps ──
        st.markdown('<div class="sidebar-section">Quick Steps</div>', unsafe_allow_html=True)
        steps = [
            "Upload a clear vehicle image.",
            "Click ","Analyze Vehicle Condition",".",
            "View the AI result and confidence score.",
        ]
        for i, step in enumerate(steps, 1):
            st.markdown(
                f'<div class="step-row"><div class="step-num">{i}</div><span>{step}</span></div>',
                unsafe_allow_html=True,
            )

        # ── Developer ──
        st.markdown('<div class="sidebar-section">Developer</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="sidebar-item">👤 <span>Mohamed Elsayed Elbadwy</span></div>'
            '<div class="sidebar-item">🎓 <span>Computer Science — El-Shorouk Academy</span></div>',
            unsafe_allow_html=True,
        )


# ══════════════════════════════════════════════
# 9.  FOOTER
# ══════════════════════════════════════════════
def render_footer():
    st.markdown(
        """
        <div class="footer">
            Powered by <span>Artificial Intelligence</span> and <span>Computer Vision</span>
            &nbsp;·&nbsp; Car Damage Detection AI &nbsp;·&nbsp; All rights reserved
        </div>
        """,
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════
# 10.  MAIN APP
# ══════════════════════════════════════════════
def main():
    load_custom_css()
    render_sidebar()
    render_header()
    render_feature_cards()

    # ── Two-column layout ──
    col_upload, col_result = st.columns([1, 1], gap="large")

    with col_upload:
        uploaded_file = render_upload_section()

        # Preview uploaded image
        if uploaded_file is not None:
            st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)
            img = Image.open(uploaded_file)
            st.markdown('<div class="img-frame">', unsafe_allow_html=True)
            st.image(img, caption="Uploaded Vehicle Image", use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

            # Meta info pills
            st.markdown(
                f"""
                <div style="display:flex;gap:0.6rem;flex-wrap:wrap;margin-top:0.8rem;">
                    <div class="tech-pill">📐 {img.width} × {img.height} px</div>
                    <div class="tech-pill">🎨 {img.mode}</div>
                    <div class="tech-pill">📄 {uploaded_file.name}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with col_result:
        st.markdown(
            '<div class="section-label">🔍 Analysis Results</div>',
            unsafe_allow_html=True,
        )

        if uploaded_file is None:
            # Idle state
            st.markdown(
                """
                <div style="
                    background:rgba(255,255,255,0.03);
                    border:1px solid rgba(255,255,255,0.07);
                    border-radius:18px;
                    padding:3rem 2rem;
                    text-align:center;
                    color:#334155;">
                    <div style="font-size:3rem;margin-bottom:1rem;" class="pulse">🤖</div>
                    <div style="font-family:'Syne',sans-serif;font-size:1.05rem;color:#475569;">
                        Awaiting vehicle image…
                    </div>
                    <div style="font-size:0.8rem;color:#334155;margin-top:0.5rem;">
                        Upload an image on the left to begin analysis.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            # ── Analyze button ──
            if st.button("🔍 Analyze Vehicle Condition", use_container_width=True):
                # Animated loading sequence
                messages = [
                    "🔄 Processing image…",
                    "🧩 Extracting visual features…",
                    "🤖 Running AI model…",
                    "📊 Generating prediction…",
                ]
                progress_bar = st.progress(0)
                status_text  = st.empty()

                for i, msg in enumerate(messages):
                    status_text.markdown(
                        f'<div style="text-align:center;color:#94A3B8;font-size:0.9rem;">{msg}</div>',
                        unsafe_allow_html=True,
                    )
                    for j in range(25):
                        progress_bar.progress(int(i * 25 + j + 1))
                        time.sleep(0.015)

                progress_bar.empty()
                status_text.empty()

                # ── Run prediction ──
                prediction, confidence = predict_damage(uploaded_file)

                # Store in session state so result persists on reruns
                st.session_state["prediction"]  = prediction
                st.session_state["confidence"]  = confidence
                st.session_state["result_ready"] = True

            # ── Display result if available ──
            if st.session_state.get("result_ready"):
                render_result_card(
                    st.session_state["prediction"],
                    st.session_state["confidence"],
                )

                # ── Additional metrics row ──
                pct = int(st.session_state["confidence"] * 100)
                alt = 100 - pct
                m1, m2 = st.columns(2)
                with m1:
                    st.metric(
                        label="Prediction",
                        value=st.session_state["prediction"],
                    )
                with m2:
                    st.metric(
                        label="Confidence",
                        value=f"{pct}%",
                        delta=f"Alt class: {alt}%",
                        delta_color="off",
                    )

    # ── Tech Stack & Footer (full width) ──
    render_tech_stack()
    render_footer()

# ── Entry point ──
if __name__ == "__main__":
    main()