"""RetinaTriage-AI screening app (Streamlit version).

Run locally:
    pip install -r requirements.txt
    streamlit run streamlit_app.py

Expected files next to this script (repo root):
    retinatriage_core.py
    retinatriage_b0_cam.onnx
    triage_config.json
    requirements.txt
"""
import os

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from retinatriage_core import InputError, Triage

st.set_page_config(
    page_title="RetinaTriage-AI",
    page_icon="👁",
    layout="wide",
    initial_sidebar_state="collapsed",
)

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_NAME = "retinatriage_b0_cam.onnx"
CONFIG_NAME = "triage_config.json"
COLOUR = {"Low": "#1F8A84", "Medium": "#E07B39", "High": "#C2453D"}
NEUTRAL = "#5E6C7B"

# --------------------------------------------------------------------------
# Styling
# --------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=Newsreader:opsz,wght@6..72,500;6..72,600&display=swap');

:root {
    --ink: #14263A;
    --ink-soft: #3F5266;
    --muted: #5E6C7B;
    --paper: #F3F6F8;
    --surface: #FFFFFF;
    --line: #D9E1E8;
    --brand: #17566B;
    --brand-dark: #0F4152;
    --focus: #2B7FD1;
    --radius: 10px;
}

/* ---- Base ---------------------------------------------------------- */
html, body, .stApp, [data-testid="stAppViewContainer"] {
    background: var(--paper) !important;
    color: var(--ink);
    font-family: 'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, sans-serif;
}
[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] { visibility: hidden; height: 0; }

.block-container {
    max-width: 1180px;
    padding-top: 2.2rem;
    padding-bottom: 4rem;
}

/* ---- Masthead -------------------------------------------------------- */
.rt-masthead {
    background: var(--surface);
    border: 1px solid var(--line);
    border-top: 4px solid var(--brand);
    border-radius: var(--radius);
    padding: 26px 32px 24px;
    margin-bottom: 28px;
}
.rt-masthead h1 {
    font-family: 'Newsreader', Georgia, serif;
    font-weight: 600;
    font-size: 2.5rem;
    line-height: 1.1;
    letter-spacing: -0.01em;
    color: var(--ink);
    margin: 0 0 10px;
    padding: 0;
}
.rt-masthead p {
    font-size: 1.02rem;
    line-height: 1.6;
    color: var(--ink-soft);
    margin: 0;
    max-width: 62ch;
}

/* ---- Panels (the two main columns) ---------------------------------- */
[data-testid="stHorizontalBlock"] { gap: 1.6rem; }

.rt-panel-title {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 1.3rem;
    font-weight: 600;
    color: var(--ink);
    margin: 0 0 10px;
}

/* ---- File uploader --------------------------------------------------- */
[data-testid="stFileUploader"] label p {
    font-weight: 500;
    color: var(--ink);
}
[data-testid="stFileUploaderDropzone"] {
    background: var(--surface);
    border: 1.5px dashed #9FB3C2;
    border-radius: var(--radius);
    padding: 22px;
    transition: border-color .15s ease, background .15s ease;
}
[data-testid="stFileUploaderDropzone"]:hover {
    border-color: var(--brand);
    background: #F8FBFC;
}
[data-testid="stFileUploaderDropzone"] button {
    border: 1px solid var(--brand);
    color: var(--brand);
    background: transparent;
    border-radius: 8px;
    font-weight: 500;
}
[data-testid="stFileUploaderDropzone"] button:hover {
    background: var(--brand);
    color: #fff;
}
[data-testid="stFileUploaderDropzone"] small,
[data-testid="stFileUploaderDropzoneInstructions"] span { color: var(--muted); }

/* ---- Buttons --------------------------------------------------------- */
.stButton > button {
    font-family: inherit;
    font-weight: 600;
    font-size: 1rem;
    letter-spacing: .01em;
    border-radius: 8px;
    padding: .65rem 1.8rem;
    transition: background .15s ease, box-shadow .15s ease;
}
.stButton > button[kind="primary"] {
    background: var(--brand);
    border: 1px solid var(--brand);
    color: #fff;
    box-shadow: 0 1px 2px rgba(20, 38, 58, .18);
}
.stButton > button[kind="primary"]:hover {
    background: var(--brand-dark);
    border-color: var(--brand-dark);
    box-shadow: 0 2px 6px rgba(20, 38, 58, .22);
}
.stButton > button:focus-visible,
[data-testid="stFileUploaderDropzone"] button:focus-visible {
    outline: 3px solid var(--focus);
    outline-offset: 2px;
}

/* ---- Images ---------------------------------------------------------- */
[data-testid="stImage"] img {
    border-radius: var(--radius);
    border: 1px solid var(--line);
    background: #0d1722;
}
[data-testid="stImageCaption"], [data-testid="stCaptionContainer"] {
    color: var(--muted);
    font-size: .85rem;
    font-weight: 500;
    text-align: left;
    margin-top: 6px;
}

/* ---- Result card ----------------------------------------------------- */
.rt-card {
    --accent: var(--muted);
    background: var(--surface);
    border: 1px solid var(--line);
    border-left: 8px solid var(--accent);
    border-radius: var(--radius);
    padding: 22px 26px 20px;
    box-shadow: 0 1px 3px rgba(20, 38, 58, .06);
}
.rt-card-title {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 1.9rem;
    font-weight: 600;
    line-height: 1.15;
    color: var(--accent);
    margin: 0 0 14px;
}
.rt-card p {
    margin: 0 0 10px;
    font-size: 1rem;
    line-height: 1.6;
    color: var(--ink);
}
.rt-card p b { font-weight: 600; }

.rt-meter { margin: 4px 0 16px; }
.rt-meter-track {
    height: 10px;
    background: #E6ECF1;
    border-radius: 999px;
    overflow: hidden;
}
.rt-meter-fill {
    height: 100%;
    background: var(--accent);
    border-radius: 999px;
}
.rt-meter-scale {
    display: flex;
    justify-content: space-between;
    font-size: .75rem;
    color: var(--muted);
    margin-top: 5px;
}

.rt-warning {
    background: #FFF6EC;
    border: 1px solid #F1D2B3;
    border-radius: 8px;
    padding: 10px 14px;
    margin: 0 0 10px;
    color: #7A3F10;
    font-size: .95rem;
    line-height: 1.55;
}
.rt-note {
    color: var(--ink-soft);
    font-size: .95rem;
}
.rt-disclaimer {
    border-top: 1px solid var(--line);
    margin-top: 14px;
    padding-top: 12px;
    font-size: .82rem;
    line-height: 1.5;
    color: var(--muted);
}

/* ---- Evidence section ------------------------------------------------ */
.rt-section {
    margin: 36px 0 12px;
    padding-top: 22px;
    border-top: 1px solid var(--line);
}
.rt-section h2 {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 1.5rem;
    font-weight: 600;
    color: var(--ink);
    margin: 0 0 4px;
    padding: 0;
}
.rt-section p {
    margin: 0;
    color: var(--ink-soft);
    font-size: .95rem;
}

/* ---- Spinner / alerts ------------------------------------------------ */
[data-testid="stSpinner"] { color: var(--brand); }
[data-testid="stAlert"] { border-radius: var(--radius); }

/* ---- Small screens --------------------------------------------------- */
@media (max-width: 760px) {
    .block-container { padding: 1.2rem 1rem 3rem; }
    .rt-masthead { padding: 20px 18px; }
    .rt-masthead h1 { font-size: 2rem; }
    .rt-card { padding: 18px 18px 16px; }
    .rt-card-title { font-size: 1.6rem; }
}

@media (prefers-reduced-motion: reduce) {
    * { transition: none !important; animation: none !important; }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Engine
# --------------------------------------------------------------------------
def find_dir():
    """Use the repo root if the model is there, else outputs/phase2."""
    for d in (HERE, os.path.join(HERE, "outputs", "phase2")):
        if os.path.isfile(os.path.join(d, MODEL_NAME)):
            return d
    return HERE


@st.cache_resource(show_spinner="Loading model...")
def load_engine():
    d = find_dir()
    return Triage(os.path.join(d, MODEL_NAME), os.path.join(d, CONFIG_NAME))


def card(colour, title, lines, probability=None):
    """Result card. `lines` may contain simple HTML; `probability` adds a meter."""
    meter = ""
    if probability is not None:
        pct = max(0.0, min(1.0, float(probability))) * 100
        meter = (
            "<div class='rt-meter' role='img' "
            f"aria-label='Glaucoma probability {pct:.1f} percent'>"
            "<div class='rt-meter-track'>"
            f"<div class='rt-meter-fill' style='width:{pct:.1f}%'></div></div>"
            "<div class='rt-meter-scale'><span>0%</span><span>50%</span><span>100%</span></div>"
            "</div>"
        )
    body = "".join(lines)
    return (
        f"<div class='rt-card' style='--accent:{colour}'>"
        f"<p class='rt-card-title'>{title}</p>"
        f"{meter}{body}</div>"
    )


def para(text, cls=""):
    return f"<p class='{cls}'>{text}</p>" if cls else f"<p>{text}</p>"


def analyse(image):
    """Returns (card_html, boxed, crop, overlay)."""
    try:
        r = load_engine()(image)
    except InputError as exc:
        return card(NEUTRAL, "Cannot analyse this image", [para(str(exc))]), None, None, None

    lines = [
        para(f"Glaucoma probability: <b>{r['probability']:.1%}</b>"),
        para(r["advice"]),
    ]
    if not r["reliable"]:
        lines.append(para(f"<b>Image quality warning:</b> {r['qc_message']}", "rt-warning"))
    if r["heatmap_blank"]:
        lines.append(
            para("The heatmap is blank: no region pushed the result towards glaucoma.", "rt-note")
        )
    lines.append(
        para(
            "Research prototype. Not clinically validated; it does not replace an eye examination.",
            "rt-disclaimer",
        )
    )
    return (
        card(COLOUR[r["band"]], f"{r['band']} risk", lines, probability=r["probability"]),
        r["boxed"],
        r["crop"],
        r["overlay"],
    )


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------
st.markdown(
    """
    <div class="rt-masthead">
        <h1>RetinaTriage-AI</h1>
        <p>Glaucoma triage from a colour fundus photograph: referral band,
        calibrated probability and a heatmap of the region that drove the result.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

left, right = st.columns(2)

pil = None
with left:
    st.markdown("<p class='rt-panel-title'>Photograph</p>", unsafe_allow_html=True)
    uploaded = st.file_uploader(
        "Fundus photograph", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"]
    )
    if uploaded is not None:
        pil = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
        st.image(pil, caption="Uploaded photograph", use_container_width=True)
    button = st.button("Analyse", type="primary")

if button:
    if pil is None:
        st.session_state["result"] = (
            card(NEUTRAL, "No photograph", [para("Upload a colour fundus photograph first.")]),
            None, None, None,
        )
    else:
        with st.spinner("Analysing..."):
            st.session_state["result"] = analyse(np.array(pil))

with right:
    st.markdown("<p class='rt-panel-title'>Result</p>", unsafe_allow_html=True)
    if "result" in st.session_state:
        st.markdown(st.session_state["result"][0], unsafe_allow_html=True)
    else:
        st.markdown(
            card(NEUTRAL, "Waiting for a photograph", [para("The result appears here.")]),
            unsafe_allow_html=True,
        )

if "result" in st.session_state:
    _, boxed, crop, overlay = st.session_state["result"]
    if any(img is not None for img in (boxed, crop, overlay)):
        st.markdown(
            """
            <div class="rt-section">
                <h2>How the result was reached</h2>
                <p>The optic disc is located, cropped and enhanced, then the model
                highlights the area that influenced the probability.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    c1, c2, c3 = st.columns(3)
    for col, img, label in (
        (c1, boxed, "1 · Detected optic disc"),
        (c2, crop, "2 · Disc crop after enhancement"),
        (c3, overlay, "3 · Heatmap"),
    ):
        with col:
            if img is not None:
                st.image(img, caption=label, use_container_width=True)
