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

st.set_page_config(page_title="RetinaTriage-AI", layout="wide")

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_NAME = "retinatriage_b0_cam.onnx"
CONFIG_NAME = "triage_config.json"
COLOUR = {"Low": "#1F8A84", "Medium": "#E07B39", "High": "#C2453D"}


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


def card(colour, title, lines):
    body = "".join(f"<p style='margin:6px 0;color:#222'>{t}</p>" for t in lines)
    return (
        f"<div style='border-left:8px solid {colour};background:#f6f7f9;"
        f"padding:14px 18px;border-radius:6px'>"
        f"<p style='margin:0;font-size:22px;font-weight:700;color:{colour}'>{title}</p>"
        f"{body}</div>"
    )


def analyse(image):
    """Returns (card_html, boxed, crop, overlay)."""
    try:
        r = load_engine()(image)
    except InputError as exc:
        return card("#5E6C7B", "Cannot analyse this image", [str(exc)]), None, None, None

    lines = [f"Glaucoma probability: <b>{r['probability']:.1%}</b>", r["advice"]]
    if not r["reliable"]:
        lines.append(f"<b>Image quality warning:</b> {r['qc_message']}")
    if r["heatmap_blank"]:
        lines.append("The heatmap is blank: no region pushed the result towards glaucoma.")
    lines.append(
        "<span style='color:#5E6C7B;font-size:13px'>Research prototype. Not clinically "
        "validated; it does not replace an eye examination.</span>"
    )
    return card(COLOUR[r["band"]], f"{r['band']} risk", lines), r["boxed"], r["crop"], r["overlay"]


st.title("RetinaTriage-AI")
st.markdown(
    "Glaucoma triage from a colour fundus photograph: referral band, "
    "calibrated probability and a heatmap of the region that drove the result."
)

left, right = st.columns(2)

pil = None
with left:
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
            card("#5E6C7B", "No photograph", ["Upload a colour fundus photograph first."]),
            None, None, None,
        )
    else:
        with st.spinner("Analysing..."):
            st.session_state["result"] = analyse(np.array(pil))

with right:
    if "result" in st.session_state:
        st.markdown(st.session_state["result"][0], unsafe_allow_html=True)
    else:
        st.markdown(
            card("#5E6C7B", "Waiting for a photograph", ["The result appears here."]),
            unsafe_allow_html=True,
        )

if "result" in st.session_state:
    _, boxed, crop, overlay = st.session_state["result"]
    c1, c2, c3 = st.columns(3)
    for col, img, label in (
        (c1, boxed, "1 · Detected optic disc"),
        (c2, crop, "2 · Disc crop after enhancement"),
        (c3, overlay, "3 · Heatmap"),
    ):
        with col:
            if img is not None:
                st.image(img, caption=label, use_container_width=True)
