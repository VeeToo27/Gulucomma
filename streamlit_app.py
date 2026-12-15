"""RetinaTriage-AI screening app (Streamlit version).

Run locally:
    pip install -r requirements.txt
    streamlit run streamlit_app.py

Deploy: push this repo to GitHub, then create the app on https://share.streamlit.io
and set the main file to streamlit_app.py.

Note: when deployed online, the uploaded photograph is processed on the
Streamlit server. It is not stored by the app code.
"""
import os

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from retinatriage_core import InputError, Triage

st.set_page_config(page_title="RetinaTriage-AI", layout="wide")

P2 = os.environ.get("RT_P2", "outputs/phase2")
COLOUR = {"Low": "#1F8A84", "Medium": "#E07B39", "High": "#C2453D"}


@st.cache_resource(show_spinner="Loading model...")
def load_engine():
    return Triage(
        os.path.join(P2, "retinatriage_b0_cam.onnx"),
        os.path.join(P2, "triage_config.json"),
    )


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
        engine = load_engine()
        r = engine(image)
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

with left:
    uploaded = st.file_uploader(
        "Fundus photograph", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"]
    )
    if uploaded is not None:
        pil = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
        st.image(pil, caption="Uploaded photograph", use_container_width=True)
    button = st.button("Analyse", type="primary")

with right:
    if button:
        if uploaded is None:
            st.markdown(
                card("#5E6C7B", "No photograph", ["Upload a colour fundus photograph first."]),
                unsafe_allow_html=True,
            )
        else:
            with st.spinner("Analysing..."):
                html, boxed, crop, overlay = analyse(np.array(pil))
            st.session_state["result"] = (html, boxed, crop, overlay)
    # keep showing the last result after reruns
    if "result" in st.session_state and (button and uploaded is not None or not button):
        html = st.session_state["result"][0]
        st.markdown(html, unsafe_allow_html=True)
    elif not button:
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
                st.image(img, caption=label, use_container_width=True)"""RetinaTriage-AI screening app (Streamlit version).

Run locally:
    pip install -r requirements.txt
    streamlit run streamlit_app.py

Deploy: push this repo to GitHub, then create the app on https://share.streamlit.io
and set the main file to streamlit_app.py.

Note: when deployed online, the uploaded photograph is processed on the
Streamlit server. It is not stored by the app code.
"""
import os

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from retinatriage_core import InputError, Triage

st.set_page_config(page_title="RetinaTriage-AI", layout="wide")

P2 = os.environ.get("RT_P2", "outputs/phase2")
COLOUR = {"Low": "#1F8A84", "Medium": "#E07B39", "High": "#C2453D"}


@st.cache_resource(show_spinner="Loading model...")
def load_engine():
    return Triage(
        os.path.join(P2, "retinatriage_b0_cam.onnx"),
        os.path.join(P2, "triage_config.json"),
    )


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
        engine = load_engine()
        r = engine(image)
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

with left:
    uploaded = st.file_uploader(
        "Fundus photograph", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"]
    )
    if uploaded is not None:
        pil = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
        st.image(pil, caption="Uploaded photograph", use_container_width=True)
    button = st.button("Analyse", type="primary")

with right:
    if button:
        if uploaded is None:
            st.markdown(
                card("#5E6C7B", "No photograph", ["Upload a colour fundus photograph first."]),
                unsafe_allow_html=True,
            )
        else:
            with st.spinner("Analysing..."):
                html, boxed, crop, overlay = analyse(np.array(pil))
            st.session_state["result"] = (html, boxed, crop, overlay)
    # keep showing the last result after reruns
    if "result" in st.session_state and (button and uploaded is not None or not button):
        html = st.session_state["result"][0]
        st.markdown(html, unsafe_allow_html=True)
    elif not button:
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
