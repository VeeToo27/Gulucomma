"""RetinaTriage-AI inference core.

Everything the deployed tool needs to turn a fundus photograph into a referral band:
optic disc crop, quality check, ONNX model, calibration, triage band and heatmap.
Dependencies: numpy, OpenCV, Pillow and ONNX Runtime. PyTorch is NOT needed at run time.
"""
import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

CROP_FRAC, BLUR, EDGE = 0.45, 51, 0.10          # same values as in training
MIN_SIDE, MIN_BRIGHTNESS, MIN_SPREAD = 224, 12.0, 5.0
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
BANDS = ("Low", "Medium", "High")
ADVICE = {"Low": "Routine re-screening.",
          "Medium": "Refer for an eye examination.",
          "High": "Refer to a glaucoma specialist with priority."}
QC_TEXT = {"ok": "Optic disc found.",
           "edge_hit": "The brightest region is at the image border, so the optic disc may be cut off. "
                       "Retake the photograph with the disc in view; this result may be unreliable.",
           "low_contrast": "No clear optic disc was found in the crop. "
                           "Retake the photograph; this result may be unreliable."}
_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


class InputError(ValueError):
    """The input cannot be analysed (not an image, too small, too dark or blank)."""


def load_image(source):
    """Return an RGB uint8 array from a path, bytes, a PIL image or a numpy array."""
    try:
        if isinstance(source, np.ndarray):
            arr = source
            if arr.dtype != np.uint8:                       # 16-bit or float images
                arr = arr.astype(np.float64)
                top = arr.max() if arr.size else 0
                arr = (arr / top * 255.0 if top > 0 else arr).clip(0, 255).astype(np.uint8)
            if arr.ndim == 2:
                arr = np.stack([arr] * 3, axis=-1)
            elif arr.ndim == 3 and arr.shape[2] == 4:
                arr = arr[:, :, :3]
            elif arr.ndim == 3 and arr.shape[2] == 1:
                arr = np.repeat(arr, 3, axis=2)
            if arr.ndim != 3 or arr.shape[2] != 3:
                raise InputError("The array is not an image.")
            return np.ascontiguousarray(arr)
        if isinstance(source, Image.Image):
            return np.array(source.convert("RGB"))
        if isinstance(source, (bytes, bytearray)):
            source = io.BytesIO(source)
        with Image.open(source) as im:
            return np.array(im.convert("RGB"))
    except InputError:
        raise
    except Exception as exc:
        raise InputError("The file could not be read as an image.") from exc


def check_image(rgb):
    """Reject inputs that cannot be a usable fundus photograph."""
    h, w = rgb.shape[:2]
    if min(h, w) < MIN_SIDE:
        raise InputError(f"The image is too small ({w} x {h}); at least {MIN_SIDE} pixels per side are needed.")
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if float(gray.mean()) < MIN_BRIGHTNESS:
        raise InputError("The image is too dark to analyse.")
    if float(gray.std()) < MIN_SPREAD:
        raise InputError("The image is blank or nearly uniform.")


def locate_disc(rgb, frac=CROP_FRAC):
    """Find the optic disc as the brightest smoothed point; return the square crop box and a flag."""
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    _, _, _, (cx, cy) = cv2.minMaxLoc(cv2.GaussianBlur(gray, (BLUR, BLUR), 0))
    inside = EDGE * w <= cx <= (1 - EDGE) * w and EDGE * h <= cy <= (1 - EDGE) * h
    r = max(int(min(h, w) * frac) // 2, 8)
    cx = int(np.clip(cx, r, max(w - r, r)))                 # shift inward so the crop stays square
    cy = int(np.clip(cy, r, max(h - r, r)))
    return (cx - r, cy - r, cx + r, cy + r), ("ok" if inside else "edge_hit"), gray


def extract_roi(rgb, frac=CROP_FRAC):
    """Crop the optic disc region, enhance the green channel and set the quality flag."""
    (x0, y0, x1, y1), flag, gray = locate_disc(rgb, frac)
    roi = rgb[y0:y1, x0:x1].copy()
    if flag == "ok" and gray.mean() > 1 and roi.mean() / gray.mean() < 1.03:
        flag = "low_contrast"
    roi[:, :, 1] = _CLAHE.apply(np.ascontiguousarray(roi[:, :, 1]))
    return roi, flag, (x0, y0, x1, y1)


def roi_to_crop(roi):
    """The 256 x 256 crop that is stored in the training cache."""
    return Image.fromarray(roi).resize((256, 256), Image.BICUBIC)


def preprocess(crop):
    """PIL crop -> normalised float32 tensor of shape (1, 3, 224, 224), as in training."""
    x = np.asarray(crop.convert("RGB").resize((224, 224), Image.BILINEAR), dtype=np.float32) / 255.0
    return ((x - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)


def band_of(p, thr_low, thr_high):
    return "High" if p >= thr_high else ("Medium" if p >= thr_low else "Low")


def _softmax_pos(logits, temperature):
    z = logits.astype(np.float64) / temperature
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e[..., 1] / e.sum(axis=-1)


class Triage:
    """Load the ONNX model once, then call the object on photographs."""

    def __init__(self, model_path, config_path):
        import onnxruntime as ort
        for p in (model_path, config_path):
            if not Path(p).exists():
                raise FileNotFoundError(f"{p} not found. Run the Phase-2 notebook first to create it.")
        cfg = json.loads(Path(config_path).read_text())
        self.temperature = float(cfg["temperature"])
        self.thr_low, self.thr_high = float(cfg["thr_low"]), float(cfg["thr_high"])
        if not (self.temperature > 0 and 0 < self.thr_low < self.thr_high < 1):
            raise ValueError("Invalid triage configuration.")
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.session = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])

    def predict_crop(self, crop):
        """Calibrated glaucoma probability and a 224 x 224 heatmap (0..1) for one disc crop.

        The heatmap shows only evidence for glaucoma. It is all zeros when no region pushed the
        result towards glaucoma, which is normal for a clearly healthy disc.
        """
        x = preprocess(crop)
        batch = np.concatenate([x, x[:, :, :, ::-1]], axis=0)          # the crop and its mirror image
        logits, cam = self.session.run(["logits", "cam"], {"input": np.ascontiguousarray(batch)})
        prob = float(_softmax_pos(logits.mean(axis=0), self.temperature))
        heat = np.maximum((cam[0] + cam[1][:, ::-1]) / 2.0, 0.0)
        heat = heat / heat.max() if heat.max() > 0 else heat
        heat = cv2.resize(heat.astype(np.float32), (224, 224), interpolation=cv2.INTER_CUBIC).clip(0, 1)
        return prob, heat

    @staticmethod
    def overlay(crop, heat, alpha=0.6):
        """Blend the heatmap over the crop; regions with no glaucoma evidence keep their original colour."""
        base = np.asarray(crop.convert("RGB").resize((224, 224), Image.BILINEAR), dtype=np.float32)
        colour = cv2.cvtColor(cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        weight = (alpha * np.clip(heat, 0.0, 1.0))[..., None]
        return (weight * colour + (1.0 - weight) * base).clip(0, 255).astype(np.uint8)

    def __call__(self, source, frac=CROP_FRAC):
        rgb = load_image(source)
        check_image(rgb)
        roi, flag, box = extract_roi(rgb, frac)
        crop = roi_to_crop(roi)
        prob, heat = self.predict_crop(crop)
        band = band_of(prob, self.thr_low, self.thr_high)
        boxed = rgb.copy()
        cv2.rectangle(boxed, box[:2], box[2:], (224, 123, 57), max(2, min(rgb.shape[:2]) // 150))
        scale = 720.0 / max(boxed.shape[:2])
        if scale < 1:
            boxed = cv2.resize(boxed, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return {"band": band, "probability": prob, "advice": ADVICE[band], "qc": flag, "qc_message": QC_TEXT[flag],
                "reliable": flag == "ok", "box": box, "boxed": boxed, "crop": np.asarray(crop),
                "heatmap": heat, "heatmap_blank": bool(heat.max() <= 0), "overlay": self.overlay(crop, heat)}
