"""Central settings: paths, model URL, colours, Change things here, not in the code."""

import sys
from pathlib import Path

# When packaged as an .exe, keep folders next to the ,exe; otherwise at the project route.

if getattr(sys, "frozen", False):
    BASE_DIR = Path(sys.executable).parent
else:
    BASE_DIR = Path(__file__).resolve().parent.parent


MODEL_DIR = BASE_DIR / "models"
INPUT_DIR = BASE_DIR / "input"
OUTPUT_DIR = BASE_DIR / "output"

MODEL_PATH = MODEL_DIR / "face_detection_yunet_2023mar.onnx"
MODEL_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
            "face_detection_yunet/face_detection_yunet_2023mar.onnx")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Detection tuning
SCORE_THRESHOLD = 0.7 # Raise to reduce false positives
NMS_THRESHOLD = 0.3
TOP_K = 5000

# Drawing
BOX_COLOR = (0, 255, 0)     #BGR green
TEXT_COLOR = (0, 200, 255)  #BGR orange-ish
BLUR_PADDING = 0.15         # extra margin around each face when blurring


def ensure_dirs():
    for d in (MODEL_DIR, INPUT_DIR, OUTPUT_DIR):
        d.mkdir(parents=True, exist_ok=True)