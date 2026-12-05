"""Reading and writing images safely (works with non-English Windows paths )."""
from pathlib import Path

import cv2
import numpy as np

from . import config

def read_image(path):
    """Return a BGR image, or None if the file is missing/not an image."""

    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except OSError:
        return None

def save_image(path, img):
    """Write an image; returns True on success."""
    path = Path(path)
    try:
        ok, buf = cv2.imencode(path.suffix or ".jpg", img)
        if not ok:
            return False
        buf.tofile(str(path))
        return True
    except (cv2.error, OSError):
        return False


def collect_images(target):
    """Return a list of image paths from a single file or a folder."""
    p = Path(target)
    if not p.exists():
        print(f"[error] Path not found: {p}")
        return []

    if p.is_file():
        return [p]

    files = sorted(f for f in p.iterdir() if f.suffix.lower() in config.IMAGE_EXTS)
    if not files:
        print(f"[error] No images (jpg/png/bmp/webp) found in: {p}")
    return files
