"""Face detector: YuNet (preferred) with an OpenCV Haar cascade fallback."""
import urllib.request 

import cv2

from . import config


class FaceDetector:
    """detect(img) always returns a list of (x, y, w, h, score) tuples."""

    def __init__(self, score_threshold=config.SCORE_THRESHOLD):
        self.yunet = None
        self.haar = None
        self.name = ""

        if self._ensure_model():
             try:
                 self.yunet = cv2.FaceDetectorYN.create(
                     str(config.MODEL_PATH), "", (320, 320),
                     score_threshold, config.NMS_THRESHOLD, config.TOP_K)
                 self.name = "YuNet"
             except Exception as e: # old OpenCV, corrupt model, ...
                 print(f"[warn] Could not load YuNet ({e}). Using Haar fallback.")

        if self.yunet is None:
            path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self.haar = cv2.CascadeClassifier(path)
            if self.haar.empty():
                raise RuntimeError("No face detector could be loaded.")
            self.name = "Haar (fallback)"
        print(f"[info] Detector: {self.name}")

    @staticmethod
    def _ensure_model():
        """Download the YuNet model once. Returns True if it is available."""
        if config.MODEL_PATH.exists() and config.MODEL_PATH.stat().st_size > 10_000:
            return True
        try:
            config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
            print("[info] Downloading face model (one-time, ~230 KB)...")
            tmp = config.MODEL_PATH.with_suffix(".tmp")
            urllib.request.urlretrieve(config.MODEL_URL, tmp)
            tmp.replace(config.MODEL_PATH)
            return True
        except Exception as e:
            print(f"[warm] Model downloed failed: {e}")
            return False 

    def detect(self, img):
        h, w = img.shape[:2]
        if self.yunet is not None:
            self.yunet.setInputSize((w, h))
            _, faces = self.yunet.detect(img)
            if faces is None:
                return []
            return [(int(f[0]), int(f[1]), int(f[2]), int(f[3]), float(f[-1]))
                    for f in faces]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        rects = self.haar.detectMultiScale(gray, 1.1, 5, minSize=(40, 40))
        return [(int(x), int(y), int(rw), int(rh), 1.0) for x, y, rw, rh in rects]