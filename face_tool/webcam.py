"""Mode 1:real-time webcam dace detection."""
import sys
import time

import cv2

from . import config
from .drawing import anonymize_faces, draw_faces

def run_webcam(detector, camera_index=0, style="blur"):
    """Keys: Q/Esc quit or B toogle live face blur or S save snapshot."""

    # CAP_DSHOW opens webcam much faster on windows
    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY

    cap = cv2.VideoCapture(camera_index, backend)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)    

    if not cap.isOpened():
        print(f"[error] Could not open webcam #{camera_index}. Is it plugged in,"
              "enabled in Windows Privacy settings, or used by another app "
              "(Zoom/Teams)? Try --camera 1.")
        return 1

    win = "Face Detection"

    fps, prev, blur_on = 0.0, time.time(), False
    print("[info] Webcam running, Q/Esc = quit, B = Toggle blur, S = snapshot. ")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[error] Lost connection to the webcam.")
                break
            
            # Resize frame for faster face detection / Faster FPS
            small = cv2.resize(frame, (320, 240))

            # Detect faces on smaller frame
            small_faces = detector.detect(small)

            # Scale coordinates back to original resolution
            scale_x = frame.shape[1] / 320
            scale_y = frame.shape[0] / 240


            faces = [
                (
                    int(x * scale_x),
                    int(y * scale_y),
                    int(w * scale_x),
                    int(h * scale_y),
                    score
                )
                for x, y, w, h, score in small_faces
            ]

            if blur_on:
                frame = anonymize_faces(frame, faces, style)
            else:
                draw_faces(frame, faces)

            now = time.time()

            fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev, 1e-6))   #smoother FPS
            prev = now
            label = f"Faces: {len(faces)} FPS: {fps:.0f}" + ("  [BLUR]" if blur_on else "")
            cv2.putText(frame, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, config.TEXT_COLOR, 2, cv2.LINE_AA)

            cv2.imshow(win, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("b"):
                blur_on = not blur_on
            elif key == ord("s"):
                config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
                path = config.OUTPUT_DIR / f"snapshot_{int(time.time())}.jpg"
                cv2.imwrite(str(path), frame)
                print(f"[ok] Saved {path}")
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
            cap.release()
            cv2.destroyAllWindows()
    return 0