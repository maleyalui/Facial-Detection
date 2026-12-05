"""Pure image-manipulation helpers: draw boxes, blur, pixelate"""
import cv2

from . import config

def draw_faces(img, faces):
    """Draw a green box and confidence score on each face (in place)."""
    for x, y, w, h, score in faces:
        cv2.rectangle(img, (x, y), (x + w, y + h), config.BOX_COLOR, 2)
        cv2.putText(img, f"{score:.2f}", (x, max(y - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, config.BOX_COLOR, 1, cv2.LINE_AA)


def pixelate(roi, blocks=12):
    h, w = roi.shape[:2]
    small = cv2.resize(roi, (blocks, blocks), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)

def anonymize_faces(img, faces, style="blur", pad=config.BLUR_PADDING):
    """Return a cpoy of img with every face blurred or pixelated.
    style: 'blur' (Gaussian) or 'pixelate'."""

    out = img.copy()
    H, W = img.shape[:2]

    for x, y, w, h, _ in faces:
        px, py = int(w * pad), int(h * pad) #pad so face edges are covered
        x1, y1 = max(x - px, 0), max(y - py, 0)
        x2, y2 = min(x + w + px, W), min(y + h + py, H)

        if x2 <= x1 or y2 <= y1:
            continue
        roi = out[y1:y2, x1:x2]
        if style == "pixelate":
            out[y1:y2, x1:x2] = pixelate(roi)
        else:
            k = max(31, (max(x2 - x1, y2 - y1) // 2) | 1) #kernel size must be odd
            out[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)
    return out