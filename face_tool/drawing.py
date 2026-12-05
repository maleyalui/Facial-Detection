"""Pure image-manipulation helpers: draw boxes, blur, pixelate"""
import cv2

from . import config

def draw_faces(img, faces):
    """Draw a green box and confidence score on each face (in place)."""
    for x, y, w, h, score in faces:
        
        cv2.rectangle(
            img,
            (x, y),
            (x + w, y + h),
            config.BOX_COLOR,
            2
            )
        
        cv2.putText(
            img,
            f"{score:.2f}",
            (x, max(y - 6, 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            config.BOX_COLOR,
            1,
            cv2.LINE_AA
            )


def pixelate(roi, blocks=12):
    h, w = roi.shape[:2]

    if h == 0 or w == 0:
        return roi

    small = cv2.resize(
        roi,
        (blocks, blocks),
        interpolation=cv2.INTER_LINEAR
        )
    
    return cv2.resize(
        small,
        (w, h),
        interpolation=cv2.INTER_NEAREST
        )

def fast_blur(roi):
    """Fast Gaussian blur for face annymization."""
    h, w = roi.shape[:2]

    if h == 0 or w == 0:
        return roi

    # Blur strenght adapts to face size.
    kernel = max(15, (min(h,w) // 3) | 1)

    return cv2.GaussianBlur(
        roi,
        (kernel, kernel),
        0
    )

def anonymize_faces(img, faces, style="blur", 
                    pad=config.BLUR_PADDING, inplace=False):

    """ Anonymize faces efficiently. Optionally modify image in place."""

    out = img if inplace else img.copy()
    H, W = out.shape[:2]

    for x, y, w, h, _ in faces:

        if w <= 0 or h <=0:
            continue

        px, py = int(w * pad), int(h * pad)

        #Clamp coorinates to image boundaries.

        x1= max(x - px, 0)
        y1 = max(y - py, 0)
        x2 = min(x + w + px, W)
        y2 = min(y + h + py, H)

        if x2 <= x1 or y2 <=y1:
            continue

        # Extract only the face region,
        roi = out[y1:y2, x1:x2]

        if style == "blur":
            processed = fast_blur(roi)

        elif style == "pixelate":
            processed = pixelate(roi)
        
        else:
            raise ValueError(
                f"Unsupported anonymization style: {style}"
            )

        
        # Replace only face region
        out[y1:y2, x1:x2] = processed

    return out

    