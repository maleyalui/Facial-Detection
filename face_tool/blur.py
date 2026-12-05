"""Mode 2: Privacy face-blurring for photos."""
from . import config
from .drawing import anonymize_faces
from .image_io import collect_images, read_image, save_image

def run_blur(detector, target, style="blur"):
    files = collect_images(target)

    if not files:
        return 1

    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for f in files:
        img = read_image(f)

        if img is None:
            print(f"[skip] Could not read image: {f.name}")
            continue
        
        faces = detector.detect(img)
        out_path = config.OUTPUT_DIR / f"{f.stem}_blurred{f.suffix or '.jpg'}"

        if save_image(out_path, anonymize_faces(img, faces, style)):
            verb = "pixelated" if style == "pixelate" else "blurred"
            print(f"[ok] {f.name}: {verb} {len(faces)} face(s) -> {out_path}")
        else:
            print(f"[error] Could not save {out_path}")
    return 0 