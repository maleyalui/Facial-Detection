"""Mode 3: count faces in photos; saves annotated images + counts.csv."""
import csv 

import cv2

from . import config 
from .drawing import draw_faces
from .image_io import collect_images, read_image, save_image


def run_count(detector, target):
    files = collect_images(target)
    if not files:
        return 1 
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, total = [], 0
    for f in files:
        img = read_image(f)
        if img is None:
            print(f"[skip] Could not read image: {f.name}")
            continue
        faces = detector.detect(img)
        total += len(faces)
        rows.append((f.name, len(faces)))
        print(f"[ok] {f.name}: {len(faces)} face(s)")

        annotated = img.copy()
        draw_faces(annotated, faces)
        cv2.putText(annotated, f"Faces: {len(faces)}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2, cv2.LINE_AA)
        save_image(config.OUTPUT_DIR / f"{f.stem}_counted{f.suffix or '.jpg'}", annotated)

    if rows:
        csv_path = config.OUTPUT_DIR / "counts.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["image", "faces"])
            w.writerows(rows)
        print(f"\nTotal: {total} face(s) in {len(rows)} image(s). Saved {csv_path}")
    return 0