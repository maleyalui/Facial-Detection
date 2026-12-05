"""Command-line interface and interaction menu"""
import argparse

from . import config 
from .blur import run_blur
from .count import run_count
from .detector import FaceDetector 
from .webcam import run_webcam


def _ask_path(prompt):
    raw = input(prompt).strip('"')  #drag-and-drop adds quotes
    return raw if raw else str(config.INPUT_DIR)
                               
def _menu(detector):
    while True:
        print("\n=== Face Tool ===")
        print("1) Real-time webcam detection")
        print("2) Blur faces in photo(s)")
        print("3) Count faces in photo(s)")
        print("4) Quit")
        choice = input("Choose 1-4: ").strip()
        if choice == "1":
            run_webcam(detector)
        elif choice == "2":
            run_blur(detector, _ask_path("Image or folder (Enter = input folder): "))
        elif choice == "3":
            run_count(detector, _ask_path("Image or folder (Enter = input folder): "))
        elif choice == "4":
            return
        else:
            print( "Please type 1, 2, 3 or 4.")

def build_parser():
    parser = argparse.ArgumentParser(description="Face detection toolkit")
    sub = parser.add_subparsers(dest="mode")

    cam = sub.add_parser("webcam", help="real-time webcam detection")
    cam.add_argument("--camera", type=int, default=0, help="camera index (default 0)")

    blur = sub.add_parser("blur", help="blur/pixelate faces in images")
    blur.add_argument("path", nargs="?", default=str(config.INPUT_DIR))
    blur.add_argument("--style", choices=["blur", "pixelate"], default="blur")

    cnt = sub.add_parser("count", help="count faces in images")
    cnt.add_argument("path", nargs="?", default=str(config.INPUT_DIR))
    return parser 

def main(argv=None):
    args = build_parser().parse_args(argv)
    config.ensure_dirs()

    try:
        detector = FaceDetector()
    except Exception as e:
        print(f"[fatal] {e}")
        try:
            input("Press Enter to exit...")  # keeps a double-clicked .exe window open
        except EOFError:
            pass
        return 1 

    if args.mode == "webcam":
        return run_webcam(detector, args.camera)
    if args.mode == "blur":
        return run_blur(detector, args.path, args.style)
    if args.mode == "count":
        return run_count(detector, args.path)
    
    _menu(detector)  # no arguments -> interactive menu (double-click friendly) 
    return 0