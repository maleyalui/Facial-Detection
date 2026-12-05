"""Entry point. Run: python main.py (menu) or python main.py --help"""
import sys

from face_tool.cli import main

if __name__ == "__main__":
    sys.exit(main())