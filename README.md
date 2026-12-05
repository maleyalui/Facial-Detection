# Face Tool

Real-time webcam face detection, privacy face face-blurring, and face counting.
Python + OpenCV (YuNet detector, Haar fallback).
Window-friendly.

## Structure
```
face_detection_project/
├── main.py             entry point
├── requirements.txt
├── build_exe.bat       builds dist/FaceTool.exe
├── face_tool/
│        ├── config.py    paths, thresholds, coloyrs (edit settings here)
│        ├── detector.py  YuNet / Haar detector + model download
│        ├── image_io.py  safe image read/write, folder scanning
│        ├── drawing.py    draw boxes, blur, pixelate
│        ├── webcam.py     mode 1: Live webcam
│        ├── blur.py       mode 2: privacy blur
│        ├── count.py      mode 3: counting + counts.csv
│        └── cli.py        menu and command-line arguments
├── models/  input/  output/
```

## Setup (Windows, Command Prompt)
```bat
py -m venv venv
venv/Scripts/activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run
```bat
python main.py
menu
python main.py webcam
quit, B blur, S snapshot
python main.py webcam --camera 1
camera
python main.py blur input
image in a folder
python main.py blur input/photo.jpg --style pixelate
python main.py count input
output/counts.csv
```

The first run downloads the ~230KB YuNet model into
`models/`(neds internet once).

## Build the .exe
```bat
build_exe.bat
``