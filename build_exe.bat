@echo off
REM Builds dist/FaceTool.exe (run inside the activated venv)
pip install pyinstaller
pyinstaller --onefile --name FaceTool main.py
echo.
echo Done. Copy dist/FaceTool.exe into its own folder and  run it.
pause