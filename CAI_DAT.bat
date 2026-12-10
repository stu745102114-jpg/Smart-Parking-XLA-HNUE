@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set OPENBLAS_NUM_THREADS=2
set OMP_NUM_THREADS=2
py -3.11 -m venv .venv
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -c "import cv2,sklearn,streamlit,ijson; print('Installation OK')"
if errorlevel 1 goto fail
echo HOAN THANH.
pause
exit /b 0
:fail
echo LOI - xem thong bao phia tren.
pause
exit /b 1
