@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set OPENBLAS_NUM_THREADS=2
set OMP_NUM_THREADS=2
".venv\Scripts\python.exe" huan_luyen.py --nhan du_lieu/mo_phong/nhan.json
if errorlevel 1 goto fail
".venv\Scripts\python.exe" kiem_thu.py --nhan du_lieu/mo_phong/nhan.json
if errorlevel 1 goto fail
echo HOAN THANH.
pause
exit /b 0
:fail
echo LOI - xem thong bao phia tren.
pause
exit /b 1
