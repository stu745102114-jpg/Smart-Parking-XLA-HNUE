@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set OPENBLAS_NUM_THREADS=2
set OMP_NUM_THREADS=2
".venv\Scripts\python.exe" -m streamlit run khoi_chay.py --server.address 127.0.0.1
if errorlevel 1 goto fail
echo HOAN THANH.
pause
exit /b 0
:fail
echo LOI - xem thong bao phia tren.
pause
exit /b 1
