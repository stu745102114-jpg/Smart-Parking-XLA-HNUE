@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set OPENBLAS_NUM_THREADS=2
set OMP_NUM_THREADS=2
".venv\Scripts\python.exe" kiem_tra_du_lieu_chia_se.py
if errorlevel 1 goto fail
".venv\Scripts\python.exe" kiem_thu.py --nhan du_lieu/pklot_1000/nhan.json --model-dir mo_hinh/pklot_1000 --split test
if errorlevel 1 goto fail
pause
exit /b 0
:fail
echo LOI - xem thong bao.
pause
exit /b 1
