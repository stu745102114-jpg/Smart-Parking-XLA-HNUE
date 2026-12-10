@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set OPENBLAS_NUM_THREADS=2
set OMP_NUM_THREADS=2
".venv\Scripts\python.exe" tai_du_lieu.py --camera UFPR04 --train 600 --val 200 --test 200 --out du_lieu/pklot_1000
if errorlevel 1 goto fail
".venv\Scripts\python.exe" kiem_tra_du_lieu_chia_se.py
if errorlevel 1 goto fail
pause
exit /b 0
:fail
echo LOI - xem thong bao. Khong sua hash hoac huan luyen lai de bo qua loi.
pause
exit /b 1
