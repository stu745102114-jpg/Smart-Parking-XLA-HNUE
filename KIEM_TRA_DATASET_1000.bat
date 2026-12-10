@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set OPENBLAS_NUM_THREADS=2
set OMP_NUM_THREADS=2
".venv\Scripts\python.exe" kiem_tra_du_lieu_chia_se.py
pause
