@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set OPENBLAS_NUM_THREADS=2
set OMP_NUM_THREADS=2
if not exist ".venv\Scripts\python.exe" (
 echo Missing .venv. Run CAI_DAT.bat in this folder first.
 pause
 exit /b 1
)
".venv\Scripts\python.exe" -m streamlit run khoi_chay_1000.py --server.address 127.0.0.1 --server.port 8503
pause
