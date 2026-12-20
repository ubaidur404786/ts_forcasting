@echo off
REM Launch the EvidenceCast dashboard (inference only).
cd /d %~dp0
set PYTHONPATH=%~dp0
.venv\Scripts\streamlit.exe run app\dashboard.py
