@echo off
title MVTec PatchCore Industrial Anomaly Detection - Alberto Mergoni
cd /d "%~dp0"

echo =====================================================================
echo  MVTec PatchCore Visual Anomaly Detection Dashboard
echo  Author: Alberto Mergoni (VR542261)
echo  Master of Science in Data Science - Universita degli Studi di Verona
echo =====================================================================
echo.

if exist ".venv\Scripts\activate.bat" (
    call ".venv\Scripts\activate.bat"
) else if exist "venv\Scripts\activate.bat" (
    call "venv\Scripts\activate.bat"
)

echo Avvio del server Streamlit in corso...
python -m streamlit run execution\app_streamlit.py
pause
