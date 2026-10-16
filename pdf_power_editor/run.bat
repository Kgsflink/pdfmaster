@echo off
REM PDF Power Editor - launcher (Windows)
cd /d "%~dp0"
if "%PPE_DATA%"=="" set PPE_DATA=%CD%
if "%PORT%"=="" set PORT=8000
echo Starting PDF Power Editor on http://localhost:%PORT%
python app.py
pause
