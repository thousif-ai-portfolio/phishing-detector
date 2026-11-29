@echo off
REM Double-click this file to start the Phishing Detection System.
REM It uses the project's own Python environment (.venv) and opens the browser.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo The .venv folder is missing. See README.md section 1 to create it.
  pause
  exit /b 1
)
echo Starting the server... (loading models takes about 20 seconds)
start "" /b cmd /c "timeout /t 20 /nobreak >nul & start http://127.0.0.1:5000"
".venv\Scripts\python.exe" app\app.py
pause
