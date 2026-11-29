@echo off
REM Run this ONCE on a new computer. It creates the project's Python environment (.venv)
REM and installs the free packages (about 1 GB download, 5-15 minutes).
REM Needs Python 3.11, 3.12 or 3.13 from python.org ("Add python.exe to PATH" ticked).
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
  echo Python was not found. Install it from https://www.python.org/downloads/ and run this file again.
  pause
  exit /b 1
)
echo Creating the virtual environment...
py -3 -m venv .venv || (echo Could not create .venv & pause & exit /b 1)
echo Installing PyTorch (CPU version)...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install torch --index-url https://download.pytorch.org/whl/cpu || (echo PyTorch install failed & pause & exit /b 1)
echo Installing the other packages...
".venv\Scripts\python.exe" -m pip install -r requirements.txt || (echo Package install failed & pause & exit /b 1)
echo.
echo Setup finished. Now double-click run_app.bat to start the website.
pause
