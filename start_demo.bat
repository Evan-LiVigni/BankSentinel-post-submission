@echo off
rem BankSentinel demo: sets up Python on the first run, then starts the app and opens the dashboard.
cd /d "%~dp0"
title BankSentinel app (close this window to stop it)

set "PY="
py -3 --version >nul 2>nul && set "PY=py -3"
if not defined PY python --version >nul 2>nul && set "PY=python"
if not defined PY (
  echo Python 3 was not found. Install it from https://www.python.org/downloads/ ^(tick "Add python.exe to PATH"^), then run this file again.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo First run: setting up a private Python environment. This takes a few minutes...
  %PY% -m venv .venv || goto fail
  ".venv\Scripts\python.exe" -m pip install --upgrade pip
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto fail
)

set PORT=5000
echo.
echo Starting BankSentinel at http://127.0.0.1:5000/dashboard/
echo The browser opens in a few seconds. Close this window to stop the app.
start "" cmd /c "timeout /t 8 /nobreak >nul & start http://127.0.0.1:5000/dashboard/"
".venv\Scripts\python.exe" app\app.py
pause
exit /b 0

:fail
echo.
echo Setup failed. Scroll up for the error, or delete the .venv folder and run this file again.
pause
exit /b 1
