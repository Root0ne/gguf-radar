@echo off
cd /d "%~dp0"
py -3 app.py
echo.
echo --- App closed, code %ERRORLEVEL% ---
pause
