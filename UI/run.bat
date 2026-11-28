@echo off
cd /d "%~dp0"
where pythonw >nul 2>nul
if errorlevel 1 goto pythonw_error

pythonw -c "import tkinter; compile(open('app.py', encoding='utf-8').read(), 'app.py', 'exec')"
if errorlevel 1 goto pythonw_error

start "" /min pythonw app.py
if errorlevel 1 goto pythonw_error
exit /b 0

:pythonw_error
echo Unable to start the windowless Python app. Falling back to debug mode.
echo.
py -3 app.py
set "APP_EXIT_CODE=%ERRORLEVEL%"
echo.
echo --- App closed, code %APP_EXIT_CODE% ---
pause
exit /b %APP_EXIT_CODE%