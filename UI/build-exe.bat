@echo off
setlocal
cd /d "%~dp0"

set "PYTHON=%~dp0..\venv\Scripts\python.exe"
if not exist "%PYTHON%" (
    echo Python environment not found: "%PYTHON%"
    exit /b 1
)

"%PYTHON%" -m PyInstaller --version >nul 2>nul
if errorlevel 1 (
    echo Installing PyInstaller into the project environment...
    "%PYTHON%" -m pip install pyinstaller
    if errorlevel 1 exit /b 1
)

"%PYTHON%" -m PyInstaller --clean --noconfirm "%~dp0gguf-radar-ui.spec"
if errorlevel 1 exit /b %ERRORLEVEL%

if not exist "%~dp0dist\GGUF-Radar-UI.exe" (
    echo Build completed without the expected executable.
    exit /b 1
)

echo Built "%~dp0dist\GGUF-Radar-UI.exe"
