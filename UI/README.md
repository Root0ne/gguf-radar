# GGUF Radar UI

GGUF Radar UI is a Windows desktop interface for the `gguf-radar` scanner. It is built with Python and Tkinter and provides file selection, scanning, and sanitization in a graphical window.

## Features

- Scan GGUF files and show the verdict and complete scanner output.
- Create a sanitized copy of a selected file.
- Choose Dark, Light, or System theme.
- Browse recent scan history and remove individual entries or clear the history.
- Remember the last folder used in the file picker.
- Handle file paths containing spaces.

## Requirements

- Windows.
- Python 3 with Tkinter to run from source.
- For source runs, the scanner executable must be available at `../venv/Scripts/gguf-radar.exe`, relative to this UI directory.
- Packaged builds run without a separate Python installation or scanner installation.

## Run from source

From this directory, run:

```powershell
py -3 app.py
```

Alternatively, double-click `run.bat`. It starts the app without leaving a console window when possible. For troubleshooting, double-click `run-debug.bat` to run with a visible console.

The source version uses the repository-local scanner executable at `../venv/Scripts/gguf-radar.exe`. Make sure the project environment and `gguf-radar` are installed there before scanning or sanitizing files.

## Build and distribute the executable

From this directory, double-click `build-exe.bat`. It builds a single-file, windowed executable at `dist\GGUF-Radar-UI.exe`. If PyInstaller is not installed in the project environment, the script installs it there before building.

To distribute the packaged app, send `GGUF-Radar-UI.exe`. The recipient does not need Python, a virtual environment, or a separate `gguf-radar` installation.

The packaged app saves `history.json` and `settings.json` beside the executable. When running from source, these files are saved beside `app.py`.
