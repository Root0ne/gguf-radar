from pathlib import Path
import sys

from PyInstaller.utils.hooks import collect_all


ui_directory = Path(SPECPATH).resolve()
repository_directory = ui_directory.parent
package_datas, package_binaries, package_hiddenimports = collect_all("gguf_radar")
runtime_dll_directories = [
    Path(sys.base_prefix) / "Library" / "bin",
    Path(sys.base_prefix) / "DLLs",
]
runtime_dlls = []
for name in (
    "tcl86t.dll",
    "tk86t.dll",
    "zlib.dll",
    "VCRUNTIME140.dll",
    "libcrypto-3-x64.dll",
    "libssl-3-x64.dll",
    "liblzma.dll",
    "LIBBZ2.dll",
    "libexpat.dll",
    "ffi.dll",
):
    for directory in runtime_dll_directories:
        candidate = directory / name
        if candidate.is_file():
            runtime_dlls.append((str(candidate), "."))
            break

analysis = Analysis(
    [str(ui_directory / "app.py")],
    pathex=[str(repository_directory / "src")],
    binaries=package_binaries + runtime_dlls,
    datas=package_datas
    + [
        (str(ui_directory / "assets"), "assets"),
        (str(repository_directory / "rules"), "rules"),
    ],
    hiddenimports=package_hiddenimports + ["gguf_radar", "gguf_radar.cli"],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)

pyz = PYZ(analysis.pure)

exe = EXE(
    pyz,
    analysis.scripts,
    analysis.binaries,
    analysis.datas,
    [],
    name="GGUF-Radar-UI",
    debug=False,
    strip=False,
    upx=True,
    console=False,
    icon=str(ui_directory / "assets" / "gguf_radar_logo_cutout.ico"),
)
