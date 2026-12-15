@echo off
setlocal
cd /d "%~dp0"

echo ==============================================================
echo  [Music Visualizer Studio] Thiet lap moi truong va thanh phan loi
echo ==============================================================

where uv >nul 2>nul
if %ERRORLEVEL% EQU 0 (
    if not exist ".venv\Scripts\python.exe" (
        echo [1/3] Tao moi truong Python 3.12 bang uv...
        uv venv --python 3.12 .venv
    )
    echo [2/3] Cai dat thu vien nen tang...
    uv pip install --python ".venv\Scripts\python.exe" -r requirements-base.txt
) else (
    if not exist ".venv\Scripts\python.exe" (
        echo [1/3] Tao moi truong Python .venv...
        python -m venv .venv
    )
    echo [2/3] Cai dat thu vien nen tang...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements-base.txt
)

echo [3/3] Kiem tra thiet bi va cai dat thanh phan Loi Bat Buoc...
".venv\Scripts\python.exe" scripts\setup_resources.py --install-core

echo.
echo Hoan tat! Ban co the chay run_visualizer.bat de mo giao dien Tool.
pause
