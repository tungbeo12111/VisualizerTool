@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [Music Visualizer Studio] Chua khoi tao moi truong .venv. Dang chay setup_tool.bat...
    call "%~dp0setup_tool.bat"
)

set "PATH=%~dp0bin\ffmpeg;%PATH%"
echo [Music Visualizer Studio] Dang mo giao dien...
"%~dp0.venv\Scripts\python.exe" "%~dp0ui\gui.py"

if errorlevel 1 (
    echo.
    echo [Music Visualizer Studio] Ung dung dung voi ma loi.
    pause
)
