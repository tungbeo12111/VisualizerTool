@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [Music Visualizer Studio] Chua khoi tao moi truong .venv. Dang chay setup_tool.bat...
    call "%~dp0setup_tool.bat"
)

REM Tu dong don xung dot neu ca onnxruntime CPU va onnxruntime-gpu cung ton tai
for %%D in (".venv\Lib\site-packages\onnxruntime-*.dist-info") do (
    for %%G in (".venv\Lib\site-packages\onnxruntime_gpu-*.dist-info") do (
        echo [Music Visualizer Studio] Dang dong bo ONNX Runtime GPU...
        where uv >nul 2>nul
        if not errorlevel 1 (
            uv pip uninstall --python ".venv\Scripts\python.exe" onnxruntime
            uv pip install --reinstall --python ".venv\Scripts\python.exe" onnxruntime-gpu
        )
    )
)

set "PATH=%~dp0bin\ffmpeg;%PATH%"
echo [Music Visualizer Studio] Dang mo giao dien...
"%~dp0.venv\Scripts\python.exe" "%~dp0ui\gui.py"

if errorlevel 1 (
    echo.
    echo [Music Visualizer Studio] Ung dung dung voi ma loi.
    pause
)
