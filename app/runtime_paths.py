"""Centralized workspace paths, CUDA DLL registration, and Windows subprocess helpers."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys

_DLL_DIR_HANDLES: list[object] = []
_GPU_DLLS_REGISTERED = False


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def bundle_root() -> Path:
    if is_frozen():
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
    return Path(__file__).resolve().parents[1]


def workspace_root() -> Path:
    env_override = os.getenv("VISUALIZER_TOOL_ROOT", "").strip()
    if env_override:
        return Path(env_override).resolve()
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[1]


def join_root(*parts: str) -> str:
    return str(workspace_root().joinpath(*parts))


def app_path(*parts: str) -> str:
    return str(bundle_root().joinpath("app", *parts))


def bin_path(*parts: str) -> str:
    ws_candidate = workspace_root().joinpath("bin", *parts)
    if ws_candidate.exists() or not is_frozen():
        return str(ws_candidate)
    return str(bundle_root().joinpath("bin", *parts))


def models_path(*parts: str) -> str:
    ws_candidate = workspace_root().joinpath("models", *parts)
    if ws_candidate.exists() or not is_frozen():
        return str(ws_candidate)
    return str(bundle_root().joinpath("models", *parts))


def assets_path(*parts: str) -> str:
    ws_candidate = workspace_root().joinpath("assets", *parts)
    if ws_candidate.exists() or not is_frozen():
        return str(ws_candidate)
    return str(bundle_root().joinpath("assets", *parts))


def temp_path(*parts: str) -> str:
    base = workspace_root().joinpath("temp")
    base.mkdir(parents=True, exist_ok=True)
    return str(base.joinpath(*parts))


def output_path(*parts: str) -> str:
    base = workspace_root().joinpath("output")
    base.mkdir(parents=True, exist_ok=True)
    return str(base.joinpath(*parts))


def ensure_gpu_dll_paths() -> list[str]:
    """Register pip-installed NVIDIA CUDA/cuDNN bin folders on Windows so CTranslate2 & ONNX find them."""
    global _GPU_DLLS_REGISTERED
    added: list[str] = []
    if os.name != "nt":
        return added

    candidate_dirs: list[Path] = []
    # 1. Active venv site-packages/nvidia/*/bin
    py_root = Path(sys.executable).resolve().parents[1]
    for sp in (
        py_root / "Lib" / "site-packages" / "nvidia",
        workspace_root() / ".venv" / "Lib" / "site-packages" / "nvidia",
    ):
        if sp.is_dir():
            candidate_dirs.extend(sorted(p for p in sp.glob("*/bin") if p.is_dir()))
            candidate_dirs.extend(sorted(p for p in sp.glob("*/lib") if p.is_dir()))

    # 2. Local bin/cuda* folders if present
    for b_root in (Path(bin_path()), bundle_root() / "bin"):
        if b_root.is_dir():
            candidate_dirs.extend(sorted(p for p in b_root.glob("cuda*") if p.is_dir()))

    cur_path = os.environ.get("PATH", "")
    cur_parts_lower = {p.strip().lower() for p in cur_path.split(os.pathsep) if p.strip()}
    new_prefixes: list[str] = []

    for d in candidate_dirs:
        d_str = str(d.resolve())
        if d_str.lower() not in cur_parts_lower:
            new_prefixes.append(d_str)
            cur_parts_lower.add(d_str.lower())
        if hasattr(os, "add_dll_directory"):
            try:
                handle = os.add_dll_directory(d_str)
                _DLL_DIR_HANDLES.append(handle)
                added.append(d_str)
            except Exception:
                pass

    if new_prefixes:
        os.environ["PATH"] = os.pathsep.join(new_prefixes) + os.pathsep + cur_path

    _GPU_DLLS_REGISTERED = True
    return added


def find_ffmpeg() -> str:
    candidates = [
        Path(bin_path("ffmpeg", "ffmpeg.exe")),
        Path(bin_path("ffmpeg.exe")),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    found = shutil.which("ffmpeg")
    return found or ""


def find_ffprobe() -> str:
    candidates = [
        Path(bin_path("ffmpeg", "ffprobe.exe")),
        Path(bin_path("ffprobe.exe")),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    found = shutil.which("ffprobe")
    return found or ""


def subprocess_hidden_kwargs() -> dict:
    kwargs: dict = {}
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    return kwargs


def subprocess_text_kwargs() -> dict:
    kwargs = subprocess_hidden_kwargs()
    kwargs.update(text=True, encoding="utf-8", errors="replace")
    return kwargs


# Auto-register CUDA DLL folders on import
ensure_gpu_dll_paths()
