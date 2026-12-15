"""Centralized workspace paths and Windows subprocess helpers for VisualizerTool."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path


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
