"""Hardware-aware H.264 encoder probing and fallback selection."""
from __future__ import annotations

import os
import subprocess
from typing import Callable

from app.runtime_paths import find_ffmpeg, subprocess_text_kwargs

ENCODER_CACHE: dict[tuple[str, str], bool] = {}
HARDWARE_ENCODERS = ("h264_nvenc", "h264_qsv", "h264_amf")


def quality_levels(video_quality: str = "balanced") -> dict[str, str]:
    key = str(video_quality or "balanced").strip().lower().replace(" ", "_").replace("-", "_")
    if key in ("fast", "low", "draft", "preview"):
        return dict(crf="25", cq="27", nvenc_preset="p2", x264_preset="veryfast")
    if key in ("high", "ultra", "studio"):
        return dict(crf="18", cq="20", nvenc_preset="p5", x264_preset="medium")
    return dict(crf="21", cq="23", nvenc_preset="p4", x264_preset="fast")


def encoder_args(encoder: str, *, fast: bool = False, video_quality: str = "balanced") -> list[str]:
    levels = quality_levels(video_quality)
    if encoder == "h264_nvenc":
        preset = "p2" if fast else levels["nvenc_preset"]
        return ["-c:v", "h264_nvenc", "-preset", preset, "-cq", levels["cq"], "-pix_fmt", "yuv420p"]
    if encoder == "h264_qsv":
        preset = "veryfast" if fast else "fast"
        return ["-c:v", "h264_qsv", "-preset", preset, "-global_quality", levels["cq"], "-pix_fmt", "nv12"]
    if encoder == "h264_amf":
        quality = "speed" if fast else "balanced"
        return [
            "-c:v", "h264_amf",
            "-quality", quality,
            "-rc", "cqp",
            "-qp_i", levels["cq"],
            "-qp_p", levels["cq"],
            "-pix_fmt", "yuv420p",
        ]
    preset = "ultrafast" if fast else levels["x264_preset"]
    return ["-c:v", "libx264", "-preset", preset, "-crf", levels["crf"], "-pix_fmt", "yuv420p"]


def supports_encoder(ffmpeg: str, encoder: str) -> bool:
    if not ffmpeg or not os.path.exists(ffmpeg) and not os.path.isabs(ffmpeg):
        resolved = find_ffmpeg()
        ffmpeg = resolved or ffmpeg
    if not ffmpeg:
        return False
    key = (os.path.abspath(ffmpeg), encoder)
    if key in ENCODER_CACHE:
        return ENCODER_CACHE[key]
    supported = False
    try:
        probe = subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=256x256:r=30:d=0.12",
                "-frames:v",
                "3",
                *encoder_args(encoder, fast=True),
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            timeout=6,
            **subprocess_text_kwargs(),
        )
        supported = probe.returncode == 0
    except (OSError, subprocess.SubprocessError):
        supported = False
    ENCODER_CACHE[key] = supported
    return supported


def preferred_encoder(
    ffmpeg: str | None = None,
    probe: Callable[[str, str], bool] = supports_encoder,
) -> str:
    exe = ffmpeg or find_ffmpeg()
    if not exe:
        return "libx264"
    for name in HARDWARE_ENCODERS:
        if probe(exe, name):
            return name
    return "libx264"


def preferred_args(
    ffmpeg: str | None = None,
    *,
    fast: bool = False,
    video_quality: str = "balanced",
    probe: Callable[[str, str], bool] = supports_encoder,
) -> list[str]:
    enc = preferred_encoder(ffmpeg, probe=probe)
    return encoder_args(enc, fast=fast, video_quality=video_quality)
