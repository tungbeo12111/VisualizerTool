"""Atomic installer for Core Base resources and device-specific optimization packs."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import requests

from app.runtime_paths import assets_path, bin_path, models_path, subprocess_text_kwargs, workspace_root
from app.services.resource_catalog import (
    FFMPEG_BASE_URL,
    FFMPEG_SHA256,
    FFPROBE_SHA256,
    GOOGLE_FONTS_URLS,
    SPEC_BY_ID,
    UVR_MDX_SHA256,
    UVR_MDX_URL,
    WHISPER_REPOS,
    is_resource_installed,
)

ProgressCallback = Callable[[int, str], None]


def _emit(cb: ProgressCallback | None, percent: int, msg: str) -> None:
    if cb is not None:
        cb(percent, msg)


def _write_receipt(resource_id: str, extra: dict | None = None) -> None:
    receipt_dir = workspace_root().joinpath("bin", "receipts")
    receipt_dir.mkdir(parents=True, exist_ok=True)
    safe_name = resource_id.replace(":", "_") + ".json"
    payload = {"id": resource_id, "installed": True}
    if extra:
        payload.update(extra)
    target = receipt_dir / safe_name
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(target)


def _download_with_sha256(
    url: str,
    dest: Path,
    *,
    expected_sha256: str | None = None,
    progress_cb: ProgressCallback | None = None,
    label: str = "",
) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".dl-", dir=dest.parent) as tmp_dir:
        tmp_file = Path(tmp_dir) / dest.name
        hasher = hashlib.sha256()
        with requests.get(url, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("Content-Length") or 0)
            downloaded = 0
            with tmp_file.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=262_144):
                    if not chunk:
                        continue
                    fh.write(chunk)
                    hasher.update(chunk)
                    downloaded += len(chunk)
                    if total > 0:
                        pct = int(downloaded * 100 / total)
                        _emit(progress_cb, pct, f"Đang tải {label or dest.name} ({pct}%)...")
        if expected_sha256 and hasher.hexdigest().lower() != expected_sha256.lower():
            raise RuntimeError(f"Sai mã kiểm tra SHA-256 cho {dest.name}.")
        os.replace(tmp_file, dest)


def _generate_procedural_artwork(dest: Path, palette: tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    size = 900
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) / size
    c1, c2, c3 = [np.array(c, dtype=np.float32) for c in palette]

    mix1 = np.clip(0.6 * x + 0.4 * y, 0.0, 1.0)[..., None]
    radial = np.clip(1.0 - np.hypot(x - 0.35, y - 0.35) * 1.45, 0.0, 1.0)[..., None]
    rgb = c1 * (1.0 - mix1) + c2 * mix1
    rgb = rgb * (1.0 - 0.55 * radial) + c3 * (0.55 * radial)
    img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")

    overlay = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    for r, alpha in ((310, 42), (245, 65), (175, 88), (95, 110)):
        draw.ellipse((size // 2 - r, size // 2 - r, size // 2 + r, size // 2 + r), outline=(255, 255, 255, alpha), width=3)
    blurred = overlay.filter(ImageFilter.GaussianBlur(radius=1.5))
    final_img = Image.alpha_composite(img.convert("RGBA"), blurred).convert("RGB")
    final_img.save(dest, format="PNG", optimize=True)


def _install_fonts_and_artworks(progress_cb: ProgressCallback | None = None) -> None:
    fonts_dir = Path(assets_path("fonts"))
    fonts_dir.mkdir(parents=True, exist_ok=True)

    win_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    fallback_map = {
        "display_bold.ttf": ["segoeuib.ttf", "arialbd.ttf", "tahomabd.ttf"],
        "body_bold.ttf": ["segoeuib.ttf", "calibrib.ttf", "arialbd.ttf"],
        "script_bold.ttf": ["segoeprb.ttf", "segoeuib.ttf", "arialbd.ttf"],
    }

    online_targets = [
        ("Montserrat-ExtraBold.ttf", "display_bold.ttf"),
        ("Montserrat-Bold.ttf", "body_bold.ttf"),
        ("DancingScript-Bold.ttf", "script_bold.ttf"),
    ]
    for idx, (remote_name, local_alias) in enumerate(online_targets):
        target = fonts_dir / local_alias
        if target.is_file() and target.stat().st_size > 20_000:
            continue
        _emit(progress_cb, 10 + idx * 20, f"Đang chuẩn bị font {local_alias}...")
        copied_system = False
        # Prefer system Windows fonts first for guaranteed 100% Vietnamese glyph coverage offline,
        # and keep online download as backup if running on a stripped Windows image.
        for candidate in fallback_map[local_alias]:
            sys_font = win_fonts / candidate
            if sys_font.is_file():
                shutil.copy2(sys_font, target)
                copied_system = True
                break
        if not copied_system:
            url = GOOGLE_FONTS_URLS[remote_name]
            _download_with_sha256(url, target, progress_cb=progress_cb, label=local_alias)

    _emit(progress_cb, 75, "Đang tạo bộ Artwork mặc định cho các Mẫu...")
    art_dir = Path(assets_path("default_artworks"))
    palettes = {
        "neon_wave.png": ((18, 26, 58), (112, 32, 96), (255, 138, 48)),
        "cyber_violet.png": ((12, 16, 42), (44, 96, 168), (0, 224, 255)),
        "sunset_gold.png": ((36, 18, 28), (148, 52, 38), (255, 198, 68)),
    }
    for filename, pal in palettes.items():
        art_path = art_dir / filename
        if not art_path.is_file():
            _generate_procedural_artwork(art_path, pal)
    _emit(progress_cb, 100, "Đã hoàn tất Bộ Font Tiếng Việt & Artwork mặc định.")


def _run_pip_uninstall(packages: list[str]) -> None:
    uv_exe = shutil.which("uv")
    if uv_exe:
        cmd = [uv_exe, "pip", "uninstall", "--python", sys.executable, *packages]
    else:
        cmd = [sys.executable, "-m", "pip", "uninstall", "-y", *packages]
    subprocess.run(cmd, capture_output=True, **subprocess_text_kwargs())


def _run_pip_install(packages: list[str], progress_cb: ProgressCallback | None, label: str) -> None:
    _emit(progress_cb, 15, f"Đang cài đặt thư viện tối ưu: {label}...")
    uv_exe = shutil.which("uv")
    if uv_exe:
        cmd = [uv_exe, "pip", "install", "--python", sys.executable, *packages]
    else:
        cmd = [sys.executable, "-m", "pip", "install", "--upgrade", *packages]
    proc = subprocess.run(cmd, capture_output=True, **subprocess_text_kwargs())
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()[-600:]
        raise RuntimeError(f"Cài đặt gói Python thất bại ({label}):\n{err}")
    _emit(progress_cb, 100, f"Đã cài xong {label}.")


def _download_whisper_ct2_model(resource_id: str, progress_cb: ProgressCallback | None) -> None:
    repo_id, folder_name = WHISPER_REPOS[resource_id]
    target_dir = Path(models_path("whisper", folder_name))
    target_dir.mkdir(parents=True, exist_ok=True)
    if not is_resource_installed("accel:nvidia-cuda128") and not is_resource_installed("accel:directml-vulkan") and not is_resource_installed("accel:cpu-lowmem"):
        _run_pip_install(["huggingface_hub", "faster-whisper", "ctranslate2>=4.6.3,<5", "av<19"], progress_cb, "Faster-Whisper Runtime")
    else:
        _run_pip_install(["huggingface_hub"], progress_cb, "HuggingFace Hub")

    _emit(progress_cb, 35, f"Đang tải model AI Karaoke ({repo_id})...")
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=repo_id,
        local_dir=str(target_dir),
        local_dir_use_symlinks=False,
    )
    _emit(progress_cb, 100, f"Đã tải xong model {folder_name}.")


def install_resource(resource_id: str, progress_cb: ProgressCallback | None = None) -> None:
    if resource_id not in SPEC_BY_ID:
        raise KeyError(f"Không tìm thấy mã gói tài nguyên: {resource_id}")

    if resource_id == "core:ffmpeg":
        if is_resource_installed("core:ffmpeg"):
            _emit(progress_cb, 100, "FFmpeg đã sẵn sàng trên hệ thống.")
            return
        ffmpeg_dir = Path(bin_path("ffmpeg"))
        _download_with_sha256(
            FFMPEG_BASE_URL + "ffmpeg.exe",
            ffmpeg_dir / "ffmpeg.exe",
            expected_sha256=FFMPEG_SHA256,
            progress_cb=progress_cb,
            label="ffmpeg.exe",
        )
        _download_with_sha256(
            FFMPEG_BASE_URL + "ffprobe.exe",
            ffmpeg_dir / "ffprobe.exe",
            expected_sha256=FFPROBE_SHA256,
            progress_cb=progress_cb,
            label="ffprobe.exe",
        )
        _emit(progress_cb, 100, "Đã cài xong FFmpeg & FFprobe.")
        return

    if resource_id == "core:fonts-art":
        _install_fonts_and_artworks(progress_cb)
        return

    if resource_id == "accel:nvidia-cuda128":
        _run_pip_uninstall(["onnxruntime", "onnxruntime-directml"])
        _run_pip_install(
            [
                "onnxruntime-gpu>=1.20.1,<1.23",
                "ctranslate2>=4.6.3,<5",
                "faster-whisper",
                "huggingface_hub",
                "av<19",
                "nvidia-cublas-cu12",
                "nvidia-cudnn-cu12",
                "nvidia-cuda-runtime-cu12",
                "nvidia-cufft-cu12",
            ],
            progress_cb,
            "Gói Tăng Tốc GPU NVIDIA (CUDA 12)",
        )
        _write_receipt(resource_id, {"backend": "cuda"})
        return

    if resource_id == "accel:directml-vulkan":
        _run_pip_uninstall(["onnxruntime", "onnxruntime-gpu"])
        _run_pip_install(
            [
                "onnxruntime-directml",
                "ctranslate2>=4.6.3,<5",
                "faster-whisper",
                "huggingface_hub",
                "av<19",
            ],
            progress_cb,
            "Gói Tăng Tốc GPU AMD / Intel (DirectML)",
        )
        _write_receipt(resource_id, {"backend": "directml"})
        return

    if resource_id == "accel:cpu-lowmem":
        _run_pip_uninstall(["onnxruntime-gpu", "onnxruntime-directml"])
        _run_pip_install(
            [
                "onnxruntime",
                "ctranslate2>=4.6.3,<5",
                "faster-whisper",
                "huggingface_hub",
                "av<19",
            ],
            progress_cb,
            "Gói Tối Ưu CPU INT8 & Tiết Kiệm RAM",
        )
        _write_receipt(resource_id, {"backend": "cpu_int8", "low_memory_flush": True})
        return

    if resource_id == "addon:vocal-uvr":
        target = Path(bin_path("UVR-MDX-NET-Inst_HQ_3.onnx"))
        # Reuse existing verified file from local disk if user has AIEditor nearby to save bandwidth, else download
        ai_editor_copy = Path(r"D:\AIEditor\bin\UVR-MDX-NET-Inst_HQ_3.onnx")
        if ai_editor_copy.is_file():
            digest = hashlib.sha256(ai_editor_copy.read_bytes()).hexdigest()
            if digest.lower() == UVR_MDX_SHA256.lower():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ai_editor_copy, target)
                _emit(progress_cb, 100, "Đã kích hoạt UVR MDX-NET (xác thực SHA-256 hợp lệ).")
                return
        _download_with_sha256(
            UVR_MDX_URL,
            target,
            expected_sha256=UVR_MDX_SHA256,
            progress_cb=progress_cb,
            label="UVR-MDX-NET-Inst_HQ_3.onnx",
        )
        _emit(progress_cb, 100, "Đã cài xong model tách giọng UVR MDX-NET.")
        return

    if resource_id == "addon:vocal-demucs":
        _run_pip_install(["demucs", "stable-ts"], progress_cb, "Demucs 4-Stem & Stable-TS Alignment")
        _write_receipt(resource_id)
        return

    if resource_id in WHISPER_REPOS:
        _download_whisper_ct2_model(resource_id, progress_cb)
        return
