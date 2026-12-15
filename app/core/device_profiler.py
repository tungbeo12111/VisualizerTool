"""Hardware detection and device-specific optimization recommendations."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
import platform
import shutil
import subprocess
from typing import Any, Literal

import psutil

from app.h264_encoding import preferred_encoder
from app.runtime_paths import find_ffmpeg, subprocess_text_kwargs

DeviceTier = Literal["nvidia_high", "nvidia_entry", "amd_intel_gpu", "cpu_saver"]
GpuVendor = Literal["nvidia", "amd", "intel", "none"]


@dataclass(frozen=True)
class DeviceProfile:
    gpu_vendor: GpuVendor
    gpu_name: str
    vram_mb: int
    driver_version: str
    is_blackwell_or_newer: bool
    ram_total_mb: int
    ram_available_mb: int
    cpu_name: str
    cpu_cores: int
    cpu_threads: int
    avx2_supported: bool
    best_h264_encoder: str
    ai_compute_backend: str
    tier: DeviceTier
    recommended_pack_ids: tuple[str, ...]
    render_workers: int
    unload_ai_before_encode: bool
    recommended_resolution: str
    recommended_fps: int

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["recommended_pack_ids"] = list(self.recommended_pack_ids)
        data["summary_vi"] = self.summary_vi()
        data["advice_vi"] = self.advice_vi()
        return data

    def summary_vi(self) -> str:
        gpu_part = (
            f"{self.gpu_name} ({self.vram_mb // 1024 if self.vram_mb >= 1024 else self.vram_mb}"
            f"{' GB' if self.vram_mb >= 1024 else ' MB'} VRAM)"
            if self.gpu_vendor != "none" and self.gpu_name
            else "Không có GPU rời (Chế độ CPU)"
        )
        ram_gb = max(1, round(self.ram_total_mb / 1024))
        return f"{gpu_part} | RAM {ram_gb} GB | Encoder: {self.best_h264_encoder}"

    def advice_vi(self) -> str:
        if self.tier == "nvidia_high":
            arch_note = " (tương thích kiến trúc Blackwell CUDA 12.8)" if self.is_blackwell_or_newer else ""
            return (
                f"Thiết bị hiệu năng cao NVIDIA{arch_note}: Khuyên cài gói Tăng tốc CUDA 12.8 + "
                "Tách giọng UVR/Demucs + AI Karaoke Whisper Turbo để xuất 1080p siêu tốc qua NVENC."
            )
        if self.tier == "nvidia_entry":
            return (
                "Thiết bị NVIDIA tầm trung (VRAM < 6 GB): Khuyên cài gói Tăng tốc CUDA + "
                "Tách giọng UVR Light (67 MB) + AI Karaoke Whisper Medium/Small để tối ưu VRAM."
            )
        if self.tier == "amd_intel_gpu":
            return (
                "Thiết bị GPU AMD / Intel: Khuyên cài gói Tăng tốc DirectML + "
                f"Tách giọng UVR Light + Whisper Medium/Small và xuất phần cứng qua {self.best_h264_encoder}."
            )
        return (
            "Thiết bị tiết kiệm tài nguyên (CPU / RAM thấp): Khuyên cài gói Tối ưu CPU INT8 Low-Memory + "
            "Whisper Small INT8. Tool sẽ tự xả sạch model AI khỏi RAM trước khi mở FFmpeg để chống đơ máy."
        )


def _probe_nvidia_smi() -> dict[str, Any] | None:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        proc = subprocess.run(
            [
                exe,
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            timeout=4,
            **subprocess_text_kwargs(),
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        first_line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) < 2:
            return None
        name = parts[0]
        vram_mb = int(float(parts[1]))
        driver = parts[2] if len(parts) > 2 else ""
        return {"vendor": "nvidia", "name": name, "vram_mb": vram_mb, "driver": driver}
    except Exception:
        return None


def _probe_windows_video_controllers() -> dict[str, Any] | None:
    if os.name != "nt":
        return None
    try:
        cmd = [
            "powershell",
            "-NoProfile",
            "-Command",
            "Get-CimInstance Win32_VideoController | Select-Object Name, AdapterRAM, DriverVersion | ConvertTo-Json -Compress",
        ]
        proc = subprocess.run(cmd, capture_output=True, timeout=5, **subprocess_text_kwargs())
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        parsed = json.loads(proc.stdout.strip())
        items = parsed if isinstance(parsed, list) else [parsed]
        best: dict[str, Any] | None = None
        best_score = -1
        for item in items:
            if not isinstance(item, dict):
                continue
            name = str(item.get("Name") or "").strip()
            lower = name.lower()
            if not name or "basic display" in lower or "virtual" in lower or "parsec" in lower:
                continue
            raw_ram = int(item.get("AdapterRAM") or 0)
            vram_mb = max(0, raw_ram // (1024 * 1024))
            vendor: GpuVendor = "none"
            score = vram_mb
            if "nvidia" in lower or "geforce" in lower or "rtx" in lower or "gtx" in lower:
                vendor = "nvidia"
                score += 100_000
            elif "amd" in lower or "radeon" in lower:
                vendor = "amd"
                score += 50_000
            elif "intel" in lower or "arc" in lower or "iris" in lower:
                vendor = "intel"
                score += 20_000
            if score > best_score:
                best_score = score
                best = {
                    "vendor": vendor,
                    "name": name,
                    "vram_mb": vram_mb,
                    "driver": str(item.get("DriverVersion") or ""),
                }
        return best
    except Exception:
        return None


def _is_blackwell_gpu(gpu_name: str) -> bool:
    lower = gpu_name.lower()
    return any(tag in lower for tag in ("rtx 50", "rtx 5050", "rtx 5060", "rtx 5070", "rtx 5080", "rtx 5090", "blackwell", "b100", "b200"))


def classify_hardware(
    *,
    gpu_vendor: GpuVendor,
    gpu_name: str,
    vram_mb: int,
    driver_version: str,
    ram_total_mb: int,
    ram_available_mb: int,
    cpu_name: str,
    cpu_cores: int,
    cpu_threads: int,
    avx2_supported: bool,
    best_h264_encoder: str,
) -> DeviceProfile:
    is_blackwell = gpu_vendor == "nvidia" and _is_blackwell_gpu(gpu_name)

    if gpu_vendor == "nvidia" and vram_mb >= 5800 and ram_total_mb >= 10000:
        tier: DeviceTier = "nvidia_high"
        ai_backend = "cuda"
        packs = (
            "core:ffmpeg",
            "core:fonts-art",
            "accel:nvidia-cuda128",
            "addon:vocal-uvr",
            "addon:lyrics-turbo",
        )
        workers = min(8, max(2, cpu_threads // 2))
        unload_before_encode = False
        res = "1920x1080"
        fps = 30
    elif gpu_vendor == "nvidia" and vram_mb >= 2000:
        tier = "nvidia_entry"
        ai_backend = "cuda"
        packs = (
            "core:ffmpeg",
            "core:fonts-art",
            "accel:nvidia-cuda128",
            "addon:vocal-uvr",
            "addon:lyrics-medium" if vram_mb >= 3800 else "addon:lyrics-small",
        )
        workers = min(4, max(2, cpu_threads // 2))
        unload_before_encode = True
        res = "1920x1080"
        fps = 30
    elif gpu_vendor in ("amd", "intel") and ram_total_mb >= 8500:
        tier = "amd_intel_gpu"
        ai_backend = "directml"
        packs = (
            "core:ffmpeg",
            "core:fonts-art",
            "accel:directml-vulkan",
            "addon:vocal-uvr",
            "addon:lyrics-medium" if ram_total_mb >= 14000 else "addon:lyrics-small",
        )
        workers = min(4, max(2, cpu_threads // 2))
        unload_before_encode = True
        res = "1920x1080"
        fps = 30
    else:
        tier = "cpu_saver"
        ai_backend = "cpu_int8"
        packs = (
            "core:ffmpeg",
            "core:fonts-art",
            "accel:cpu-lowmem",
            "addon:lyrics-small",
        )
        workers = min(2, max(1, cpu_cores // 2))
        unload_before_encode = True
        res = "1280x720" if ram_total_mb < 7500 else "1920x1080"
        fps = 30

    return DeviceProfile(
        gpu_vendor=gpu_vendor,
        gpu_name=gpu_name,
        vram_mb=vram_mb,
        driver_version=driver_version,
        is_blackwell_or_newer=is_blackwell,
        ram_total_mb=ram_total_mb,
        ram_available_mb=ram_available_mb,
        cpu_name=cpu_name,
        cpu_cores=cpu_cores,
        cpu_threads=cpu_threads,
        avx2_supported=avx2_supported,
        best_h264_encoder=best_h264_encoder,
        ai_compute_backend=ai_backend,
        tier=tier,
        recommended_pack_ids=packs,
        render_workers=workers,
        unload_ai_before_encode=unload_before_encode,
        recommended_resolution=res,
        recommended_fps=fps,
    )


_CACHED_PROFILE: DeviceProfile | None = None


def detect_device_profile(*, force_refresh: bool = False, probe_overrides: dict[str, Any] | None = None) -> DeviceProfile:
    global _CACHED_PROFILE
    if _CACHED_PROFILE is not None and not force_refresh and not probe_overrides:
        return _CACHED_PROFILE

    vm = psutil.virtual_memory()
    ram_total_mb = int(vm.total // (1024 * 1024))
    ram_avail_mb = int(vm.available // (1024 * 1024))
    cpu_threads = os.cpu_count() or 4
    cpu_cores = psutil.cpu_count(logical=False) or max(1, cpu_threads // 2)
    cpu_name = platform.processor() or platform.machine() or "x86_64 CPU"
    avx2 = platform.machine().lower() in ("amd64", "x86_64")

    gpu_info = None
    if not probe_overrides or "gpu_vendor" not in probe_overrides:
        gpu_info = _probe_nvidia_smi() or _probe_windows_video_controllers()

    gpu_vendor: GpuVendor = (gpu_info or {}).get("vendor", "none")
    gpu_name = (gpu_info or {}).get("name", "")
    vram_mb = int((gpu_info or {}).get("vram_mb", 0))
    driver = (gpu_info or {}).get("driver", "")

    if probe_overrides and "best_h264_encoder" in probe_overrides:
        best_enc = str(probe_overrides["best_h264_encoder"])
    else:
        ffmpeg_exe = find_ffmpeg()
        best_enc = preferred_encoder(ffmpeg_exe) if ffmpeg_exe else "libx264"

    params: dict[str, Any] = dict(
        gpu_vendor=gpu_vendor,
        gpu_name=gpu_name,
        vram_mb=vram_mb,
        driver_version=driver,
        ram_total_mb=ram_total_mb,
        ram_available_mb=ram_avail_mb,
        cpu_name=cpu_name,
        cpu_cores=cpu_cores,
        cpu_threads=cpu_threads,
        avx2_supported=avx2,
        best_h264_encoder=best_enc,
    )
    if probe_overrides:
        params.update(probe_overrides)

    profile = classify_hardware(**params)
    if not probe_overrides:
        _CACHED_PROFILE = profile
    return profile
