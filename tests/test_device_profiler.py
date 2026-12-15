"""Unit tests for hardware device profiling and optimization pack recommendations."""
from __future__ import annotations

from app.core.device_profiler import detect_device_profile


def test_real_host_device_detection() -> None:
    prof = detect_device_profile(force_refresh=True)
    assert prof.ram_total_mb > 1000
    assert prof.cpu_threads >= 1
    assert prof.best_h264_encoder in ("h264_nvenc", "h264_qsv", "h264_amf", "libx264")
    assert "core:ffmpeg" in prof.recommended_pack_ids
    assert "core:fonts-art" in prof.recommended_pack_ids


def test_tier_nvidia_high_blackwell() -> None:
    prof = detect_device_profile(
        probe_overrides=dict(
            gpu_vendor="nvidia",
            gpu_name="NVIDIA GeForce RTX 5060",
            vram_mb=8192,
            ram_total_mb=32768,
            best_h264_encoder="h264_nvenc",
        )
    )
    assert prof.tier == "nvidia_high"
    assert prof.is_blackwell_or_newer is True
    assert prof.ai_compute_backend == "cuda"
    assert "accel:nvidia-cuda128" in prof.recommended_pack_ids
    assert "addon:lyrics-turbo" in prof.recommended_pack_ids
    assert prof.unload_ai_before_encode is False


def test_tier_nvidia_entry_4gb() -> None:
    prof = detect_device_profile(
        probe_overrides=dict(
            gpu_vendor="nvidia",
            gpu_name="NVIDIA GeForce RTX 3050 Laptop GPU",
            vram_mb=4096,
            ram_total_mb=16384,
            best_h264_encoder="h264_nvenc",
        )
    )
    assert prof.tier == "nvidia_entry"
    assert "accel:nvidia-cuda128" in prof.recommended_pack_ids
    assert "addon:lyrics-medium" in prof.recommended_pack_ids
    assert prof.unload_ai_before_encode is True


def test_tier_amd_or_intel_gpu() -> None:
    prof = detect_device_profile(
        probe_overrides=dict(
            gpu_vendor="amd",
            gpu_name="AMD Radeon RX 6600",
            vram_mb=8192,
            ram_total_mb=16384,
            best_h264_encoder="h264_amf",
        )
    )
    assert prof.tier == "amd_intel_gpu"
    assert prof.ai_compute_backend == "directml"
    assert "accel:directml-vulkan" in prof.recommended_pack_ids


def test_tier_cpu_saver_low_ram() -> None:
    prof = detect_device_profile(
        probe_overrides=dict(
            gpu_vendor="none",
            gpu_name="",
            vram_mb=0,
            ram_total_mb=6144,
            cpu_cores=2,
            cpu_threads=4,
            best_h264_encoder="libx264",
        )
    )
    assert prof.tier == "cpu_saver"
    assert prof.ai_compute_backend == "cpu_int8"
    assert "accel:cpu-lowmem" in prof.recommended_pack_ids
    assert "addon:lyrics-small" in prof.recommended_pack_ids
    assert prof.recommended_resolution == "1280x720"
    assert prof.unload_ai_before_encode is True
