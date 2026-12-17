"""Catalog of mandatory core resources and device-specific optimization packs."""
from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import json
from pathlib import Path
from typing import Any

from app.core.device_profiler import DeviceProfile, detect_device_profile
from app.runtime_paths import assets_path, bin_path, find_ffmpeg, find_ffprobe, models_path, workspace_root

FFMPEG_BASE_URL = (
    "https://raw.githubusercontent.com/notepower2k1/CapCap/"
    "0c671ca6c6cfe10f7981267b45d2f44336a3c04d/bin/ffmpeg/"
)
FFMPEG_SHA256 = "5af82a0d4fe2b9eae211b967332ea97edfc51c6b328ca35b827e73eac560dc0d"
FFPROBE_SHA256 = "192a1d6899059765ac8c39764fc3148d4e6049955956dc2029f81f4bd6a8972d"

UVR_MDX_URL = (
    "https://github.com/TRvlvr/model_repo/releases/download/"
    "all_public_uvr_models/UVR-MDX-NET-Inst_HQ_3.onnx"
)
UVR_MDX_SHA256 = "317554b07fe1ea5279a77f2b1520a41ea4b93432560c4ffd08792c30fddf9adc"

GOOGLE_FONTS_URLS = {
    "Montserrat-ExtraBold.ttf": (
        "https://github.com/JulietaUla/Montserrat/raw/master/fonts/ttf/Montserrat-ExtraBold.ttf"
    ),
    "Montserrat-Bold.ttf": (
        "https://github.com/JulietaUla/Montserrat/raw/master/fonts/ttf/Montserrat-Bold.ttf"
    ),
    "DancingScript-Bold.ttf": (
        "https://github.com/impallari/DancingScript/raw/master/fonts/ttf/DancingScript-Bold.ttf"
    ),
}

WHISPER_REPOS = {
    "addon:lyrics-phowhisper-large": ("mad1999/pho-whisper-large-ct2", "phowhisper-large"),
    "addon:lyrics-phowhisper-medium": ("mad1999/pho-whisper-medium-ct2", "phowhisper-medium"),
    "addon:lyrics-phowhisper-small": ("mad1999/pho-whisper-small-ct2", "phowhisper-small"),
    "addon:lyrics-small": ("Systran/faster-whisper-small", "small"),
    "addon:lyrics-medium": ("Systran/faster-whisper-medium", "medium"),
    "addon:lyrics-turbo": ("deepdml/faster-whisper-large-v3-turbo-ct2", "large-v3-turbo"),
}


@dataclass(frozen=True)
class ResourceSpec:
    id: str
    name_vi: str
    category: str  # "core" | "device_accel" | "audio_ai" | "preview"
    size_label: str
    required_for_base: bool
    target_devices_vi: str
    description_vi: str


RESOURCE_SPECS: tuple[ResourceSpec, ...] = (
    ResourceSpec(
        id="core:ffmpeg",
        name_vi="FFmpeg & FFprobe Video Engine (Bắt buộc)",
        category="core",
        size_label="~190 MB (hoặc dùng sẵn trên máy)",
        required_for_base=True,
        target_devices_vi="Mọi máy Windows",
        description_vi="Giải mã mọi định dạng nhạc và xuất video MP4 tốc độ cao (NVENC / QSV / AMF / CPU).",
    ),
    ResourceSpec(
        id="core:fonts-art",
        name_vi="Bộ Font Tiếng Việt & Artwork Mặc Định (Bắt buộc)",
        category="core",
        size_label="~5 MB",
        required_for_base=True,
        target_devices_vi="Mọi máy Windows",
        description_vi="Font tiêu đề phát sáng, chữ viết tay 'Lyrics:' và bộ ảnh bìa nghệ thuật tự động khi file nhạc không có ảnh nhúng.",
    ),
    ResourceSpec(
        id="accel:nvidia-cuda128",
        name_vi="Gói Tăng Tốc GPU NVIDIA (CUDA 12.8 / RTX & GTX)",
        category="device_accel",
        size_label="~650 MB",
        required_for_base=False,
        target_devices_vi="PC / Laptop có card rời NVIDIA (GTX 16xx, RTX 20/30/40/50-series Blackwell)",
        description_vi="Cài đặt ONNX Runtime CUDA + CTranslate2 CUDA + Faster-Whisper chạy trực tiếp trên nhân GPU NVIDIA, kết hợp xuất video h264_nvenc siêu tốc.",
    ),
    ResourceSpec(
        id="accel:directml-vulkan",
        name_vi="Gói Tăng Tốc GPU AMD Radeon & Intel Arc / Iris Xe (DirectML)",
        category="device_accel",
        size_label="~140 MB",
        required_for_base=False,
        target_devices_vi="Máy dùng card AMD Radeon, Intel Arc hoặc iGPU Intel Iris Xe",
        description_vi="Cài đặt ONNX Runtime DirectML giúp tách giọng & chạy AI trên GPU không có CUDA, kết hợp xuất video phần cứng h264_amf / h264_qsv.",
    ),
    ResourceSpec(
        id="accel:cpu-lowmem",
        name_vi="Gói Tối Ưu Máy Yếu CPU & RAM Thấp (INT8 Low-Memory)",
        category="device_accel",
        size_label="~45 MB",
        required_for_base=False,
        target_devices_vi="Laptop văn phòng không card rời, Mini-PC, RAM <= 8 GB",
        description_vi="Kích hoạt runtime CPU INT8 nhẹ + cơ chế xả sạch RAM AI trước khi mở FFmpeg để không bao giờ bị tràn RAM hay đơ máy.",
    ),
    ResourceSpec(
        id="addon:vocal-uvr",
        name_vi="AI Tách Giọng Nhạc Remix — UVR MDX-NET Light",
        category="audio_ai",
        size_label="67 MB",
        required_for_base=False,
        target_devices_vi="Mọi máy (RAM/VRAM >= 2 GB)",
        description_vi="Tách riêng giọng hát sạch khỏi nền nhạc EDM/Vinahouse dày bass trước khi căn chữ Karaoke giúp bắt lời chính xác gấp nhiều lần.",
    ),
    ResourceSpec(
        id="addon:vocal-demucs",
        name_vi="AI Tách 4 Rãnh Nhạc Cụ Phòng Thu — Demucs 4-Stem + Stable-TS",
        category="audio_ai",
        size_label="~1.8 GB",
        required_for_base=False,
        target_devices_vi="Máy cấu hình khá/mạnh (Khuyên dùng GPU >= 6 GB VRAM)",
        description_vi="Tách riêng 4 kênh (Vocals, Drums, Bass, Other) để cánh sóng nhạc đập đúng tiếng Kick/Bass thật và hỗ trợ Forced Alignment (stable-ts).",
    ),
    ResourceSpec(
        id="addon:lyrics-small",
        name_vi="AI Tự Chép & Căn Lời Karaoke — Gói Nhẹ (Whisper Small)",
        category="audio_ai",
        size_label="~245 MB",
        required_for_base=False,
        target_devices_vi="Máy yếu CPU / Laptop văn phòng / VRAM <= 4 GB",
        description_vi="Tự động nghe nhạc chép lời tiếng Việt/Anh và căn thời gian sáng chữ Karaoke từng từ với mức tiêu thụ RAM rất thấp.",
    ),
    ResourceSpec(
        id="addon:lyrics-medium",
        name_vi="AI Tự Chép & Căn Lời Karaoke — Gói Cân Bằng (Whisper Medium)",
        category="audio_ai",
        size_label="~1.45 GB",
        required_for_base=False,
        target_devices_vi="iGPU mạnh / GPU tầm trung 4–6 GB VRAM",
        description_vi="Độ chính xác nhận diện lời bài hát tiếng Việt & tiếng Anh cao, cân bằng tốt giữa tốc độ và dung lượng.",
    ),
    ResourceSpec(
        id="addon:lyrics-phowhisper-large",
        name_vi="🇻🇳 AI Chuẩn Tiếng Việt Cao Cấp — VinAI PhoWhisper Large (Khuyên Dùng)",
        category="audio_ai",
        size_label="~3.0 GB",
        required_for_base=False,
        target_devices_vi="GPU NVIDIA >= 6 GB VRAM (RTX 3060 / 4060 / 5060+)",
        description_vi="Mô hình chuyên biệt Tiếng Việt của VinAI (844 giờ dữ liệu sạch): chuẩn dấu thanh Tiếng Việt, không bị lỗi ảo giác YouTube ở đoạn điệp khúc và căn khớp từng từ cực chuẩn.",
    ),
    ResourceSpec(
        id="addon:lyrics-phowhisper-medium",
        name_vi="🇻🇳 AI Chuẩn Tiếng Việt Cân Bằng — VinAI PhoWhisper Medium",
        category="audio_ai",
        size_label="~1.5 GB",
        required_for_base=False,
        target_devices_vi="GPU 4–6 GB VRAM hoặc CPU mạnh",
        description_vi="Bản VinAI PhoWhisper tầm trung chuyên Tiếng Việt, cân bằng giữa độ chính xác dấu thanh và dung lượng VRAM.",
    ),
    ResourceSpec(
        id="addon:lyrics-phowhisper-small",
        name_vi="🇻🇳 AI Chuẩn Tiếng Việt Nhẹ — VinAI PhoWhisper Small",
        category="audio_ai",
        size_label="~480 MB",
        required_for_base=False,
        target_devices_vi="Máy yếu CPU / Laptop văn phòng / VRAM <= 4 GB",
        description_vi="Bản VinAI PhoWhisper siêu nhẹ chạy mượt trên CPU/RAM thấp mà vẫn tối ưu riêng cho Tiếng Việt.",
    ),
    ResourceSpec(
        id="addon:lyrics-turbo",
        name_vi="AI Tự Chép & Căn Lời Karaoke — Gói Cao Cấp (Large-v3-Turbo)",
        category="audio_ai",
        size_label="~1.6 GB",
        required_for_base=False,
        target_devices_vi="GPU NVIDIA >= 6 GB VRAM (như RTX 5060 / 4060 / 3060+)",
        description_vi="Model mới nhất chuẩn phòng thu: nhận diện cực chuẩn cả nhạc Remix nhanh tiếng Việt lẫn tiếng Anh với tốc độ xử lý rất nhanh trên GPU.",
    ),
)

SPEC_BY_ID: dict[str, ResourceSpec] = {s.id: s for s in RESOURCE_SPECS}


def _receipt_path(resource_id: str) -> Path:
    safe_name = resource_id.replace(":", "_") + ".json"
    return workspace_root().joinpath("bin", "receipts", safe_name)


def has_receipt(resource_id: str) -> bool:
    path = _receipt_path(resource_id)
    if not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload.get("id") == resource_id and payload.get("installed") is True
    except Exception:
        return False


def _module_available(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def is_resource_installed(resource_id: str) -> bool:
    if resource_id == "core:ffmpeg":
        return bool(find_ffmpeg()) and bool(find_ffprobe())

    if resource_id == "core:fonts-art":
        fonts_dir = Path(assets_path("fonts"))
        art_dir = Path(assets_path("default_artworks"))
        has_fonts = (fonts_dir / "display_bold.ttf").is_file() and (fonts_dir / "script_bold.ttf").is_file()
        has_art = (art_dir / "neon_wave.png").is_file()
        return has_fonts and has_art

    if resource_id == "accel:nvidia-cuda128":
        if not (_module_available("onnxruntime") and _module_available("faster_whisper")):
            return False
        return has_receipt(resource_id)

    if resource_id == "accel:directml-vulkan":
        if not (_module_available("onnxruntime") and _module_available("faster_whisper")):
            return False
        return has_receipt(resource_id)

    if resource_id == "accel:cpu-lowmem":
        if not (_module_available("onnxruntime") and _module_available("faster_whisper")):
            return False
        return has_receipt(resource_id)

    if resource_id == "addon:vocal-uvr":
        uvr_file = Path(bin_path("UVR-MDX-NET-Inst_HQ_3.onnx"))
        return uvr_file.is_file() and uvr_file.stat().st_size > 50_000_000

    if resource_id == "addon:vocal-demucs":
        return _module_available("demucs") and _module_available("stable_whisper")

    if resource_id in WHISPER_REPOS:
        _, folder_name = WHISPER_REPOS[resource_id]
        model_dir = Path(models_path("whisper", folder_name))
        return (model_dir / "model.bin").is_file() and (model_dir / "config.json").is_file()

    return False


def list_resources_with_status(profile: DeviceProfile | None = None) -> list[dict[str, Any]]:
    prof = profile or detect_device_profile()
    recommended = set(prof.recommended_pack_ids)
    entries: list[dict[str, Any]] = []
    for spec in RESOURCE_SPECS:
        installed = is_resource_installed(spec.id)
        entries.append(
            {
                "id": spec.id,
                "name_vi": spec.name_vi,
                "category": spec.category,
                "size_label": spec.size_label,
                "required_for_base": spec.required_for_base,
                "recommended_for_device": spec.id in recommended,
                "target_devices_vi": spec.target_devices_vi,
                "description_vi": spec.description_vi,
                "status": "installed" if installed else "missing",
            }
        )
    return entries


def missing_core_resources() -> list[ResourceSpec]:
    return [spec for spec in RESOURCE_SPECS if spec.required_for_base and not is_resource_installed(spec.id)]


def best_installed_whisper_model_dir(*, prefer_vietnamese: bool = True) -> Path | None:
    if prefer_vietnamese:
        order = (
            "addon:lyrics-phowhisper-large",
            "addon:lyrics-phowhisper-medium",
            "addon:lyrics-phowhisper-small",
            "addon:lyrics-turbo",
            "addon:lyrics-medium",
            "addon:lyrics-small",
        )
    else:
        order = (
            "addon:lyrics-turbo",
            "addon:lyrics-medium",
            "addon:lyrics-small",
            "addon:lyrics-phowhisper-large",
            "addon:lyrics-phowhisper-medium",
            "addon:lyrics-phowhisper-small",
        )
    for rid in order:
        if is_resource_installed(rid):
            _, folder_name = WHISPER_REPOS[rid]
            return Path(models_path("whisper", folder_name))
    return None
