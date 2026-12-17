"""End-to-end zero-config render pipeline: Ingest -> Lyrics/Spectrum -> Multi-threaded FFmpeg Pipe."""
from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import subprocess
import threading
import time
from typing import Callable

from PIL import Image

from app.audio.lyrics_aligner import build_lyrics_document
from app.audio.media_ingest import IngestedTrack, ingest_audio_track
from app.audio.spectrum_analyzer import AudioSpectrumData, analyze_spectrum
from app.core.device_profiler import DeviceProfile, detect_device_profile
from app.core.lyrics_schema import LyricsDocument
from app.h264_encoding import encoder_args, preferred_encoder
from app.runtime_paths import find_ffmpeg, subprocess_hidden_kwargs
from app.templates.registry import get_template, get_theme
from app.templates.text_effects import TextStyleConfig

ProgressFn = Callable[[int, str], None]


@dataclass
class PreparedRenderSession:
    ingested: IngestedTrack
    lyrics: LyricsDocument
    spectrum: AudioSpectrumData
    template_id: str
    theme_id: str
    text_style: TextStyleConfig
    width: int
    height: int
    fps: int
    profile: DeviceProfile
    template_ctx: dict
    base_lyrics: LyricsDocument | None = None

    def set_text_style(self, style: TextStyleConfig) -> None:
        self.text_style = style
        self.template_ctx["text_style"] = style
        if self.base_lyrics is not None:
            shifted = copy.deepcopy(self.base_lyrics)
            if style.sync_offset_ms:
                shifted.shift_all(style.sync_offset_ms / 1000.0)
            self.lyrics = shifted
            self.template_ctx["lyrics"] = shifted


def resolve_resolution_for_device(template_id: str, profile: DeviceProfile, resolution_override: str = "") -> tuple[int, int]:
    tmpl = get_template(template_id)
    if resolution_override and "x" in resolution_override.lower():
        w_str, h_str = resolution_override.lower().split("x", 1)
        return int(w_str), int(h_str)

    def_w, def_h = tmpl.default_resolution
    if profile.tier == "cpu_saver" and profile.ram_total_mb < 7500:
        if tmpl.aspect_ratio == "9:16":
            return (720, 1280)
        return (1280, 720)
    return (def_w, def_h)


def prepare_session(
    audio_path: str | Path,
    *,
    template_id: str = "supercar_dual_wing",
    theme_id: str = "sunset_rainbow",
    text_style: TextStyleConfig | None = None,
    custom_cover_path: str | Path | None = None,
    custom_title: str = "",
    custom_artist: str = "",
    custom_remix_tag: str = "",
    custom_lyrics_text: str = "",
    existing_lyrics_doc: LyricsDocument | None = None,
    existing_spectrum: AudioSpectrumData | None = None,
    enable_karaoke: bool = True,
    language_mode: str = "vi",
    auto_fetch_online_lyrics: bool = True,
    fps: int = 0,
    resolution: str = "",
    max_duration_sec: float | None = None,
    profile: DeviceProfile | None = None,
    progress_cb: ProgressFn | None = None,
) -> PreparedRenderSession:
    prof = profile or detect_device_profile()
    theme = get_theme(theme_id)
    tmpl = get_template(template_id)
    target_fps = fps if fps > 0 else prof.recommended_fps
    width, height = resolve_resolution_for_device(template_id, prof, resolution)

    if progress_cb:
        progress_cb(5, "Đang đọc file nhạc, ảnh bìa và thông tin bài hát...")

    ingested = ingest_audio_track(
        audio_path,
        custom_cover_path=custom_cover_path,
        custom_title=custom_title,
        custom_artist=custom_artist,
        custom_remix_tag=custom_remix_tag,
        custom_lyrics_text=custom_lyrics_text,
        theme_artwork_name=theme.default_artwork,
    )
    if max_duration_sec and max_duration_sec > 0:
        ingested.duration_sec = min(ingested.duration_sec or max_duration_sec, max_duration_sec)

    if existing_spectrum is not None:
        spectrum = existing_spectrum
    else:
        if progress_cb:
            progress_cb(18, "Đang phân tích phổ tần số sóng nhạc FFT...")
        spectrum = analyze_spectrum(
            ingested.audio_path,
            fps=target_fps,
            n_bands=72,
            max_duration_sec=max_duration_sec,
        )

    if existing_lyrics_doc is not None:
        base_lyrics = existing_lyrics_doc
    else:
        base_lyrics = build_lyrics_document(
            ingested,
            enable_karaoke=enable_karaoke,
            language_mode=language_mode,
            auto_fetch_online_lyrics=auto_fetch_online_lyrics,
            profile=prof,
            progress_cb=progress_cb,
        )

    if progress_cb:
        progress_cb(68, f"Đang dựng lớp nền & hiệu ứng mẫu '{tmpl.display_name_vi}'...")

    style_cfg = text_style or TextStyleConfig()
    lyrics = copy.deepcopy(base_lyrics)
    if style_cfg.sync_offset_ms:
        lyrics.shift_all(style_cfg.sync_offset_ms / 1000.0)
    cover_img = Image.open(ingested.cover_image_path).convert("RGB")
    ctx = tmpl.prepare(
        width=width,
        height=height,
        cover_image=cover_img,
        lyrics=lyrics,
        spectrum=spectrum,
        theme=theme,
        text_style=style_cfg,
    )

    return PreparedRenderSession(
        ingested=ingested,
        lyrics=lyrics,
        spectrum=spectrum,
        template_id=template_id,
        theme_id=theme_id,
        text_style=style_cfg,
        width=width,
        height=height,
        fps=target_fps,
        profile=prof,
        template_ctx=ctx,
        base_lyrics=base_lyrics,
    )


def render_still_frame(session: PreparedRenderSession, time_sec: float) -> Image.Image:
    tmpl = get_template(session.template_id)
    frame_idx = max(0, min(session.spectrum.n_frames - 1, int(round(time_sec * session.fps))))
    return tmpl.render_frame(session.template_ctx, frame_idx, time_sec)


def _encode_session_with_encoder(
    session: PreparedRenderSession,
    output_mp4: Path,
    encoder: str,
    *,
    video_quality: str = "balanced",
    progress_cb: ProgressFn | None = None,
    cancel_event: threading.Event | None = None,
) -> None:
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError("Chưa cài đặt FFmpeg. Vui lòng mở Quản lý Tài nguyên để cài Core Base.")

    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmpl = get_template(session.template_id)
    total_frames = session.spectrum.n_frames
    dur_arg = ["-t", f"{session.spectrum.duration_sec:.3f}"]

    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{session.width}x{session.height}",
        "-r",
        str(session.fps),
        "-i",
        "pipe:0",
        *dur_arg,
        "-i",
        str(session.ingested.audio_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        *encoder_args(encoder, fast=(session.profile.tier == "cpu_saver"), video_quality=video_quality),
        "-c:a",
        "aac",
        "-b:a",
        "256k",
        "-movflags",
        "+faststart",
        "-shortest",
        str(output_mp4),
    ]

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        **subprocess_hidden_kwargs(),
    )

    workers = max(1, session.profile.render_workers)
    batch_size = max(4, workers * 2)
    t_start = time.perf_counter()

    def _make_frame_bytes(f_idx: int) -> bytes:
        img = tmpl.render_frame(session.template_ctx, f_idx, f_idx / session.fps)
        return img.tobytes()

    try:
        assert proc.stdin is not None
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for batch_start in range(0, total_frames, batch_size):
                if cancel_event and cancel_event.is_set():
                    proc.kill()
                    raise InterruptedError("Đã huỷ quá trình xuất video.")
                batch_indices = range(batch_start, min(total_frames, batch_start + batch_size))
                for raw_bytes in pool.map(_make_frame_bytes, batch_indices):
                    proc.stdin.write(raw_bytes)

                done = min(total_frames, batch_start + batch_size)
                elapsed = max(0.01, time.perf_counter() - t_start)
                cur_fps = done / elapsed
                pct = 70 + int((done / max(1, total_frames)) * 29)
                if progress_cb:
                    progress_cb(pct, f"Đang xuất MP4 ({encoder}): {done}/{total_frames} frames ({cur_fps:.1f} FPS)...")

        proc.stdin.close()
        stderr_bytes = proc.stderr.read() if proc.stderr else b""
        ret = proc.wait()
        if ret != 0:
            err_msg = stderr_bytes.decode("utf-8", errors="replace").strip()[-500:]
            raise RuntimeError(f"FFmpeg ({encoder}) thất bại (mã {ret}): {err_msg}")
    finally:
        if proc.poll() is None:
            proc.kill()


def render_session_to_mp4(
    session: PreparedRenderSession,
    output_mp4: str | Path,
    *,
    video_quality: str = "balanced",
    save_lyrics_json: bool = True,
    progress_cb: ProgressFn | None = None,
    cancel_event: threading.Event | None = None,
) -> Path:
    out_path = Path(output_mp4).resolve()
    if save_lyrics_json and not session.lyrics.is_instrumental:
        session.lyrics.save(out_path.with_suffix(".lyrics.json"))

    enc = session.profile.best_h264_encoder or preferred_encoder()
    try:
        _encode_session_with_encoder(
            session,
            out_path,
            enc,
            video_quality=video_quality,
            progress_cb=progress_cb,
            cancel_event=cancel_event,
        )
    except InterruptedError:
        raise
    except Exception:
        if enc != "libx264":
            if progress_cb:
                progress_cb(70, f"Encoder phần cứng {enc} bận, tự chuyển sang CPU libx264 an toàn...")
            _encode_session_with_encoder(
                session,
                out_path,
                "libx264",
                video_quality=video_quality,
                progress_cb=progress_cb,
                cancel_event=cancel_event,
            )
        else:
            raise

    if progress_cb:
        progress_cb(100, f"Hoàn tất xuất video: {out_path.name}")
    return out_path
