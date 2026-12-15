"""Integration tests for zero-config audio ingestion, 3 templates, auto-fit text, and MP4 output."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess

import numpy as np
import soundfile as sf

from app.render_pipeline import prepare_session, render_session_to_mp4, render_still_frame
from app.runtime_paths import find_ffprobe, subprocess_text_kwargs
from app.services.resource_installer import install_resource
from app.templates.base_template import fit_font_for_width, measure_text_width


def _make_synthetic_edm_wav(dest: Path, duration_sec: float = 8.0, sr: int = 22050) -> Path:
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    # Four-on-the-floor 128 BPM kick + synth melody
    beat_phase = (t * (128.0 / 60.0)) % 1.0
    kick_env = np.exp(-beat_phase * 9.0)
    kick = np.sin(2 * np.pi * (55.0 + 70.0 * kick_env) * t) * kick_env * 0.65
    chord = (
        0.22 * np.sin(2 * np.pi * 220.0 * t)
        + 0.18 * np.sin(2 * np.pi * 277.18 * t)
        + 0.15 * np.sin(2 * np.pi * 329.63 * t)
        + 0.08 * np.sin(2 * np.pi * 1320.0 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 4.0 * t))
    )
    audio = np.clip(kick + chord, -0.95, 0.95)
    stereo = np.stack([audio, audio], axis=1)
    sf.write(str(dest), stereo, sr)
    return dest


def test_long_vietnamese_and_english_autofit_never_overflows() -> None:
    install_resource("core:fonts-art")
    long_line = "ĐỪNG LÀM TRÁI TIM ANH ĐAU KHI MÀN ĐÊM BUÔNG XUỐNG TRÊN CON ĐƯỜNG DÀI VÔ TẬN"
    max_w = 520
    fnt = fit_font_for_width(long_line, role="body", max_width=max_w, preferred_size=34, min_size=12)
    measured = measure_text_width(long_line, fnt)
    assert measured <= max_w


def test_zero_config_all_three_templates_and_mp4_encode(tmp_path: Path) -> None:
    install_resource("core:fonts-art")
    wav_file = _make_synthetic_edm_wav(tmp_path / "SUPER CAR - SƠN TÙNG M-TP (VANXI REMIX).wav", duration_sec=6.0)

    lrc_lyrics = "\n".join(
        [
            "[00:02.20] NO SPLITTIN' BILLS, THE BOYS ARE HERE TO PLAY ALL NIGHT LONG",
            "[00:03.20] THE NIGHT'S LONG, SO WE LET THE TIME DECAY",
            "[00:04.10] WHEN THE STACKS ARE HIGH, NO ONE'S FAR AWAY",
            "[00:05.00] ĐỪNG LÀM TRÁI TIM ANH ĐAU TRÊN CHuyến XE ĐÊM",
        ]
    )

    for tmpl_id in ("supercar_dual_wing", "tiktok_vertical_pulse", "vinyl_circular_glow"):
        res = "360x640" if "vertical" in tmpl_id else "640x360"
        session = prepare_session(
            wav_file,
            template_id=tmpl_id,
            theme_id="sunset_rainbow",
            custom_lyrics_text=lrc_lyrics,
            fps=15,
            resolution=res,
        )
        intro_img = render_still_frame(session, 0.8)
        vocal_img = render_still_frame(session, 3.5)
        assert intro_img.size == (session.width, session.height)
        assert vocal_img.size == (session.width, session.height)

        if tmpl_id == "supercar_dual_wing":
            out_mp4 = tmp_path / "out_supercar.mp4"
            render_session_to_mp4(session, out_mp4)
            assert out_mp4.is_file() and out_mp4.stat().st_size > 10_000
            assert out_mp4.with_suffix(".lyrics.json").is_file()

            ffprobe = find_ffprobe()
            proc = subprocess.run(
                [ffprobe, "-v", "error", "-show_streams", "-of", "json", str(out_mp4)],
                capture_output=True,
                **subprocess_text_kwargs(),
            )
            assert proc.returncode == 0
            streams = json.loads(proc.stdout)["streams"]
            codec_types = {s["codec_type"] for s in streams}
            assert "video" in codec_types and "audio" in codec_types
