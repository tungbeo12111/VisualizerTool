"""Automated verification for all 20 registered visualizer templates."""
from __future__ import annotations

import math
import warnings

import numpy as np
from PIL import Image, ImageDraw
import pytest

from app.audio.spectrum_analyzer import AudioSpectrumData
from app.core.lyrics_schema import (
    LyricLine,
    LyricsDocument,
    group_lines_into_blocks,
    synthesize_even_word_timings,
)
from app.templates.registry import get_theme, list_templates
from app.templates.text_effects import TextStyleConfig


def _make_mock_cover() -> Image.Image:
    img = Image.new("RGB", (600, 600), (24, 16, 48))
    dr = ImageDraw.Draw(img)
    for r in range(260, 20, -20):
        col = (int(255 - r * 0.7), int(90 + r * 0.4), int(180 + r * 0.25))
        dr.ellipse((300 - r, 300 - r, 300 + r, 300 + r), fill=col)
    return img


def _make_mock_spectrum(fps: int = 30, duration_sec: float = 12.0, n_bands: int = 72) -> AudioSpectrumData:
    n_frames = int(fps * duration_sec)
    t = np.linspace(0.0, duration_sec, n_frames, dtype=np.float32)
    freqs = np.linspace(0.0, 1.0, n_bands, dtype=np.float32)
    bands = np.zeros((n_frames, n_bands), dtype=np.float32)
    for fi in range(n_frames):
        beat = 0.5 + 0.5 * math.sin(t[fi] * 6.0)
        bands[fi] = np.clip(
            0.28
            + 0.48 * beat * np.exp(-freqs * 1.4)
            + 0.22 * np.sin(freqs * 12.0 + t[fi] * 4.0) ** 2,
            0.05,
            1.0,
        )
    bass_pulse = np.clip(0.35 + 0.65 * np.sin(t * 6.0) ** 2, 0.0, 1.0).astype(np.float32)
    return AudioSpectrumData(
        fps=fps,
        duration_sec=duration_sec,
        n_frames=n_frames,
        n_bands=n_bands,
        bands=bands,
        bass_pulse=bass_pulse,
    )


def _make_mock_lyrics(*, instrumental: bool = False) -> LyricsDocument:
    if instrumental:
        return LyricsDocument(
            title="SUPER CAR",
            artist="HẢI ĐĂNG DOO",
            remix_tag="VANXI REMIX",
            duration_sec=12.0,
            is_instrumental=True,
        )
    raw = [
        ("KHI CƠN MƯA KÉO ĐẾN, ANH KHÔNG CÒN NƠI ĐÂY", 1.0, 4.0),
        ("CHỈ CÓ MỖI ĐÔI VAI GẦY, LOAY HOAY VỚI GIÓ BAY", 4.0, 7.0),
        ("NHÌN ĐỨNG ANH VẪN ĐỨNG NƠI ĐÂY, CHỜ EM QUAY VỀ", 7.0, 10.0),
    ]
    lines = [
        LyricLine(
            text=txt,
            start_sec=s,
            end_sec=e,
            words=synthesize_even_word_timings(txt, s, e),
        )
        for txt, s, e in raw
    ]
    return LyricsDocument(
        title="SUPER CAR",
        artist="HẢI ĐĂNG DOO",
        remix_tag="VANXI REMIX",
        duration_sec=12.0,
        blocks=group_lines_into_blocks(lines, lines_per_block=4),
        is_instrumental=False,
    )


def test_registry_has_20_templates():
    templates = list_templates()
    assert len(templates) == 20
    ids = [t.template_id for t in templates]
    assert len(set(ids)) == 20
    n_16_9 = sum(1 for t in templates if t.aspect_ratio == "16:9")
    n_9_16 = sum(1 for t in templates if t.aspect_ratio == "9:16")
    assert n_16_9 == 17
    assert n_9_16 == 3


@pytest.mark.parametrize("tmpl", list_templates(), ids=lambda t: t.template_id)
def test_each_template_renders_karaoke_and_instrumental_cleanly(tmpl):
    cover = _make_mock_cover()
    spec = _make_mock_spectrum()
    theme = get_theme("sunset_rainbow")
    w, h = (540, 960) if tmpl.aspect_ratio == "9:16" else (960, 540)
    style = TextStyleConfig(effect_id="neon_word_pop", font_scale=1.05)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # Karaoke mode
        ctx = tmpl.prepare(
            width=w,
            height=h,
            cover_image=cover,
            lyrics=_make_mock_lyrics(instrumental=False),
            spectrum=spec,
            theme=theme,
            text_style=style,
        )
        img = tmpl.render_frame(ctx, frame_idx=75, time_sec=2.5)
        assert isinstance(img, Image.Image)
        assert img.mode == "RGB"
        assert img.size == (w, h)

        # Instrumental mode
        ctx_inst = tmpl.prepare(
            width=w,
            height=h,
            cover_image=cover,
            lyrics=_make_mock_lyrics(instrumental=True),
            spectrum=spec,
            theme=theme,
            text_style=style,
        )
        img_inst = tmpl.render_frame(ctx_inst, frame_idx=120, time_sec=4.0)
        assert isinstance(img_inst, Image.Image)
        assert img_inst.mode == "RGB"
        assert img_inst.size == (w, h)
