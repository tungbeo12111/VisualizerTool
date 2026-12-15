"""2 Additional 9:16 Vertical Templates for TikTok, Reels & YouTube Shorts."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from app.audio.spectrum_analyzer import AudioSpectrumData
from app.core.lyrics_schema import LyricsDocument
from app.templates.base_template import (
    ThemePalette,
    VisualizerTemplate,
    build_gradient_lut,
    draw_bokeh_particles,
    find_active_block,
    make_blurred_background,
    make_glowing_title_stamp,
    make_square_album_card,
)
from app.templates.text_effects import TextStyleConfig, render_styled_lyrics_block
from app.templates.vinyl_circular_glow import _make_vinyl_disc


class TikTokVinylVerticalTemplate(VisualizerTemplate):
    template_id = "tiktok_vinyl_vertical"
    display_name_vi = "TikTok Đĩa Than Xoay & Sóng Tròn 360° (9:16)"
    aspect_ratio = "9:16"
    default_resolution = (1080, 1920)
    description_vi = (
        "Bố cục dọc 9:16 với đĩa than xoay mượt ở nửa trên, vòng sóng tròn 360° đối xứng 4 chiều "
        "và lời Karaoke cỡ lớn rõ nét ở nửa dưới."
    )

    def prepare(
        self,
        *,
        width: int,
        height: int,
        cover_image: Image.Image,
        lyrics: LyricsDocument,
        spectrum: AudioSpectrumData,
        theme: ThemePalette,
        text_style: TextStyleConfig | None = None,
    ) -> dict[str, Any]:
        bg = make_blurred_background(cover_image, width, height, darken=0.52).convert("RGBA")
        disc_d = int(width * 0.40)
        disc_img = _make_vinyl_disc(cover_image, disc_d)
        safe_w = int(width * 0.86)
        title_stamp, _ = make_glowing_title_stamp(
            width=safe_w,
            title=lyrics.title,
            artist=lyrics.artist,
            show_lyrics_label=False,
            theme=theme,
            title_size=max(28, int(width * 0.072)),
            artist_size=max(15, int(width * 0.031)),
            script_size=18,
            center_align=True,
        )
        return dict(
            width=width,
            height=height,
            bg=bg,
            disc_img=disc_img,
            disc_d=disc_d,
            safe_w=safe_w,
            title_stamp=title_stamp,
            lyrics=lyrics,
            spectrum=spectrum,
            theme=theme,
            text_style=text_style or TextStyleConfig(),
        )

    def render_frame(self, ctx: dict[str, Any], frame_idx: int, time_sec: float) -> Image.Image:
        w, h = ctx["width"], ctx["height"]
        spec: AudioSpectrumData = ctx["spectrum"]
        theme: ThemePalette = ctx["theme"]
        lyrics: LyricsDocument = ctx["lyrics"]
        fi = max(0, min(spec.n_frames - 1, frame_idx))
        bands = spec.bands[fi]
        bass = float(spec.bass_pulse[fi])

        canvas = ctx["bg"].copy()
        draw_bokeh_particles(canvas, time_sec * 0.85, bass, count=48)

        safe_x = (w - ctx["safe_w"]) // 2
        canvas.alpha_composite(ctx["title_stamp"], (safe_x - 24, int(h * 0.07)))

        cx = w // 2
        cy = int(h * (0.42 if not lyrics.is_instrumental else 0.50))
        disc_d = ctx["disc_d"]
        base_r = disc_d * 0.53
        max_len = w * 0.16 * (1.0 + 0.14 * bass)

        half = bands[::2]
        mirrored = np.concatenate([half, half[::-1], half, half[::-1]])
        n_bars = len(mirrored)
        lut = build_gradient_lut(theme.wing_stops, n_bars)

        ring_ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        dr = ImageDraw.Draw(ring_ov)
        tips: list[tuple[float, float]] = []
        for i in range(n_bars):
            ang = (i / n_bars) * math.tau - math.pi / 2
            amp = (float(mirrored[i]) ** 0.82) * max_len
            x0, y0 = cx + math.cos(ang) * base_r, cy + math.sin(ang) * base_r
            x1, y1 = cx + math.cos(ang) * (base_r + 5 + amp), cy + math.sin(ang) * (base_r + 5 + amp)
            col = tuple(int(c) for c in lut[i])
            dr.line((x0, y0, x1, y1), fill=(*col, 235), width=max(2, w // 240))
            tips.append((x1, y1))
        if len(tips) >= 3:
            dr.line(tips + [tips[0]], fill=(255, 255, 255, 220), width=max(2, w // 380))

        glow = ring_ov.filter(ImageFilter.GaussianBlur(radius=max(4, w // 180)))
        canvas.alpha_composite(glow, (0, 0))
        canvas.alpha_composite(ring_ov, (0, 0))

        rotated = ctx["disc_img"].rotate(-(time_sec * 30.0) % 360.0, resample=Image.Resampling.BILINEAR)
        canvas.alpha_composite(rotated, (cx - disc_d // 2, cy - disc_d // 2))

        if not lyrics.is_instrumental:
            blk, more = find_active_block(lyrics, time_sec)
            if blk is not None:
                render_styled_lyrics_block(
                    canvas,
                    block=blk,
                    has_more=more,
                    time_sec=time_sec,
                    bass_val=bass,
                    default_x_left=safe_x,
                    default_y_top=int(h * 0.65),
                    default_max_width=ctx["safe_w"],
                    base_preferred_font_size=max(22, int(w * 0.046)),
                    base_line_gap=max(32, int(h * 0.038)),
                    default_center_align=True,
                    style=ctx.get("text_style"),
                )
        return canvas.convert("RGB")


class TikTokBottomBarsVerticalTemplate(VisualizerTemplate):
    template_id = "tiktok_bottom_bars_vertical"
    display_name_vi = "TikTok Cột Sóng Đáy Neon & Thẻ Ảnh Lớn (9:16)"
    aspect_ratio = "9:16"
    default_resolution = (1080, 1920)
    description_vi = (
        "Khung dọc 9:16 hiện đại với thẻ ảnh bìa bo tròn cỡ lớn ở trên, "
        "lời Karaoke nổi bật ở giữa và dải cột sóng neon phản chiếu dọc đáy màn hình."
    )

    def prepare(
        self,
        *,
        width: int,
        height: int,
        cover_image: Image.Image,
        lyrics: LyricsDocument,
        spectrum: AudioSpectrumData,
        theme: ThemePalette,
        text_style: TextStyleConfig | None = None,
    ) -> dict[str, Any]:
        bg = make_blurred_background(cover_image, width, height, darken=0.50).convert("RGBA")
        card_size = int(width * 0.64)
        card_stamp = make_square_album_card(
            cover_image,
            card_size,
            title=lyrics.title,
            artist=lyrics.artist,
            remix_tag=lyrics.remix_tag,
            credit_tag=lyrics.credit_tag,
        )
        card_pad = (card_stamp.width - card_size) // 2
        safe_w = int(width * 0.86)
        title_stamp, _ = make_glowing_title_stamp(
            width=safe_w,
            title=lyrics.title,
            artist=lyrics.artist,
            show_lyrics_label=False,
            theme=theme,
            title_size=max(28, int(width * 0.072)),
            artist_size=max(15, int(width * 0.031)),
            script_size=18,
            center_align=True,
        )
        return dict(
            width=width,
            height=height,
            bg=bg,
            card_stamp=card_stamp,
            card_size=card_size,
            card_pad=card_pad,
            safe_w=safe_w,
            title_stamp=title_stamp,
            lyrics=lyrics,
            spectrum=spectrum,
            theme=theme,
            text_style=text_style or TextStyleConfig(),
        )

    def render_frame(self, ctx: dict[str, Any], frame_idx: int, time_sec: float) -> Image.Image:
        w, h = ctx["width"], ctx["height"]
        spec: AudioSpectrumData = ctx["spectrum"]
        theme: ThemePalette = ctx["theme"]
        lyrics: LyricsDocument = ctx["lyrics"]
        fi = max(0, min(spec.n_frames - 1, frame_idx))
        bands = spec.bands[fi]
        bass = float(spec.bass_pulse[fi])

        canvas = ctx["bg"].copy()
        draw_bokeh_particles(canvas, time_sec * 0.9, bass, count=48)

        safe_x = (w - ctx["safe_w"]) // 2
        canvas.alpha_composite(ctx["title_stamp"], (safe_x - 24, int(h * 0.085)))

        card_size = ctx["card_size"]
        card_pad = ctx["card_pad"]
        card_left = (w - card_size) // 2
        card_top = int(h * (0.21 if not lyrics.is_instrumental else 0.30))
        canvas.alpha_composite(ctx["card_stamp"], (card_left - card_pad, card_top - card_pad))

        # Bottom neon bars + soft reflection
        n_bars = 40
        span_w = int(w * 0.88)
        start_x = (w - span_w) // 2
        step = span_w / n_bars
        bar_w = max(4, int(step * 0.62))
        base_y = int(h * 0.91)
        max_bar_h = int(h * 0.14 * (1.0 + 0.14 * bass))
        lut = build_gradient_lut(theme.wing_stops, n_bars)

        bar_ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        bd = ImageDraw.Draw(bar_ov)
        mirrored = np.concatenate([bands[: n_bars // 2][::-1], bands[: n_bars // 2]])
        for i in range(n_bars):
            val = float(mirrored[i])
            env = max(0.0, math.sin((i + 0.5) / n_bars * math.pi)) ** 0.35
            bh = max(5, int((val ** 0.85) * env * max_bar_h))
            bx = int(start_x + i * step)
            col = tuple(int(c) for c in lut[i])
            bd.rounded_rectangle((bx, base_y - bh, bx + bar_w, base_y), radius=max(2, bar_w // 3), fill=(*col, 240))
            bd.rectangle((bx, base_y + 3, bx + bar_w, base_y + max(3, int(bh * 0.30))), fill=(*col, 65))

        glow = bar_ov.filter(ImageFilter.GaussianBlur(radius=max(4, w // 200)))
        canvas.alpha_composite(glow, (0, 0))
        canvas.alpha_composite(bar_ov, (0, 0))

        if not lyrics.is_instrumental:
            blk, more = find_active_block(lyrics, time_sec)
            if blk is not None:
                render_styled_lyrics_block(
                    canvas,
                    block=blk,
                    has_more=more,
                    time_sec=time_sec,
                    bass_val=bass,
                    default_x_left=safe_x,
                    default_y_top=int(h * 0.60),
                    default_max_width=ctx["safe_w"],
                    base_preferred_font_size=max(22, int(w * 0.046)),
                    base_line_gap=max(32, int(h * 0.038)),
                    default_center_align=True,
                    style=ctx.get("text_style"),
                )
        return canvas.convert("RGB")
