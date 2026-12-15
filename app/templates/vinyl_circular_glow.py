"""Template 3: Spinning Vinyl & 360 Circular Neon Spectrum (16:9)."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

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
)
from app.templates.text_effects import TextStyleConfig, render_styled_lyrics_block


def _make_vinyl_disc(cover_img: Image.Image, diameter: int) -> Image.Image:
    cw, ch = cover_img.size
    side = min(cw, ch)
    sq = cover_img.crop(((cw - side) // 2, (ch - side) // 2, (cw + side) // 2, (ch + side) // 2))
    sq = sq.resize((diameter, diameter), Image.Resampling.LANCZOS).convert("RGBA")

    disc = Image.new("RGBA", (diameter, diameter), (0, 0, 0, 0))
    mask = Image.new("L", (diameter, diameter), 0)
    ImageDraw.Draw(mask).ellipse((0, 0, diameter - 1, diameter - 1), fill=255)
    disc.paste(sq, (0, 0), mask)

    draw = ImageDraw.Draw(disc)
    # Outer dark vinyl rim + grooves + center spindle hole
    rim_w = max(12, int(diameter * 0.11))
    draw.ellipse((2, 2, diameter - 3, diameter - 3), outline=(16, 18, 24, 235), width=rim_w)
    for r_off in (0.94, 0.89, 0.84):
        rad = int(diameter * 0.5 * r_off)
        c = diameter // 2
        draw.ellipse((c - rad, c - rad, c + rad, c + rad), outline=(255, 255, 255, 38), width=1)
    hole = max(8, int(diameter * 0.045))
    c = diameter // 2
    draw.ellipse((c - hole * 2, c - hole * 2, c + hole * 2, c + hole * 2), fill=(20, 22, 28, 235))
    draw.ellipse((c - hole, c - hole, c + hole, c + hole), fill=(240, 244, 255, 245))
    return disc


class VinylCircularGlowTemplate(VisualizerTemplate):
    template_id = "vinyl_circular_glow"
    display_name_vi = "Đĩa Than Xoay & Sóng Tròn 360° (16:9)"
    aspect_ratio = "16:9"
    default_resolution = (1920, 1080)
    description_vi = (
        "Đĩa than xoay mượt ở tâm màn hình bao quanh bởi vòng sóng tần số 360° phát sáng, "
        "rất hợp cho cả bản nhạc Remix, Lofi/Chill không lời lẫn có lời Karaoke bên dưới."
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
        disc_d = int(height * (0.33 if not lyrics.is_instrumental else 0.42))
        disc = _make_vinyl_disc(cover_image, disc_d)

        header_w = int(width * 0.80)
        title_stamp, _ = make_glowing_title_stamp(
            width=header_w,
            title=lyrics.title,
            artist=f"{lyrics.artist} • {lyrics.remix_tag}".strip(" •"),
            show_lyrics_label=False,
            theme=theme,
            title_size=max(26, int(height * 0.056)),
            artist_size=max(13, int(height * 0.022)),
            script_size=16,
            center_align=True,
        )
        return {
            "width": width,
            "height": height,
            "bg": bg,
            "disc": disc,
            "disc_d": disc_d,
            "header_w": header_w,
            "title_stamp": title_stamp,
            "lyrics": lyrics,
            "spectrum": spectrum,
            "theme": theme,
            "text_style": text_style or TextStyleConfig(),
        }

    def render_frame(
        self,
        ctx: dict[str, Any],
        frame_idx: int,
        time_sec: float,
    ) -> Image.Image:
        w, h = ctx["width"], ctx["height"]
        lyrics: LyricsDocument = ctx["lyrics"]
        spec: AudioSpectrumData = ctx["spectrum"]
        theme: ThemePalette = ctx["theme"]

        f_clamped = max(0, min(spec.n_frames - 1, frame_idx))
        bands = spec.bands[f_clamped]
        bass = float(spec.bass_pulse[f_clamped])

        canvas = ctx["bg"].copy()
        draw_bokeh_particles(canvas, time_sec, bass, count=54)

        hx = (w - ctx["header_w"]) // 2
        canvas.alpha_composite(ctx["title_stamp"], (hx - 24, int(h * 0.03) - 16))

        cx = w // 2
        cy = int(h * (0.465 if not lyrics.is_instrumental else 0.55))
        disc_d = ctx["disc_d"]
        base_r = disc_d * 0.52 * (1.0 + 0.03 * bass)

        # Mirror 36 bands 4-way into 144 radial spokes so Left (9h) and Right (3h) flare symmetrically
        half = bands[::2]
        mirrored = np.concatenate([half, half[::-1], half, half[::-1]])
        n_spokes = len(mirrored)
        lut = build_gradient_lut(theme.wing_stops, n_spokes)
        max_bar = h * 0.105 * (1.0 + 0.10 * bass)

        ring_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        r_draw = ImageDraw.Draw(ring_layer)
        contour_pts: list[tuple[float, float]] = []
        bar_w = max(2, int(w / 480))

        for i in range(n_spokes):
            angle = (i / n_spokes) * math.tau
            cos_a, sin_a = math.cos(angle), math.sin(angle)
            length = max(8.0, float(mirrored[i]) * max_bar)
            x0 = cx + cos_a * base_r
            y0 = cy + sin_a * base_r
            x1 = cx + cos_a * (base_r + length)
            y1 = cy + sin_a * (base_r + length)
            col = (int(lut[i, 0]), int(lut[i, 1]), int(lut[i, 2]), 228)
            r_draw.line([(x0, y0), (x1, y1)], fill=col, width=bar_w)
            contour_pts.append((cx + cos_a * (base_r + length + 4.0), cy + sin_a * (base_r + length + 4.0)))

        if contour_pts:
            r_draw.line([*contour_pts, contour_pts[0]], fill=(255, 255, 255, 210), width=max(2, bar_w - 1), joint="curve")

        canvas.alpha_composite(ring_layer)

        # Rotate vinyl smoothly
        rotated = ctx["disc"].rotate(-(time_sec * 48.0) % 360.0, resample=Image.Resampling.BICUBIC)
        canvas.alpha_composite(rotated, (cx - disc_d // 2, cy - disc_d // 2))

        if not lyrics.is_instrumental:
            active_blk, has_more = find_active_block(lyrics, time_sec)
            if active_blk is not None:
                lyrics_w = int(w * 0.78)
                render_styled_lyrics_block(
                    canvas,
                    block=active_blk,
                    has_more=has_more,
                    time_sec=time_sec,
                    bass_val=bass,
                    default_x_left=(w - lyrics_w) // 2,
                    default_y_top=int(h * 0.745),
                    default_max_width=lyrics_w,
                    base_preferred_font_size=max(15, int(h * 0.025)),
                    base_line_gap=max(22, int(h * 0.040)),
                    default_center_align=True,
                    style=ctx.get("text_style"),
                )

        return canvas.convert("RGB")
