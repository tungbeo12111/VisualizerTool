"""5 Classic After Effects EDM / Trap / NCS / Monstercat Visualizer Templates (16:9)."""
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


def _make_circle_avatar(cover_img: Image.Image, diameter: int, border_rgb: tuple[int, int, int]) -> Image.Image:
    cw, ch = cover_img.size
    side = min(cw, ch)
    sq = cover_img.crop(((cw - side) // 2, (ch - side) // 2, (cw + side) // 2, (ch + side) // 2))
    sq = sq.resize((diameter, diameter), Image.Resampling.LANCZOS).convert("RGBA")
    out = Image.new("RGBA", (diameter, diameter), (0, 0, 0, 0))
    mask = Image.new("L", (diameter, diameter), 0)
    ImageDraw.Draw(mask).ellipse((0, 0, diameter - 1, diameter - 1), fill=255)
    out.paste(sq, (0, 0), mask)
    ImageDraw.Draw(out).ellipse((2, 2, diameter - 3, diameter - 3), outline=(*border_rgb, 235), width=max(3, diameter // 65))
    return out


class TrapNationRingTemplate(VisualizerTemplate):
    template_id = "trap_nation_ring"
    display_name_vi = "Trap Nation — Vòng Tròn Đa Lớp & Rung Bass (16:9)"
    aspect_ratio = "16:9"
    default_resolution = (1920, 1080)
    description_vi = "Logo tròn tâm phóng nảy theo cú kick, 3 lớp sóng tròn đồng tâm phát sáng + hạt bay xuyên tâm."

    def prepare(self, *, width: int, height: int, cover_image: Image.Image, lyrics: LyricsDocument, spectrum: AudioSpectrumData, theme: ThemePalette, text_style: TextStyleConfig | None = None) -> dict[str, Any]:
        bg = make_blurred_background(cover_image, width, height, darken=0.58).convert("RGBA")
        disc_d = int(height * 0.30)
        avatar = _make_circle_avatar(cover_image, disc_d, theme.accent_rgb)
        title_stamp, _ = make_glowing_title_stamp(
            width=int(width * 0.80), title=lyrics.title, artist=lyrics.artist,
            show_lyrics_label=False, theme=theme,
            title_size=max(24, int(height * 0.052)), artist_size=max(13, int(height * 0.022)),
            script_size=16, center_align=True,
        )
        return dict(width=width, height=height, bg=bg, avatar=avatar, disc_d=disc_d, title_stamp=title_stamp, lyrics=lyrics, spectrum=spectrum, theme=theme, text_style=text_style or TextStyleConfig())

    def render_frame(self, ctx: dict[str, Any], frame_idx: int, time_sec: float) -> Image.Image:
        w, h = ctx["width"], ctx["height"]
        spec: AudioSpectrumData = ctx["spectrum"]
        theme: ThemePalette = ctx["theme"]
        lyrics: LyricsDocument = ctx["lyrics"]
        fi = max(0, min(spec.n_frames - 1, frame_idx))
        bands = spec.bands[fi]
        bass = float(spec.bass_pulse[fi])

        canvas = ctx["bg"].copy()
        draw_bokeh_particles(canvas, time_sec * (1.2 + 0.4 * bass), bass, count=64)

        cx, cy = w // 2, int(h * (0.44 if not lyrics.is_instrumental else 0.52))
        eff_d = int(ctx["disc_d"] * (1.0 + 0.08 * bass))
        base_r = eff_d * 0.52

        half = bands[::2]
        mirrored = np.concatenate([half, half[::-1], half, half[::-1]])
        n_pts = len(mirrored)
        angles = np.linspace(0, math.tau, n_pts, endpoint=False)

        ring_ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        dr = ImageDraw.Draw(ring_ov)
        # 3 layered concentric filled polygons (classic Trap Nation look!)
        for layer_i, (mult, col, alpha) in enumerate(
            [
                (1.22, theme.wing_stops[3], 155),
                (0.95, theme.wing_stops[0], 190),
                (0.68, (255, 255, 255), 225),
            ]
        ):
            max_h = h * 0.14 * mult * (0.85 + 0.35 * bass)
            pts = [
                (cx + math.cos(a) * (base_r + float(v) * max_h), cy + math.sin(a) * (base_r + float(v) * max_h))
                for a, v in zip(angles, mirrored)
            ]
            dr.polygon(pts, fill=(*col, alpha))

        canvas.alpha_composite(ring_ov.filter(ImageFilter.GaussianBlur(radius=4)))
        canvas.alpha_composite(ring_ov)

        av = ctx["avatar"].resize((eff_d, eff_d), Image.Resampling.BILINEAR)
        canvas.alpha_composite(av, (cx - eff_d // 2, cy - eff_d // 2))
        canvas.alpha_composite(ctx["title_stamp"], ((w - int(w * 0.80)) // 2 - 24, int(h * 0.045)))

        if not lyrics.is_instrumental:
            blk, more = find_active_block(lyrics, time_sec)
            if blk is not None:
                lw = int(w * 0.80)
                render_styled_lyrics_block(
                    canvas, block=blk, has_more=more, time_sec=time_sec, bass_val=bass,
                    default_x_left=(w - lw) // 2, default_y_top=int(h * 0.73),
                    default_max_width=lw, base_preferred_font_size=max(16, int(h * 0.026)),
                    base_line_gap=max(22, int(h * 0.042)), default_center_align=True, style=ctx.get("text_style"),
                )
        return canvas.convert("RGB")


class NcsDottedCircleTemplate(VisualizerTemplate):
    template_id = "ncs_dotted_circle"
    display_name_vi = "NCS — Vòng Tròn Chấm Bi & Hạt Bay (16:9)"
    aspect_ratio = "16:9"
    default_resolution = (1920, 1080)
    description_vi = "Phong cách NoCopyrightSounds kinh điển: vòng sóng chấm tròn phát sáng + logo tâm & hạt bay ngang."

    def prepare(self, *, width: int, height: int, cover_image: Image.Image, lyrics: LyricsDocument, spectrum: AudioSpectrumData, theme: ThemePalette, text_style: TextStyleConfig | None = None) -> dict[str, Any]:
        bg = make_blurred_background(cover_image, width, height, darken=0.52).convert("RGBA")
        disc_d = int(height * 0.28)
        avatar = _make_circle_avatar(cover_image, disc_d, (255, 255, 255))
        title_stamp, _ = make_glowing_title_stamp(
            width=int(width * 0.80), title=lyrics.title, artist=lyrics.artist,
            show_lyrics_label=False, theme=theme,
            title_size=max(24, int(height * 0.050)), artist_size=max(13, int(height * 0.022)),
            script_size=16, center_align=True,
        )
        return dict(width=width, height=height, bg=bg, avatar=avatar, disc_d=disc_d, title_stamp=title_stamp, lyrics=lyrics, spectrum=spectrum, theme=theme, text_style=text_style or TextStyleConfig())

    def render_frame(self, ctx: dict[str, Any], frame_idx: int, time_sec: float) -> Image.Image:
        w, h = ctx["width"], ctx["height"]
        spec: AudioSpectrumData = ctx["spectrum"]
        theme: ThemePalette = ctx["theme"]
        lyrics: LyricsDocument = ctx["lyrics"]
        fi = max(0, min(spec.n_frames - 1, frame_idx))
        bands = spec.bands[fi]
        bass = float(spec.bass_pulse[fi])

        canvas = ctx["bg"].copy()
        draw_bokeh_particles(canvas, time_sec * 1.4, bass, count=72)

        cx, cy = w // 2, int(h * (0.44 if not lyrics.is_instrumental else 0.52))
        eff_d = int(ctx["disc_d"] * (1.0 + 0.045 * bass))
        base_r = eff_d * 0.56

        half = bands[::2]
        mirrored = np.concatenate([half, half[::-1]])
        n_dots = len(mirrored)
        lut = build_gradient_lut(theme.wing_stops, n_dots)

        ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        dr = ImageDraw.Draw(ov)
        max_bar = h * 0.13 * (1.0 + 0.12 * bass)
        dot_r = max(3, int(w / 320))

        for i in range(n_dots):
            ang = (i / n_dots) * math.tau + time_sec * 0.25
            val = float(mirrored[i])
            steps = max(2, int(1 + val * 8))
            col = (int(lut[i, 0]), int(lut[i, 1]), int(lut[i, 2]), 235)
            for s in range(steps):
                rr = base_r + (s / 8.0) * max_bar
                px = cx + math.cos(ang) * rr
                py = cy + math.sin(ang) * rr
                dr.ellipse((px - dot_r, py - dot_r, px + dot_r, py + dot_r), fill=col)

        canvas.alpha_composite(ov.filter(ImageFilter.GaussianBlur(radius=3)))
        canvas.alpha_composite(ov)
        av = ctx["avatar"].resize((eff_d, eff_d), Image.Resampling.BILINEAR)
        canvas.alpha_composite(av, (cx - eff_d // 2, cy - eff_d // 2))
        canvas.alpha_composite(ctx["title_stamp"], ((w - int(w * 0.80)) // 2 - 24, int(h * 0.045)))

        if not lyrics.is_instrumental:
            blk, more = find_active_block(lyrics, time_sec)
            if blk is not None:
                lw = int(w * 0.80)
                render_styled_lyrics_block(
                    canvas, block=blk, has_more=more, time_sec=time_sec, bass_val=bass,
                    default_x_left=(w - lw) // 2, default_y_top=int(h * 0.74),
                    default_max_width=lw, base_preferred_font_size=max(16, int(h * 0.026)),
                    base_line_gap=max(22, int(h * 0.042)), default_center_align=True, style=ctx.get("text_style"),
                )
        return canvas.convert("RGB")


class MonstercatBottomBarsTemplate(VisualizerTemplate):
    template_id = "monstercat_bottom_bars"
    display_name_vi = "Monstercat — Thanh Phổ Đáy & Bóng Gương (16:9)"
    aspect_ratio = "16:9"
    default_resolution = (1920, 1080)
    description_vi = "64 thanh phổ đứng chạy ngang sát đáy màn hình kèm phản chiếu bóng gương + thẻ ảnh & tiêu đề lớn."

    def prepare(self, *, width: int, height: int, cover_image: Image.Image, lyrics: LyricsDocument, spectrum: AudioSpectrumData, theme: ThemePalette, text_style: TextStyleConfig | None = None) -> dict[str, Any]:
        bg = make_blurred_background(cover_image, width, height, darken=0.46).convert("RGBA")
        card_sz = int(height * 0.24)
        card = make_square_album_card(cover_image, card_sz, title="", artist="", remix_tag="")
        pad = (card.size[0] - card_sz) // 2
        title_stamp, _ = make_glowing_title_stamp(
            width=int(width * 0.65), title=lyrics.title, artist=f"{lyrics.artist} {lyrics.remix_tag}".strip(),
            show_lyrics_label=False, theme=theme,
            title_size=max(26, int(height * 0.064)), artist_size=max(14, int(height * 0.026)),
            script_size=16, center_align=False,
        )
        return dict(width=width, height=height, bg=bg, card=card, card_sz=card_sz, pad=pad, title_stamp=title_stamp, lyrics=lyrics, spectrum=spectrum, theme=theme, text_style=text_style or TextStyleConfig())

    def render_frame(self, ctx: dict[str, Any], frame_idx: int, time_sec: float) -> Image.Image:
        w, h = ctx["width"], ctx["height"]
        spec: AudioSpectrumData = ctx["spectrum"]
        theme: ThemePalette = ctx["theme"]
        lyrics: LyricsDocument = ctx["lyrics"]
        fi = max(0, min(spec.n_frames - 1, frame_idx))
        bands = spec.bands[fi]
        bass = float(spec.bass_pulse[fi])

        canvas = ctx["bg"].copy()
        draw_bokeh_particles(canvas, time_sec, bass, count=42)

        margin_x = int(w * 0.06)
        usable_w = w - margin_x * 2
        base_y = int(h * 0.84)
        max_bar_h = int(h * 0.28 * (0.92 + 0.16 * bass))
        n_bars = 64
        vals = np.interp(np.linspace(0, len(bands) - 1, n_bars), np.arange(len(bands)), bands)
        lut = build_gradient_lut(theme.wing_stops, n_bars)

        ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        dr = ImageDraw.Draw(ov)
        step = usable_w / n_bars
        bw = max(4, int(step * 0.68))

        for i in range(n_bars):
            bh = max(6, int(vals[i] * max_bar_h))
            x0 = int(margin_x + i * step)
            col = (int(lut[i, 0]), int(lut[i, 1]), int(lut[i, 2]), 238)
            dr.rounded_rectangle((x0, base_y - bh, x0 + bw, base_y), radius=3, fill=col)
            # Subtle floor reflection
            ref_h = int(bh * 0.32)
            dr.rounded_rectangle((x0, base_y + 4, x0 + bw, base_y + 4 + ref_h), radius=2, fill=(col[0], col[1], col[2], 70))

        dr.line([(margin_x, base_y + 2), (w - margin_x, base_y + 2)], fill=(255, 255, 255, 130), width=2)
        canvas.alpha_composite(ov)

        # Monstercat-style left album card + headline above the bars
        card_top = int(h * 0.08)
        canvas.alpha_composite(ctx["card"], (margin_x - ctx["pad"], card_top - ctx["pad"]))
        canvas.alpha_composite(ctx["title_stamp"], (margin_x + ctx["card_sz"] + 28 - 24, card_top + 10 - 24))

        if not lyrics.is_instrumental:
            blk, more = find_active_block(lyrics, time_sec)
            if blk is not None:
                lw = int(w * 0.84)
                render_styled_lyrics_block(
                    canvas, block=blk, has_more=more, time_sec=time_sec, bass_val=bass,
                    default_x_left=(w - lw) // 2, default_y_top=int(h * 0.36),
                    default_max_width=lw, base_preferred_font_size=max(16, int(h * 0.028)),
                    base_line_gap=max(24, int(h * 0.046)), default_center_align=True, style=ctx.get("text_style"),
                )
        return canvas.convert("RGB")


class BassNationShockwaveTemplate(VisualizerTemplate):
    template_id = "bass_nation_shockwave"
    display_name_vi = "Bass Nation — Vòng Sóng Xung Kích (16:9)"
    aspect_ratio = "16:9"
    default_resolution = (1920, 1080)
    description_vi = "Các vòng xung kích lan tỏa từ tâm theo nhịp kick mạnh + sóng tròn răng cưa sắc bén."

    def prepare(self, *, width: int, height: int, cover_image: Image.Image, lyrics: LyricsDocument, spectrum: AudioSpectrumData, theme: ThemePalette, text_style: TextStyleConfig | None = None) -> dict[str, Any]:
        bg = make_blurred_background(cover_image, width, height, darken=0.60).convert("RGBA")
        disc_d = int(height * 0.28)
        avatar = _make_circle_avatar(cover_image, disc_d, theme.wing_stops[0])
        title_stamp, _ = make_glowing_title_stamp(
            width=int(width * 0.80), title=lyrics.title, artist=lyrics.artist,
            show_lyrics_label=False, theme=theme,
            title_size=max(24, int(height * 0.052)), artist_size=max(13, int(height * 0.022)),
            script_size=16, center_align=True,
        )
        return dict(width=width, height=height, bg=bg, avatar=avatar, disc_d=disc_d, title_stamp=title_stamp, lyrics=lyrics, spectrum=spectrum, theme=theme, text_style=text_style or TextStyleConfig())

    def render_frame(self, ctx: dict[str, Any], frame_idx: int, time_sec: float) -> Image.Image:
        w, h = ctx["width"], ctx["height"]
        spec: AudioSpectrumData = ctx["spectrum"]
        theme: ThemePalette = ctx["theme"]
        lyrics: LyricsDocument = ctx["lyrics"]
        fi = max(0, min(spec.n_frames - 1, frame_idx))
        bands = spec.bands[fi]
        bass = float(spec.bass_pulse[fi])

        canvas = ctx["bg"].copy()
        cx, cy = w // 2, int(h * (0.44 if not lyrics.is_instrumental else 0.52))
        eff_d = int(ctx["disc_d"] * (1.0 + 0.09 * bass))
        base_r = eff_d * 0.54

        ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        dr = ImageDraw.Draw(ov)

        # Expanding shockwave ripples driven by time & bass
        for r_idx in range(4):
            phase = (time_sec * 0.75 + r_idx * 0.25) % 1.0
            rad = base_r + phase * (h * 0.44)
            al = int((1.0 - phase) * (135 + 110 * bass))
            col = theme.wing_stops[r_idx % len(theme.wing_stops)]
            dr.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), outline=(*col, al), width=max(2, int(5 * (1 - phase))))

        # Sharp sawtooth radial spikes
        half = bands[::2]
        mirrored = np.concatenate([half, half[::-1]])
        n_sp = len(mirrored)
        lut = build_gradient_lut(theme.wing_stops, n_sp)
        for i in range(n_sp):
            a = (i / n_sp) * math.tau
            a_next = ((i + 0.5) / n_sp) * math.tau
            length = max(10.0, float(mirrored[i]) * h * 0.16 * (0.9 + 0.3 * bass))
            p0 = (cx + math.cos(a) * base_r, cy + math.sin(a) * base_r)
            p1 = (cx + math.cos(a_next) * (base_r + length), cy + math.sin(a_next) * (base_r + length))
            p2 = (cx + math.cos((i + 1) / n_sp * math.tau) * base_r, cy + math.sin((i + 1) / n_sp * math.tau) * base_r)
            col = (int(lut[i, 0]), int(lut[i, 1]), int(lut[i, 2]), 230)
            dr.polygon([p0, p1, p2], fill=col)

        canvas.alpha_composite(ov.filter(ImageFilter.GaussianBlur(radius=3)))
        canvas.alpha_composite(ov)
        av = ctx["avatar"].resize((eff_d, eff_d), Image.Resampling.BILINEAR)
        canvas.alpha_composite(av, (cx - eff_d // 2, cy - eff_d // 2))
        canvas.alpha_composite(ctx["title_stamp"], ((w - int(w * 0.80)) // 2 - 24, int(h * 0.045)))

        if not lyrics.is_instrumental:
            blk, more = find_active_block(lyrics, time_sec)
            if blk is not None:
                lw = int(w * 0.80)
                render_styled_lyrics_block(
                    canvas, block=blk, has_more=more, time_sec=time_sec, bass_val=bass,
                    default_x_left=(w - lw) // 2, default_y_top=int(h * 0.74),
                    default_max_width=lw, base_preferred_font_size=max(16, int(h * 0.026)),
                    base_line_gap=max(22, int(h * 0.042)), default_center_align=True, style=ctx.get("text_style"),
                )
        return canvas.convert("RGB")


class ElectroHouseDualMirrorTemplate(VisualizerTemplate):
    template_id = "electro_house_dual_mirror"
    display_name_vi = "Electro House — Sóng Ngang Đối Xứng Trên Dưới (16:9)"
    aspect_ratio = "16:9"
    default_resolution = (1920, 1080)
    description_vi = "Dải thanh phổ dày chạy ngang trục giữa màn hình bung đối xứng trên-dưới kèm vệt laser phát sáng."

    def prepare(self, *, width: int, height: int, cover_image: Image.Image, lyrics: LyricsDocument, spectrum: AudioSpectrumData, theme: ThemePalette, text_style: TextStyleConfig | None = None) -> dict[str, Any]:
        bg = make_blurred_background(cover_image, width, height, darken=0.50).convert("RGBA")
        title_stamp, _ = make_glowing_title_stamp(
            width=int(width * 0.84), title=lyrics.title, artist=f"{lyrics.artist} • {lyrics.remix_tag}".strip(" •"),
            show_lyrics_label=False, theme=theme,
            title_size=max(28, int(height * 0.064)), artist_size=max(14, int(height * 0.024)),
            script_size=16, center_align=True,
        )
        return dict(width=width, height=height, bg=bg, title_stamp=title_stamp, lyrics=lyrics, spectrum=spectrum, theme=theme, text_style=text_style or TextStyleConfig())

    def render_frame(self, ctx: dict[str, Any], frame_idx: int, time_sec: float) -> Image.Image:
        w, h = ctx["width"], ctx["height"]
        spec: AudioSpectrumData = ctx["spectrum"]
        theme: ThemePalette = ctx["theme"]
        lyrics: LyricsDocument = ctx["lyrics"]
        fi = max(0, min(spec.n_frames - 1, frame_idx))
        bands = spec.bands[fi]
        bass = float(spec.bass_pulse[fi])

        canvas = ctx["bg"].copy()
        draw_bokeh_particles(canvas, time_sec, bass, count=52)

        mid_y = int(h * (0.47 if not lyrics.is_instrumental else 0.54))
        margin_x = int(w * 0.07)
        usable_w = w - margin_x * 2
        n_bars = 72
        # Center-out symmetry so bass peaks in the middle and highs taper to the edges
        half = bands[:36]
        sym = np.concatenate([half[::-1], half])
        lut = build_gradient_lut(theme.wing_stops, n_bars)
        max_h = int(h * 0.17 * (0.9 + 0.25 * bass))

        ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        dr = ImageDraw.Draw(ov)
        step = usable_w / n_bars
        bw = max(3, int(step * 0.66))

        for i in range(n_bars):
            bh = max(4, int(sym[i] * max_h))
            x0 = int(margin_x + i * step)
            col = (int(lut[i, 0]), int(lut[i, 1]), int(lut[i, 2]), 235)
            dr.rounded_rectangle((x0, mid_y - bh, x0 + bw, mid_y + bh), radius=3, fill=col)

        # Glowing horizontal center laser line
        dr.line([(margin_x - 16, mid_y), (w - margin_x + 16, mid_y)], fill=(255, 255, 255, 240), width=3)
        canvas.alpha_composite(ov.filter(ImageFilter.GaussianBlur(radius=4)))
        canvas.alpha_composite(ov)
        canvas.alpha_composite(ctx["title_stamp"], ((w - int(w * 0.84)) // 2 - 24, int(h * 0.06) - 16))

        if not lyrics.is_instrumental:
            blk, more = find_active_block(lyrics, time_sec)
            if blk is not None:
                lw = int(w * 0.84)
                render_styled_lyrics_block(
                    canvas, block=blk, has_more=more, time_sec=time_sec, bass_val=bass,
                    default_x_left=(w - lw) // 2, default_y_top=int(h * 0.70),
                    default_max_width=lw, base_preferred_font_size=max(16, int(h * 0.027)),
                    base_line_gap=max(22, int(h * 0.043)), default_center_align=True, style=ctx.get("text_style"),
                )
        return canvas.convert("RGB")
