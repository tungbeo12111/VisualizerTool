"""5 Trapcode Suite Inspired Visualizer Templates (Sound Keys, Form, Shine, Starglow, Particular)."""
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


class TrapcodeSoundkeysBlocksTemplate(VisualizerTemplate):
    template_id = "trapcode_soundkeys_blocks"
    display_name_vi = "Trapcode Sound Keys — Cột LED Equalizer & Đỉnh Rơi (16:9)"
    aspect_ratio = "16:9"
    default_resolution = (1920, 1080)
    description_vi = "Bàn trộn DJ Equalizer chia ô LED rời rạc phát sáng kèm vạch giữ đỉnh (peak-hold cap)."

    def prepare(self, *, width: int, height: int, cover_image: Image.Image, lyrics: LyricsDocument, spectrum: AudioSpectrumData, theme: ThemePalette, text_style: TextStyleConfig | None = None) -> dict[str, Any]:
        bg = make_blurred_background(cover_image, width, height, darken=0.58).convert("RGBA")
        title_stamp, _ = make_glowing_title_stamp(
            width=int(width * 0.84), title=lyrics.title, artist=f"{lyrics.artist} • {lyrics.remix_tag}".strip(" •"),
            show_lyrics_label=False, theme=theme,
            title_size=max(28, int(height * 0.062)), artist_size=max(14, int(height * 0.024)),
            script_size=16, center_align=True,
        )
        # Precompute decaying peak-hold envelope per band
        peaks = np.zeros_like(spectrum.bands)
        cur = np.zeros(spectrum.n_bands, dtype=np.float32)
        for f in range(spectrum.n_frames):
            cur = np.maximum(spectrum.bands[f], cur - 0.018)
            peaks[f] = cur
        return dict(width=width, height=height, bg=bg, peaks=peaks, title_stamp=title_stamp, lyrics=lyrics, spectrum=spectrum, theme=theme, text_style=text_style or TextStyleConfig())

    def render_frame(self, ctx: dict[str, Any], frame_idx: int, time_sec: float) -> Image.Image:
        w, h = ctx["width"], ctx["height"]
        spec: AudioSpectrumData = ctx["spectrum"]
        theme: ThemePalette = ctx["theme"]
        lyrics: LyricsDocument = ctx["lyrics"]
        fi = max(0, min(spec.n_frames - 1, frame_idx))
        bands = spec.bands[fi]
        peaks = ctx["peaks"][fi]
        bass = float(spec.bass_pulse[fi])

        canvas = ctx["bg"].copy()
        margin_x = int(w * 0.08)
        usable_w = w - margin_x * 2
        base_y = int(h * 0.64) if not lyrics.is_instrumental else int(h * 0.82)
        max_h = int(h * 0.34)

        n_cols = 36
        n_rows = 16
        vals = np.interp(np.linspace(0, len(bands) - 1, n_cols), np.arange(len(bands)), bands)
        p_vals = np.interp(np.linspace(0, len(peaks) - 1, n_cols), np.arange(len(peaks)), peaks)
        row_lut = build_gradient_lut(theme.wing_stops[::-1], n_rows)

        ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        dr = ImageDraw.Draw(ov)
        col_step = usable_w / n_cols
        col_w = max(8, int(col_step * 0.72))
        row_step = max_h / n_rows
        row_h = max(4, int(row_step * 0.68))

        for c in range(n_cols):
            lit_rows = max(1, int(round(vals[c] * n_rows)))
            peak_r = min(n_rows - 1, max(lit_rows, int(round(p_vals[c] * n_rows))))
            x0 = int(margin_x + c * col_step)
            for r in range(n_rows):
                y1 = int(base_y - r * row_step)
                y0 = y1 - row_h
                if r < lit_rows:
                    col = (int(row_lut[r, 0]), int(row_lut[r, 1]), int(row_lut[r, 2]), 235)
                    dr.rounded_rectangle((x0, y0, x0 + col_w, y1), radius=2, fill=col)
                else:
                    dr.rounded_rectangle((x0, y0, x0 + col_w, y1), radius=2, fill=(255, 255, 255, 22))
            # Bright white peak-hold LED cap
            py1 = int(base_y - peak_r * row_step)
            dr.rounded_rectangle((x0, py1 - row_h, x0 + col_w, py1), radius=2, fill=(255, 255, 255, 245))

        canvas.alpha_composite(ov.filter(ImageFilter.GaussianBlur(radius=3)))
        canvas.alpha_composite(ov)
        canvas.alpha_composite(ctx["title_stamp"], ((w - int(w * 0.84)) // 2 - 24, int(h * 0.05) - 16))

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


class TrapcodeFormGridTemplate(VisualizerTemplate):
    template_id = "trapcode_form_grid"
    display_name_vi = "Trapcode Form — Lưới Hạt 3D Phối Cảnh (16:9)"
    aspect_ratio = "16:9"
    default_resolution = (1920, 1080)
    description_vi = "Mặt lưới điểm 3D phối cảnh uốn lượn thành đồi núi theo phổ FFT + thẻ ảnh nổi phía trên."

    def prepare(self, *, width: int, height: int, cover_image: Image.Image, lyrics: LyricsDocument, spectrum: AudioSpectrumData, theme: ThemePalette, text_style: TextStyleConfig | None = None) -> dict[str, Any]:
        bg = make_blurred_background(cover_image, width, height, darken=0.62).convert("RGBA")
        title_stamp, _ = make_glowing_title_stamp(
            width=int(width * 0.82), title=lyrics.title, artist=lyrics.artist,
            show_lyrics_label=False, theme=theme,
            title_size=max(26, int(height * 0.058)), artist_size=max(14, int(height * 0.024)),
            script_size=16, center_align=True,
        )
        return dict(width=width, height=height, bg=bg, title_stamp=title_stamp, lyrics=lyrics, spectrum=spectrum, theme=theme, text_style=text_style or TextStyleConfig())

    def render_frame(self, ctx: dict[str, Any], frame_idx: int, time_sec: float) -> Image.Image:
        w, h = ctx["width"], ctx["height"]
        spec: AudioSpectrumData = ctx["spectrum"]
        theme: ThemePalette = ctx["theme"]
        lyrics: LyricsDocument = ctx["lyrics"]
        fi = max(0, min(spec.n_frames - 1, frame_idx))
        bass = float(spec.bass_pulse[fi])

        canvas = ctx["bg"].copy()
        ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        dr = ImageDraw.Draw(ov)

        n_rows = 16
        n_cols = 42
        horizon_y = h * 0.34
        lut = build_gradient_lut(theme.wing_stops, n_rows)

        # Draw back-to-front 3D perspective wave grid (Trapcode Form / Mir aesthetic)
        for r in range(n_rows):
            depth = (r + 1) / n_rows  # 0=far -> 1=near
            hist_idx = max(0, fi - (n_rows - 1 - r) * 2)
            row_bands = spec.bands[hist_idx]
            vals = np.interp(np.linspace(0, len(row_bands) - 1, n_cols), np.arange(len(row_bands)), row_bands)

            persp = depth ** 1.45
            y_base = horizon_y + persp * (h * 0.62)
            span_x = w * (0.42 + 0.78 * persp)
            x_start = (w - span_x) * 0.5
            amp_y = h * (0.04 + 0.14 * persp)
            col = (int(lut[r, 0]), int(lut[r, 1]), int(lut[r, 2]), int(95 + 150 * depth))
            dot_r = max(2, int(1.5 + 3.2 * persp))

            pts = []
            for c in range(n_cols):
                px = x_start + (c / (n_cols - 1)) * span_x
                wave_z = float(vals[c]) + 0.15 * math.sin(c * 0.35 + time_sec * 2.5 - r * 0.4)
                py = y_base - max(0.0, wave_z) * amp_y
                pts.append((px, py))
                dr.ellipse((px - dot_r, py - dot_r, px + dot_r, py + dot_r), fill=col)
            if len(pts) >= 2:
                dr.line(pts, fill=(col[0], col[1], col[2], int(col[3] * 0.65)), width=max(1, int(1 + persp * 1.5)))

        canvas.alpha_composite(ov.filter(ImageFilter.GaussianBlur(radius=2)))
        canvas.alpha_composite(ov)
        canvas.alpha_composite(ctx["title_stamp"], ((w - int(w * 0.82)) // 2 - 24, int(h * 0.06) - 16))

        if not lyrics.is_instrumental:
            blk, more = find_active_block(lyrics, time_sec)
            if blk is not None:
                lw = int(w * 0.82)
                render_styled_lyrics_block(
                    canvas, block=blk, has_more=more, time_sec=time_sec, bass_val=bass,
                    default_x_left=(w - lw) // 2, default_y_top=int(h * 0.66),
                    default_max_width=lw, base_preferred_font_size=max(16, int(h * 0.028)),
                    base_line_gap=max(22, int(h * 0.044)), default_center_align=True, style=ctx.get("text_style"),
                )
        return canvas.convert("RGB")


class TrapcodeShineRaysTemplate(VisualizerTemplate):
    template_id = "trapcode_shine_rays"
    display_name_vi = "Trapcode Shine — Tia Sáng Xuyên Tâm & Vòm Sóng (16:9)"
    aspect_ratio = "16:9"
    default_resolution = (1920, 1080)
    description_vi = "Chùm tia sáng God Rays bung mạnh từ sau ảnh bìa theo cú kick bass + sóng bán nguyệt."

    def prepare(self, *, width: int, height: int, cover_image: Image.Image, lyrics: LyricsDocument, spectrum: AudioSpectrumData, theme: ThemePalette, text_style: TextStyleConfig | None = None) -> dict[str, Any]:
        bg = make_blurred_background(cover_image, width, height, darken=0.56).convert("RGBA")
        card_sz = int(height * 0.34)
        card = make_square_album_card(cover_image, card_sz, title=lyrics.title, artist=lyrics.artist, remix_tag=lyrics.remix_tag)
        pad = (card.size[0] - card_sz) // 2
        return dict(width=width, height=height, bg=bg, card=card, card_sz=card_sz, pad=pad, lyrics=lyrics, spectrum=spectrum, theme=theme, text_style=text_style or TextStyleConfig())

    def render_frame(self, ctx: dict[str, Any], frame_idx: int, time_sec: float) -> Image.Image:
        w, h = ctx["width"], ctx["height"]
        spec: AudioSpectrumData = ctx["spectrum"]
        theme: ThemePalette = ctx["theme"]
        lyrics: LyricsDocument = ctx["lyrics"]
        fi = max(0, min(spec.n_frames - 1, frame_idx))
        bands = spec.bands[fi]
        bass = float(spec.bass_pulse[fi])

        canvas = ctx["bg"].copy()
        cx, cy = w // 2, int(h * (0.40 if not lyrics.is_instrumental else 0.50))

        # Volumetric volumetric God Rays rotating slowly behind cover card
        rays = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        dr = ImageDraw.Draw(rays)
        n_rays = 24
        ray_len = max(w, h) * (0.48 + 0.22 * bass)
        for i in range(n_rays):
            a0 = (i / n_rays) * math.tau + time_sec * 0.12
            a1 = a0 + (math.tau / n_rays) * 0.38
            band_v = float(bands[(i * 3) % len(bands)])
            al = int(28 + 52 * band_v + 35 * bass)
            col = theme.wing_stops[i % len(theme.wing_stops)]
            p1 = (cx + math.cos(a0) * ray_len, cy + math.sin(a0) * ray_len)
            p2 = (cx + math.cos(a1) * ray_len, cy + math.sin(a1) * ray_len)
            dr.polygon([(cx, cy), p1, p2], fill=(*col, min(140, al)))
        canvas.alpha_composite(rays.filter(ImageFilter.GaussianBlur(radius=14)))

        # Semicircle spectrum halo around upper arc
        arc_ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        adr = ImageDraw.Draw(arc_ov)
        n_arc = 54
        vals = np.interp(np.linspace(0, len(bands) - 1, n_arc), np.arange(len(bands)), bands)
        lut = build_gradient_lut(theme.wing_stops, n_arc)
        base_r = ctx["card_sz"] * 0.68
        for i in range(n_arc):
            ang = math.pi + (i / (n_arc - 1)) * math.pi
            bl = max(8.0, float(vals[i]) * h * 0.13)
            p0 = (cx + math.cos(ang) * base_r, cy + math.sin(ang) * base_r)
            p1 = (cx + math.cos(ang) * (base_r + bl), cy + math.sin(ang) * (base_r + bl))
            adr.line([p0, p1], fill=(int(lut[i, 0]), int(lut[i, 1]), int(lut[i, 2]), 235), width=max(3, w // 360))
        canvas.alpha_composite(arc_ov)

        csz = ctx["card_sz"]
        canvas.alpha_composite(ctx["card"], (cx - csz // 2 - ctx["pad"], cy - csz // 2 - ctx["pad"]))

        if not lyrics.is_instrumental:
            blk, more = find_active_block(lyrics, time_sec)
            if blk is not None:
                lw = int(w * 0.80)
                render_styled_lyrics_block(
                    canvas, block=blk, has_more=more, time_sec=time_sec, bass_val=bass,
                    default_x_left=(w - lw) // 2, default_y_top=int(h * 0.67),
                    default_max_width=lw, base_preferred_font_size=max(16, int(h * 0.027)),
                    base_line_gap=max(22, int(h * 0.043)), default_center_align=True, style=ctx.get("text_style"),
                )
        return canvas.convert("RGB")


class TrapcodeStarglowDiamondTemplate(VisualizerTemplate):
    template_id = "trapcode_starglow_diamond"
    display_name_vi = "Trapcode Starglow — Khung Kim Cương 4 Cánh (16:9)"
    aspect_ratio = "16:9"
    default_resolution = (1920, 1080)
    description_vi = "Khung ảnh kim cương xoay 45° ở tâm màn hình kèm 4 dải sóng phát sáng 4 cạnh + sao lấp lánh 4 tia."

    def prepare(self, *, width: int, height: int, cover_image: Image.Image, lyrics: LyricsDocument, spectrum: AudioSpectrumData, theme: ThemePalette, text_style: TextStyleConfig | None = None) -> dict[str, Any]:
        bg = make_blurred_background(cover_image, width, height, darken=0.55).convert("RGBA")
        diag = int(height * 0.34)
        cw, ch = cover_image.size
        side = min(cw, ch)
        sq = cover_image.crop(((cw - side) // 2, (ch - side) // 2, (cw + side) // 2, (ch + side) // 2)).resize((diag, diag), Image.Resampling.LANCZOS).convert("RGBA")
        mask = Image.new("L", (diag, diag), 0)
        h_d = diag // 2
        ImageDraw.Draw(mask).polygon([(h_d, 2), (diag - 2, h_d), (h_d, diag - 2), (2, h_d)], fill=255)
        diamond = Image.new("RGBA", (diag, diag), (0, 0, 0, 0))
        diamond.paste(sq, (0, 0), mask)
        ImageDraw.Draw(diamond).polygon([(h_d, 2), (diag - 2, h_d), (h_d, diag - 2), (2, h_d)], outline=(255, 255, 255, 230), width=3)

        title_stamp, _ = make_glowing_title_stamp(
            width=int(width * 0.80), title=lyrics.title, artist=lyrics.artist,
            show_lyrics_label=False, theme=theme,
            title_size=max(24, int(height * 0.052)), artist_size=max(13, int(height * 0.022)),
            script_size=16, center_align=True,
        )
        return dict(width=width, height=height, bg=bg, diamond=diamond, diag=diag, title_stamp=title_stamp, lyrics=lyrics, spectrum=spectrum, theme=theme, text_style=text_style or TextStyleConfig())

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
        half_d = int(ctx["diag"] * 0.5 * (1.0 + 0.05 * bass))

        ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        dr = ImageDraw.Draw(ov)

        # 4 diamond edge normals & spectrum bars outward from each diamond face
        corners = [(cx, cy - half_d), (cx + half_d, cy), (cx, cy + half_d), (cx - half_d, cy)]
        normals = [(0.707, -0.707), (0.707, 0.707), (-0.707, 0.707), (-0.707, -0.707)]
        n_per_edge = 18
        vals = np.interp(np.linspace(0, len(bands) - 1, n_per_edge), np.arange(len(bands)), bands)
        lut = build_gradient_lut(theme.wing_stops, n_per_edge)
        max_b = h * 0.11 * (1.0 + 0.18 * bass)

        for e_i in range(4):
            p_a = corners[e_i]
            p_b = corners[(e_i + 1) % 4]
            nx, ny = normals[e_i]
            for k in range(n_per_edge):
                t_e = (k + 0.5) / n_per_edge
                bx = p_a[0] + (p_b[0] - p_a[0]) * t_e
                by = p_a[1] + (p_b[1] - p_a[1]) * t_e
                bl = max(6.0, float(vals[k]) * max_b * math.sin(t_e * math.pi) ** 0.5)
                col = (int(lut[k, 0]), int(lut[k, 1]), int(lut[k, 2]), 235)
                dr.line([(bx, by), (bx + nx * bl, by + ny * bl)], fill=col, width=max(3, w // 360))

        # 4-point cross-star glints (Starglow signature)
        rng = np.random.default_rng(7711)
        for sx0, sy0, ph in zip(rng.uniform(0.05, 0.95, 16), rng.uniform(0.08, 0.92, 16), rng.uniform(0, math.tau, 16)):
            sx, sy = sx0 * w, sy0 * h
            arm = (6 + 14 * (0.5 + 0.5 * math.sin(time_sec * 3.1 + ph))) * (1 + 0.3 * bass)
            dr.line([(sx - arm, sy), (sx + arm, sy)], fill=(255, 255, 255, 210), width=2)
            dr.line([(sx, sy - arm), (sx, sy + arm)], fill=(255, 255, 255, 210), width=2)

        canvas.alpha_composite(ov.filter(ImageFilter.GaussianBlur(radius=3)))
        canvas.alpha_composite(ov)
        d_img = ctx["diamond"].resize((half_d * 2, half_d * 2), Image.Resampling.BILINEAR)
        canvas.alpha_composite(d_img, (cx - half_d, cy - half_d))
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


class TrapcodeParticularOrbitTemplate(VisualizerTemplate):
    template_id = "trapcode_particular_orbit"
    display_name_vi = "Trapcode Particular — Quỹ Đạo Ngân Hà & Sóng Mượt (16:9)"
    aspect_ratio = "16:9"
    default_resolution = (1920, 1080)
    description_vi = "Vòng xoáy hạt sáng chuyển động quỹ đạo quanh thẻ ảnh kết hợp 2 dải sóng neon mềm."

    def prepare(self, *, width: int, height: int, cover_image: Image.Image, lyrics: LyricsDocument, spectrum: AudioSpectrumData, theme: ThemePalette, text_style: TextStyleConfig | None = None) -> dict[str, Any]:
        bg = make_blurred_background(cover_image, width, height, darken=0.58).convert("RGBA")
        card_sz = int(height * 0.30)
        card = make_square_album_card(cover_image, card_sz, title=lyrics.title, artist=lyrics.artist, remix_tag=lyrics.remix_tag)
        pad = (card.size[0] - card_sz) // 2
        return dict(width=width, height=height, bg=bg, card=card, card_sz=card_sz, pad=pad, lyrics=lyrics, spectrum=spectrum, theme=theme, text_style=text_style or TextStyleConfig())

    def render_frame(self, ctx: dict[str, Any], frame_idx: int, time_sec: float) -> Image.Image:
        w, h = ctx["width"], ctx["height"]
        spec: AudioSpectrumData = ctx["spectrum"]
        theme: ThemePalette = ctx["theme"]
        lyrics: LyricsDocument = ctx["lyrics"]
        fi = max(0, min(spec.n_frames - 1, frame_idx))
        bands = spec.bands[fi]
        bass = float(spec.bass_pulse[fi])

        canvas = ctx["bg"].copy()
        cx, cy = w // 2, int(h * (0.38 if not lyrics.is_instrumental else 0.48))

        ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        dr = ImageDraw.Draw(ov)

        # Orbital particle galaxy (3 elliptical tilted rings)
        n_orbs = 90
        lut = build_gradient_lut(theme.wing_stops, n_orbs)
        for i in range(n_orbs):
            ang = (i / n_orbs) * math.tau + time_sec * (0.45 + (i % 3) * 0.18)
            rx = w * (0.20 + (i % 3) * 0.08) * (1.0 + 0.06 * bass)
            ry = h * (0.09 + (i % 3) * 0.04)
            tilt = ((i % 3) - 1) * 0.32
            ox = math.cos(ang) * rx
            oy = math.sin(ang) * ry
            px = cx + ox * math.cos(tilt) - oy * math.sin(tilt)
            py = cy + ox * math.sin(tilt) + oy * math.cos(tilt)
            pr = max(2.0, (2.2 + 3.5 * float(bands[i % len(bands)])) * (w / 1280.0))
            col = (int(lut[i, 0]), int(lut[i, 1]), int(lut[i, 2]), 215)
            dr.ellipse((px - pr, py - pr, px + pr, py + pr), fill=col)

        # Dual neon smooth curves beneath orbit
        wave_y = int(h * 0.62)
        xs = np.linspace(w * 0.08, w * 0.92, len(bands))
        pts1 = [(float(x), float(wave_y - v * h * 0.11 * math.sin(idx * 0.25 + time_sec * 3))) for idx, (x, v) in enumerate(zip(xs, bands))]
        pts2 = [(float(x), float(wave_y + v * h * 0.09 * math.cos(idx * 0.22 - time_sec * 2.5))) for idx, (x, v) in enumerate(zip(xs, bands))]
        dr.line(pts1, fill=(*theme.wing_stops[0], 230), width=3, joint="curve")
        dr.line(pts2, fill=(*theme.wing_stops[3], 230), width=3, joint="curve")

        canvas.alpha_composite(ov.filter(ImageFilter.GaussianBlur(radius=3)))
        canvas.alpha_composite(ov)
        csz = ctx["card_sz"]
        canvas.alpha_composite(ctx["card"], (cx - csz // 2 - ctx["pad"], cy - csz // 2 - ctx["pad"]))

        if not lyrics.is_instrumental:
            blk, more = find_active_block(lyrics, time_sec)
            if blk is not None:
                lw = int(w * 0.82)
                render_styled_lyrics_block(
                    canvas, block=blk, has_more=more, time_sec=time_sec, bass_val=bass,
                    default_x_left=(w - lw) // 2, default_y_top=int(h * 0.70),
                    default_max_width=lw, base_preferred_font_size=max(16, int(h * 0.027)),
                    base_line_gap=max(22, int(h * 0.042)), default_center_align=True, style=ctx.get("text_style"),
                )
        return canvas.convert("RGB")
