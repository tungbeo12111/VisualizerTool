"""5 Aesthetic / Retro / Lofi / Cinematic / Minimal Visualizer Templates (16:9)."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from app.audio.spectrum_analyzer import AudioSpectrumData
from app.core.lyrics_schema import LyricsDocument
from app.templates.ae_edm_templates import _make_circle_avatar
from app.templates.base_template import (
    ThemePalette,
    VisualizerTemplate,
    build_gradient_lut,
    draw_bokeh_particles,
    find_active_block,
    fit_font_for_width,
    load_font,
    make_blurred_background,
    make_glowing_title_stamp,
    make_square_album_card,
)
from app.templates.text_effects import TextStyleConfig, render_styled_lyrics_block


class SynthwaveRetroSunTemplate(VisualizerTemplate):
    template_id = "synthwave_retro_sun"
    display_name_vi = "Synthwave 80s — Mặt Trời Sọc & Lưới Neon (16:9)"
    aspect_ratio = "16:9"
    default_resolution = (1920, 1080)
    description_vi = (
        "Phong cách Retro 80s Outrun: mặt trời gradient sọc ngang phát sáng, "
        "lưới phối cảnh neon cuộn vô tận và dải sóng âm chân trời."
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
        bg = make_blurred_background(cover_image, width, height, darken=0.68).convert("RGBA")
        # Pre-render striped retro sun stamp
        sun_d = int(height * 0.42)
        sun_pad = int(sun_d * 0.25)
        sun_canvas = Image.new("RGBA", (sun_d + sun_pad * 2, sun_d + sun_pad * 2), (0, 0, 0, 0))
        sd = ImageDraw.Draw(sun_canvas)
        lut = build_gradient_lut(theme.wing_stops, sun_d)
        cx = sun_pad + sun_d // 2
        cy = sun_pad + sun_d // 2
        r = sun_d // 2
        for y_off in range(sun_d):
            rel = y_off / max(1, sun_d - 1)
            # Horizontal scanline cutouts in lower half of the sun
            if rel > 0.48:
                stripe_pos = (rel - 0.48) * 14.0
                if (stripe_pos % 1.0) > (0.68 - (rel - 0.48) * 0.55):
                    continue
            dy = y_off - r
            if abs(dy) >= r:
                continue
            dx = int(math.sqrt(max(0.0, r * r - dy * dy)))
            col = tuple(int(c) for c in lut[y_off])
            sd.line((cx - dx, sun_pad + y_off, cx + dx, sun_pad + y_off), fill=(*col, 245), width=1)
        sun_glow = sun_canvas.filter(ImageFilter.GaussianBlur(radius=max(6, sun_d // 24)))
        sun_stamp = Image.alpha_composite(sun_glow, sun_canvas)

        title_stamp, _ = make_glowing_title_stamp(
            width=int(width * 0.80),
            title=lyrics.title,
            artist=lyrics.artist,
            show_lyrics_label=False,
            theme=theme,
            title_size=max(24, int(height * 0.052)),
            artist_size=max(13, int(height * 0.022)),
            script_size=16,
            center_align=True,
        )
        return dict(
            width=width,
            height=height,
            bg=bg,
            sun_stamp=sun_stamp,
            sun_pad=sun_pad,
            sun_d=sun_d,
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
        draw_bokeh_particles(canvas, time_sec * 0.6, bass, count=42)

        horizon_y = int(h * 0.57)
        # Paste retro sun centered behind horizon
        sun_stamp: Image.Image = ctx["sun_stamp"]
        sx = (w - sun_stamp.width) // 2
        sy = horizon_y - int(ctx["sun_d"] * 0.68) - ctx["sun_pad"]
        canvas.alpha_composite(sun_stamp, (sx, sy))

        # Perspective scrolling neon grid below horizon
        grid_ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        gd = ImageDraw.Draw(grid_ov)
        # Darken floor slightly
        gd.rectangle((0, horizon_y, w, h), fill=(10, 6, 22, 175))
        c_grid = theme.wing_stops[3]
        c_hi = theme.wing_stops[0]
        # Horizontal scrolling depth lines
        scroll = (time_sec * 1.45) % 1.0
        n_h = 11
        for i in range(n_h):
            t = ((i + scroll) / n_h) ** 2.1
            gy = int(horizon_y + t * (h - horizon_y))
            alpha = int(75 + 165 * t)
            gd.line((0, gy, w, gy), fill=(*c_grid, alpha), width=max(1, int(1 + 2 * t)))
        # Converging vertical perspective rays
        vx = w // 2
        for k in range(-9, 10):
            bx = int(vx + k * (w * 0.145))
            gd.line((vx + int(k * w * 0.018), horizon_y, bx, h), fill=(*c_grid, 145), width=max(1, w // 960))
        # Glowing horizon line
        gd.line((0, horizon_y, w, horizon_y), fill=(*c_hi, 240), width=max(2, h // 300))

        # Horizon audio spectrum rising upwards
        n_bars = 64
        mirrored = np.concatenate([bands[: n_bars // 2][::-1], bands[: n_bars // 2]])
        lut = build_gradient_lut(theme.wing_stops, n_bars)
        span_w = int(w * 0.84)
        start_x = (w - span_w) // 2
        step = span_w / n_bars
        bar_w = max(2, int(step * 0.64))
        max_bar_h = int(h * 0.24 * (1.0 + 0.14 * bass))
        for i in range(n_bars):
            val = float(mirrored[i])
            env = max(0.0, math.sin((i + 0.5) / n_bars * math.pi)) ** 0.45
            bh = max(3, int((val ** 0.85) * env * max_bar_h))
            bx = int(start_x + i * step)
            col = tuple(int(c) for c in lut[i])
            gd.rectangle((bx, horizon_y - bh, bx + bar_w, horizon_y), fill=(*col, 235))
            # Reflection below horizon
            gd.rectangle((bx, horizon_y + 2, bx + bar_w, horizon_y + max(2, int(bh * 0.38))), fill=(*col, 72))

        glow = grid_ov.filter(ImageFilter.GaussianBlur(radius=max(3, w // 360)))
        canvas.alpha_composite(glow, (0, 0))
        canvas.alpha_composite(grid_ov, (0, 0))

        # Title at top
        canvas.alpha_composite(ctx["title_stamp"], (int(w * 0.10) - 24, int(h * 0.035)))

        if not lyrics.is_instrumental:
            blk, more = find_active_block(lyrics, time_sec)
            if blk is not None:
                render_styled_lyrics_block(
                    canvas,
                    block=blk,
                    has_more=more,
                    time_sec=time_sec,
                    bass_val=bass,
                    default_x_left=int(w * 0.10),
                    default_y_top=int(h * 0.65),
                    default_max_width=int(w * 0.80),
                    base_preferred_font_size=max(18, int(h * 0.030)),
                    base_line_gap=max(24, int(h * 0.044)),
                    default_center_align=True,
                    style=ctx.get("text_style"),
                )
        return canvas.convert("RGB")


class LofiCassettePlayerTemplate(VisualizerTemplate):
    template_id = "lofi_cassette_player"
    display_name_vi = "Lofi Chill — Băng Cassette Quay & Sóng Analog (16:9)"
    aspect_ratio = "16:9"
    default_resolution = (1920, 1080)
    description_vi = (
        "Thẻ nghe nhạc kính mờ (Glassmorphism) ấm áp với 2 cuộn băng cassette quay mượt, "
        "thanh tiến trình bài hát và sóng sin analog mềm mại."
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
        bg = make_blurred_background(cover_image, width, height, darken=0.46).convert("RGBA")
        thumb_sz = int(height * 0.24)
        thumb = make_square_album_card(
            cover_image,
            thumb_sz,
            title="",
            artist="",
            remix_tag="",
            credit_tag="",
        )
        thumb_pad = (thumb.width - thumb_sz) // 2
        return dict(
            width=width,
            height=height,
            bg=bg,
            thumb=thumb,
            thumb_sz=thumb_sz,
            thumb_pad=thumb_pad,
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
        draw_bokeh_particles(canvas, time_sec * 0.45, bass * 0.7, count=36)

        # Glassmorphism player card
        card_w = int(w * 0.74)
        card_h = int(h * 0.42)
        card_x = (w - card_w) // 2
        card_y = int(h * (0.14 if not lyrics.is_instrumental else 0.29))

        ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        dr = ImageDraw.Draw(ov)
        rad = max(18, int(h * 0.028))
        dr.rounded_rectangle(
            (card_x, card_y, card_x + card_w, card_y + card_h),
            radius=rad,
            fill=(18, 22, 34, 178),
            outline=(255, 255, 255, 68),
            width=max(2, h // 450),
        )

        # Cover thumbnail inside left side of card
        thumb_sz = ctx["thumb_sz"]
        thumb_pad = ctx["thumb_pad"]
        tx = card_x + int(card_w * 0.045)
        ty = card_y + (card_h - thumb_sz) // 2
        canvas.alpha_composite(ov, (0, 0))
        canvas.alpha_composite(ctx["thumb"], (tx - thumb_pad, ty - thumb_pad))

        # Cassette window + text info on right side of card
        info_x = tx + thumb_sz + int(card_w * 0.045)
        info_w = card_x + card_w - info_x - int(card_w * 0.045)

        ui_ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        ud = ImageDraw.Draw(ui_ov)

        # Title & Artist
        title_str = (lyrics.title or "LOFI CHILL SESSION").upper()
        artist_str = lyrics.artist or "MUSIC VISUALIZER"
        f_title = fit_font_for_width(title_str, role="display", max_width=info_w, preferred_size=max(22, int(h * 0.044)))
        f_artist = fit_font_for_width(artist_str, role="body", max_width=info_w, preferred_size=max(14, int(h * 0.024)))
        ud.text((info_x, card_y + int(card_h * 0.12)), title_str, font=f_title, fill=(*theme.title_fill, 255))
        ud.text((info_x, card_y + int(card_h * 0.27)), artist_str, font=f_artist, fill=(215, 225, 240, 210))

        # Two rotating cassette reels
        reel_y = card_y + int(card_h * 0.54)
        reel_r = int(card_h * 0.13)
        r1_x = info_x + int(info_w * 0.18)
        r2_x = info_x + int(info_w * 0.82)
        # Cassette bridge window
        ud.rounded_rectangle(
            (r1_x - reel_r - 12, reel_y - reel_r - 8, r2_x + reel_r + 12, reel_y + reel_r + 8),
            radius=max(10, reel_r // 2),
            fill=(10, 12, 20, 185),
            outline=(*theme.accent_rgb, 140),
            width=2,
        )
        spin = time_sec * 2.4
        for rx in (r1_x, r2_x):
            ud.ellipse((rx - reel_r, reel_y - reel_r, rx + reel_r, reel_y + reel_r), outline=(245, 248, 255, 225), width=max(2, reel_r // 12))
            inner_r = int(reel_r * 0.36)
            ud.ellipse((rx - inner_r, reel_y - inner_r, rx + inner_r, reel_y + inner_r), fill=(*theme.accent_rgb, 230))
            for spoke in range(3):
                ang = spin + spoke * (math.tau / 3.0)
                x1 = rx + math.cos(ang) * inner_r
                y1 = reel_y + math.sin(ang) * inner_r
                x2 = rx + math.cos(ang) * (reel_r - 3)
                y2 = reel_y + math.sin(ang) * (reel_r - 3)
                ud.line((x1, y1, x2, y2), fill=(245, 248, 255, 230), width=max(2, reel_r // 10))

        # Smooth analog sine waveform between the two reels
        wave_x0 = r1_x + reel_r + 10
        wave_x1 = r2_x - reel_r - 10
        n_pts = 48
        pts: list[tuple[float, float]] = []
        for i in range(n_pts):
            t = i / (n_pts - 1)
            bx = wave_x0 + t * (wave_x1 - wave_x0)
            b_idx = int(t * (len(bands) - 1))
            amp = float(bands[b_idx]) * reel_r * 0.85
            env = max(0.0, math.sin(t * math.pi)) ** 0.7
            wy = reel_y + math.sin(t * math.tau * 3.5 - time_sec * 7.0) * amp * env
            pts.append((bx, wy))
        if len(pts) >= 2:
            ud.line(pts, fill=(*theme.wing_stops[1], 245), width=max(2, h // 320), joint="curve")

        # Progress bar + timestamps
        pb_y = card_y + int(card_h * 0.81)
        pb_h = max(4, h // 180)
        prog = max(0.0, min(1.0, time_sec / max(1.0, spec.duration_sec)))
        ud.rounded_rectangle((info_x, pb_y, info_x + info_w, pb_y + pb_h), radius=pb_h // 2, fill=(255, 255, 255, 50))
        fill_w = max(pb_h, int(info_w * prog))
        ud.rounded_rectangle((info_x, pb_y, info_x + fill_w, pb_y + pb_h), radius=pb_h // 2, fill=(*theme.accent_rgb, 245))
        knob_r = pb_h + 3
        ud.ellipse((info_x + fill_w - knob_r, pb_y + pb_h // 2 - knob_r, info_x + fill_w + knob_r, pb_y + pb_h // 2 + knob_r), fill=(255, 255, 255, 255))

        f_time = load_font("body", max(12, int(h * 0.018)))
        cur_m, cur_s = divmod(int(time_sec), 60)
        tot_m, tot_s = divmod(int(spec.duration_sec), 60)
        ud.text((info_x, pb_y + pb_h + 6), f"{cur_m:02d}:{cur_s:02d}", font=f_time, fill=(200, 212, 228, 210))
        tot_str = f"{tot_m:02d}:{tot_s:02d}"
        ud.text((info_x + info_w - int(f_time.getlength(tot_str)), pb_y + pb_h + 6), tot_str, font=f_time, fill=(200, 212, 228, 210))

        canvas.alpha_composite(ui_ov, (0, 0))

        if not lyrics.is_instrumental:
            blk, more = find_active_block(lyrics, time_sec)
            if blk is not None:
                render_styled_lyrics_block(
                    canvas,
                    block=blk,
                    has_more=more,
                    time_sec=time_sec,
                    bass_val=bass,
                    default_x_left=int(w * 0.12),
                    default_y_top=int(h * 0.63),
                    default_max_width=int(w * 0.76),
                    base_preferred_font_size=max(18, int(h * 0.032)),
                    base_line_gap=max(24, int(h * 0.046)),
                    default_center_align=True,
                    style=ctx.get("text_style"),
                )
        return canvas.convert("RGB")


class BalladCinematicWaveTemplate(VisualizerTemplate):
    template_id = "ballad_cinematic_wave"
    display_name_vi = "Ballad Điện Ảnh — Dải Sóng Lụa Mềm & Khung 2.35:1 (16:9)"
    aspect_ratio = "16:9"
    default_resolution = (1920, 1080)
    description_vi = (
        "Khung điện ảnh letterbox tinh tế cho nhạc Ballad / Acoustic: "
        "3 dải sóng lụa bán trong suốt uốn lượn nhẹ nhàng dưới đáy cùng lời Karaoke sang trọng ở tâm."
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
        bg = make_blurred_background(cover_image, width, height, darken=0.44).convert("RGBA")
        title_stamp, _ = make_glowing_title_stamp(
            width=int(width * 0.80),
            title=lyrics.title,
            artist=lyrics.artist,
            show_lyrics_label=False,
            theme=theme,
            title_size=max(24, int(height * 0.056)),
            artist_size=max(13, int(height * 0.023)),
            script_size=16,
            center_align=True,
        )
        return dict(
            width=width,
            height=height,
            bg=bg,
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
        draw_bokeh_particles(canvas, time_sec * 0.35, bass * 0.6, count=46)

        # 3 layered silk ribbons along lower third
        bar_h = int(h * 0.085)
        base_y = h - bar_h - int(h * 0.09)
        n_pts = 80
        ribbon_ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        rd = ImageDraw.Draw(ribbon_ov)

        layers = [
            (theme.wing_stops[3], 70, 1.0, 2.2, 0.0, 1.15),
            (theme.wing_stops[1], 105, 1.35, 3.1, 1.8, 0.90),
            (theme.wing_stops[0], 175, 1.75, 4.0, 3.4, 0.72),
        ]
        for col, alpha, freq_mul, speed, phase, amp_scale in layers:
            top_pts: list[tuple[float, float]] = []
            for i in range(n_pts):
                t = i / (n_pts - 1)
                x = t * w
                b_idx = int(t * (len(bands) - 1))
                env = max(0.0, math.sin(t * math.pi)) ** 0.65
                energy = (float(bands[b_idx]) * 0.65 + bass * 0.35) * amp_scale
                wave = math.sin(t * math.tau * freq_mul - time_sec * speed + phase)
                y = base_y - env * (h * 0.025 + energy * h * 0.13) + wave * (h * 0.014 + energy * h * 0.03)
                top_pts.append((x, y))
            poly = top_pts + [(w, h - bar_h), (0, h - bar_h)]
            rd.polygon(poly, fill=(*col, alpha))
            rd.line(top_pts, fill=(*col, min(255, alpha + 80)), width=max(2, h // 360), joint="curve")

        glow = ribbon_ov.filter(ImageFilter.GaussianBlur(radius=max(3, w // 320)))
        canvas.alpha_composite(glow, (0, 0))
        canvas.alpha_composite(ribbon_ov, (0, 0))

        # Cinematic 2.35:1 black letterbox bars
        lb = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        ld = ImageDraw.Draw(lb)
        ld.rectangle((0, 0, w, bar_h), fill=(6, 8, 12, 235))
        ld.rectangle((0, h - bar_h, w, h), fill=(6, 8, 12, 235))
        canvas.alpha_composite(lb, (0, 0))

        # Title centered near top below letterbox
        canvas.alpha_composite(ctx["title_stamp"], (int(w * 0.10) - 24, bar_h + int(h * 0.03)))

        if not lyrics.is_instrumental:
            blk, more = find_active_block(lyrics, time_sec)
            if blk is not None:
                render_styled_lyrics_block(
                    canvas,
                    block=blk,
                    has_more=more,
                    time_sec=time_sec,
                    bass_val=bass,
                    default_x_left=int(w * 0.12),
                    default_y_top=int(h * 0.37),
                    default_max_width=int(w * 0.76),
                    base_preferred_font_size=max(20, int(h * 0.034)),
                    base_line_gap=max(26, int(h * 0.050)),
                    default_center_align=True,
                    style=ctx.get("text_style"),
                )
        return canvas.convert("RGB")


class MinimalCornerHudTemplate(VisualizerTemplate):
    template_id = "minimal_corner_hud"
    display_name_vi = "Tối Giản — Khung Ảnh Toàn Màn & HUD Góc Trái (16:9)"
    aspect_ratio = "16:9"
    default_resolution = (1920, 1080)
    description_vi = (
        "Giữ ảnh nền sắc nét tối đa theo phong cách YouTube Chill / Indie: "
        "thẻ HUD kính mờ gọn ở góc dưới trái kèm sóng thanh mảnh và lời Karaoke tinh tế."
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
        # Crisp lightly darkened cover background (minimal blur so artwork shines)
        cw, ch = cover_image.size
        scale = max(width / max(1, cw), height / max(1, ch))
        nw, nh = max(width, int(cw * scale)), max(height, int(ch * scale))
        resized = cover_image.resize((nw, nh), Image.Resampling.LANCZOS)
        left = (nw - width) // 2
        top = (nh - height) // 2
        cropped = resized.crop((left, top, left + width, top + height)).convert("RGBA")
        # Subtle dark gradient at bottom so HUD & lyrics remain readable
        grad = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        gd = ImageDraw.Draw(grad)
        for y in range(height):
            t = y / max(1, height - 1)
            alpha = int(55 + 135 * (t ** 1.6))
            gd.line((0, y, width, y), fill=(8, 10, 16, alpha))
        bg = Image.alpha_composite(cropped, grad)

        thumb_sz = int(height * 0.13)
        thumb = make_square_album_card(cover_image, thumb_sz, title="", artist="", remix_tag="", credit_tag="")
        thumb_pad = (thumb.width - thumb_sz) // 2
        return dict(
            width=width,
            height=height,
            bg=bg,
            thumb=thumb,
            thumb_sz=thumb_sz,
            thumb_pad=thumb_pad,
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
        draw_bokeh_particles(canvas, time_sec * 0.3, bass * 0.5, count=24)

        # Bottom-left HUD card
        hud_w = int(w * 0.36)
        hud_h = int(h * 0.18)
        hud_x = int(w * 0.045)
        hud_y = h - hud_h - int(h * 0.055)

        ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        dr = ImageDraw.Draw(ov)
        dr.rounded_rectangle(
            (hud_x, hud_y, hud_x + hud_w, hud_y + hud_h),
            radius=max(14, int(h * 0.02)),
            fill=(14, 18, 28, 185),
            outline=(255, 255, 255, 58),
            width=max(1, h // 540),
        )
        canvas.alpha_composite(ov, (0, 0))

        thumb_sz = ctx["thumb_sz"]
        thumb_pad = ctx["thumb_pad"]
        tx = hud_x + (hud_h - thumb_sz) // 2
        ty = hud_y + (hud_h - thumb_sz) // 2
        canvas.alpha_composite(ctx["thumb"], (tx - thumb_pad, ty - thumb_pad))

        # Text + slim spectrum inside HUD
        ui_ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        ud = ImageDraw.Draw(ui_ov)
        ix = tx + thumb_sz + int(w * 0.015)
        iw = hud_x + hud_w - ix - int(w * 0.018)
        title_str = lyrics.title or "MINIMAL TRACK"
        artist_str = lyrics.artist or "ARTIST"
        f_title = fit_font_for_width(title_str, role="display", max_width=iw, preferred_size=max(16, int(h * 0.028)))
        f_artist = fit_font_for_width(artist_str, role="body", max_width=iw, preferred_size=max(12, int(h * 0.019)))
        ud.text((ix, ty + 2), title_str, font=f_title, fill=(255, 255, 255, 250))
        ud.text((ix, ty + int(thumb_sz * 0.36)), artist_str, font=f_artist, fill=(195, 208, 224, 215))

        # Slim spectrum bars inside HUD bottom
        n_bars = 28
        step = iw / n_bars
        bw = max(2, int(step * 0.58))
        base_y = ty + thumb_sz - 2
        max_bh = int(thumb_sz * 0.34)
        lut = build_gradient_lut(theme.wing_stops, n_bars)
        for i in range(n_bars):
            val = float(bands[int(i * (len(bands) - 1) / max(1, n_bars - 1))])
            bh = max(3, int((val ** 0.85) * max_bh))
            bx = int(ix + i * step)
            col = tuple(int(c) for c in lut[i])
            ud.rounded_rectangle((bx, base_y - bh, bx + bw, base_y), radius=max(1, bw // 2), fill=(*col, 240))

        # Subtle progress bar along very bottom of screen
        prog = max(0.0, min(1.0, time_sec / max(1.0, spec.duration_sec)))
        ud.rectangle((0, h - max(4, h // 220), int(w * prog), h), fill=(*theme.accent_rgb, 235))
        canvas.alpha_composite(ui_ov, (0, 0))

        if not lyrics.is_instrumental:
            blk, more = find_active_block(lyrics, time_sec)
            if blk is not None:
                render_styled_lyrics_block(
                    canvas,
                    block=blk,
                    has_more=more,
                    time_sec=time_sec,
                    bass_val=bass,
                    default_x_left=int(w * 0.44),
                    default_y_top=int(h * 0.64),
                    default_max_width=int(w * 0.51),
                    base_preferred_font_size=max(18, int(h * 0.030)),
                    base_line_gap=max(24, int(h * 0.044)),
                    default_center_align=False,
                    style=ctx.get("text_style"),
                )
        return canvas.convert("RGB")


class DualArcWingsTemplate(VisualizerTemplate):
    template_id = "dual_arc_wings"
    display_name_vi = "Cánh Cung Tròn Đối Xứng — Halo Spectrum (16:9)"
    aspect_ratio = "16:9"
    default_resolution = (1920, 1080)
    description_vi = (
        "Ảnh tròn trung tâm bao bọc bởi 2 dải cánh sóng vòng cung đối xứng trái–phải "
        "phát sáng mạnh theo nhịp beat."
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
        disc_d = int(height * 0.34)
        avatar = _make_circle_avatar(cover_image, disc_d, theme.accent_rgb)
        title_stamp, _ = make_glowing_title_stamp(
            width=int(width * 0.80),
            title=lyrics.title,
            artist=lyrics.artist,
            show_lyrics_label=False,
            theme=theme,
            title_size=max(24, int(height * 0.052)),
            artist_size=max(13, int(height * 0.022)),
            script_size=16,
            center_align=True,
        )
        return dict(
            width=width,
            height=height,
            bg=bg,
            avatar=avatar,
            disc_d=disc_d,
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
        draw_bokeh_particles(canvas, time_sec * 0.9, bass, count=52)

        cx = w // 2
        cy = int(h * (0.43 if not lyrics.is_instrumental else 0.52))
        eff_d = int(ctx["disc_d"] * (1.0 + 0.05 * bass))
        base_r = eff_d * 0.55

        ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        dr = ImageDraw.Draw(ov)
        n_arc = 44
        lut = build_gradient_lut(theme.wing_stops, n_arc)
        max_len = h * 0.20 * (1.0 + 0.14 * bass)

        # Draw left arc (-150°..-30° mirrored) and right arc (-60°..+60°)
        for side in (-1, 1):
            outer_pts: list[tuple[float, float]] = []
            for i in range(n_arc):
                t = i / (n_arc - 1)
                # Right side: -72 deg to +72 deg; Left side: 108 deg to 252 deg
                ang_deg = -72.0 + t * 144.0 if side == 1 else 252.0 - t * 144.0
                ang = math.radians(ang_deg)
                b_idx = int(t * (len(bands) - 1))
                env = max(0.0, math.sin(t * math.pi)) ** 0.55
                amp = (float(bands[b_idx]) ** 0.82) * env * max_len
                r0 = base_r
                r1 = base_r + 6 + amp
                x0, y0 = cx + math.cos(ang) * r0, cy + math.sin(ang) * r0
                x1, y1 = cx + math.cos(ang) * r1, cy + math.sin(ang) * r1
                col = tuple(int(c) for c in lut[i])
                dr.line((x0, y0, x1, y1), fill=(*col, 235), width=max(2, w // 320))
                outer_pts.append((x1, y1))
            if len(outer_pts) >= 2:
                dr.line(outer_pts, fill=(255, 255, 255, 225), width=max(2, w // 480), joint="curve")

        glow = ov.filter(ImageFilter.GaussianBlur(radius=max(4, w // 260)))
        canvas.alpha_composite(glow, (0, 0))
        canvas.alpha_composite(ov, (0, 0))

        av = ctx["avatar"].resize((eff_d, eff_d), Image.Resampling.BILINEAR) if eff_d != ctx["disc_d"] else ctx["avatar"]
        canvas.alpha_composite(av, (cx - eff_d // 2, cy - eff_d // 2))
        canvas.alpha_composite(ctx["title_stamp"], (int(w * 0.10) - 24, int(h * 0.03)))

        if not lyrics.is_instrumental:
            blk, more = find_active_block(lyrics, time_sec)
            if blk is not None:
                render_styled_lyrics_block(
                    canvas,
                    block=blk,
                    has_more=more,
                    time_sec=time_sec,
                    bass_val=bass,
                    default_x_left=int(w * 0.10),
                    default_y_top=int(h * 0.69),
                    default_max_width=int(w * 0.80),
                    base_preferred_font_size=max(18, int(h * 0.030)),
                    base_line_gap=max(24, int(h * 0.044)),
                    default_center_align=True,
                    style=ctx.get("text_style"),
                )
        return canvas.convert("RGB")
