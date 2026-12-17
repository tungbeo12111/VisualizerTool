"""Template 1: Supercar Dual-Wing Karaoke (16:9) — Exact match to sample video a.mp4."""
from __future__ import annotations

from typing import Any

from PIL import Image

from app.audio.spectrum_analyzer import AudioSpectrumData
from app.core.lyrics_schema import LyricsDocument
from app.templates.base_template import (
    ThemePalette,
    VisualizerTemplate,
    draw_bokeh_particles,
    draw_dual_wing_spectrum,
    ease_in_out_cubic,
    find_active_block,
    make_blurred_background,
    make_glowing_title_stamp,
    make_square_album_card,
)
from app.templates.text_effects import TextStyleConfig, render_styled_lyrics_block


class SupercarDualWingTemplate(VisualizerTemplate):
    template_id = "supercar_dual_wing"
    display_name_vi = "Supercar Sóng Đôi & Karaoke (16:9 Chuẩn Mẫu)"
    aspect_ratio = "16:9"
    default_resolution = (1920, 1080)
    description_vi = (
        "Khung ảnh vuông + 2 cánh sóng nhạc gradient viền trắng ở giữa đoạn Intro, "
        "trượt mượt sang trái khi vào lời kèm chữ tiêu đề phát sáng và Karaoke 4 dòng."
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
        card_size = int(height * 0.54)
        card_stamp = make_square_album_card(
            cover_image,
            card_size,
            title=lyrics.title,
            artist=lyrics.artist,
            remix_tag=lyrics.remix_tag,
            credit_tag=lyrics.credit_tag,
        )
        card_pad = (card_stamp.size[0] - card_size) // 2

        right_x = int(width * 0.505)
        right_max_w = int(width * 0.945) - right_x

        title_stamp, lyrics_y_offset = make_glowing_title_stamp(
            width=right_max_w,
            title=lyrics.title,
            artist=lyrics.artist,
            show_lyrics_label=not lyrics.is_instrumental,
            theme=theme,
            title_size=max(32, int(height * 0.082)),
            artist_size=max(15, int(height * 0.026)),
            script_size=max(16, int(height * 0.030)),
            center_align=False,
        )

        return {
            "width": width,
            "height": height,
            "bg": bg,
            "card_stamp": card_stamp,
            "card_size": card_size,
            "card_pad": card_pad,
            "lyrics": lyrics,
            "spectrum": spectrum,
            "theme": theme,
            "right_x": right_x,
            "right_max_w": right_max_w,
            "title_stamp": title_stamp,
            "lyrics_y_offset": lyrics_y_offset,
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
        draw_bokeh_particles(canvas, time_sec, bass, count=56)

        # Slide transition from center (0.50 * W) to left stage (0.268 * W) near intro_end_sec,
        # and slide smoothly back to center after all lyrics finish (outro)
        if lyrics.is_instrumental or not lyrics.blocks:
            slide_t = 0.0
        else:
            slide_start = max(0.0, lyrics.intro_end_sec - 0.45)
            enter_t = ease_in_out_cubic((time_sec - slide_start) / 0.85)
            outro_start = lyrics.blocks[-1].end_sec + 0.45
            if time_sec > outro_start:
                return_t = 1.0 - ease_in_out_cubic((time_sec - outro_start) / 0.95)
                slide_t = min(enter_t, return_t)
            else:
                slide_t = enter_t

        center_cx = w * 0.50
        left_cx = w * 0.268
        card_cx = int(round(center_cx + (left_cx - center_cx) * slide_t))
        card_cy = int(round(h * 0.50))

        card_size = ctx["card_size"]
        card_pad = ctx["card_pad"]
        card_left = card_cx - card_size // 2
        card_right = card_left + card_size
        card_top = card_cy - card_size // 2

        max_wing_w = int(w * 0.082 * (1.0 + 0.08 * bass))
        draw_dual_wing_spectrum(
            canvas,
            card_left=card_left,
            card_right=card_right,
            card_top=card_top,
            card_height=card_size,
            band_values=bands,
            theme=theme,
            max_wing_width=max_wing_w,
        )

        canvas.alpha_composite(ctx["card_stamp"], (card_left - card_pad, card_top - card_pad))

        # Right panel: Title glow + Karaoke 4-line block once slide begins
        if slide_t > 0.08 and not lyrics.is_instrumental:
            title_stamp: Image.Image = ctx["title_stamp"]
            panel_top = card_top - int(h * 0.015)
            right_x = ctx["right_x"]

            if slide_t < 0.99:
                faded = title_stamp.copy()
                alpha_ch = faded.getchannel("A").point(lambda a: int(a * slide_t))
                faded.putalpha(alpha_ch)
                canvas.alpha_composite(faded, (right_x - 24, panel_top - 24))
            else:
                canvas.alpha_composite(title_stamp, (right_x - 24, panel_top - 24))

            active_blk, has_more = find_active_block(lyrics, time_sec)
            if active_blk is not None:
                lyrics_top = panel_top + ctx["lyrics_y_offset"] + int(h * 0.018)
                render_styled_lyrics_block(
                    canvas,
                    block=active_blk,
                    has_more=has_more,
                    time_sec=time_sec,
                    bass_val=bass,
                    default_x_left=right_x,
                    default_y_top=lyrics_top,
                    default_max_width=ctx["right_max_w"],
                    base_preferred_font_size=max(16, int(h * 0.027)),
                    base_line_gap=max(24, int(h * 0.048)),
                    default_center_align=False,
                    style=ctx.get("text_style"),
                )

        return canvas.convert("RGB")
