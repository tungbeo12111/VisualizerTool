"""Template 2: TikTok / Shorts / Reels Vertical Pulse (9:16)."""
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
    find_active_block,
    make_blurred_background,
    make_glowing_title_stamp,
    make_square_album_card,
)
from app.templates.text_effects import TextStyleConfig, render_styled_lyrics_block


class TikTokVerticalPulseTemplate(VisualizerTemplate):
    template_id = "tiktok_vertical_pulse"
    display_name_vi = "TikTok / Shorts Khung Dọc (9:16)"
    aspect_ratio = "9:16"
    default_resolution = (1080, 1920)
    description_vi = (
        "Bố cục dọc 9:16 tối ưu cho TikTok, Reels & YouTube Shorts: tiêu đề phát sáng ở đỉnh, "
        "thẻ ảnh + sóng nhạc đối xứng ở giữa và cụm Karaoke cỡ lớn ở nửa dưới."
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
        bg = make_blurred_background(cover_image, width, height, darken=0.48).convert("RGBA")
        card_size = int(width * 0.56)
        card_stamp = make_square_album_card(
            cover_image,
            card_size,
            title=lyrics.title,
            artist=lyrics.artist,
            remix_tag=lyrics.remix_tag,
            credit_tag=lyrics.credit_tag,
        )
        card_pad = (card_stamp.size[0] - card_size) // 2

        safe_w = int(width * 0.86)
        title_stamp, _ = make_glowing_title_stamp(
            width=safe_w,
            title=lyrics.title,
            artist=lyrics.artist,
            show_lyrics_label=False,
            theme=theme,
            title_size=max(30, int(width * 0.078)),
            artist_size=max(16, int(width * 0.033)),
            script_size=20,
            center_align=True,
        )

        return {
            "width": width,
            "height": height,
            "bg": bg,
            "card_stamp": card_stamp,
            "card_size": card_size,
            "card_pad": card_pad,
            "safe_w": safe_w,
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
        draw_bokeh_particles(canvas, time_sec, bass, count=48)

        safe_x = (w - ctx["safe_w"]) // 2
        canvas.alpha_composite(ctx["title_stamp"], (safe_x - 24, int(h * 0.11)))

        card_size = ctx["card_size"]
        card_pad = ctx["card_pad"]
        card_left = (w - card_size) // 2
        card_right = card_left + card_size
        card_top = int(h * 0.27) if not lyrics.is_instrumental else int(h * 0.34)

        max_wing_w = int(w * 0.175 * (1.0 + 0.08 * bass))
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

        if not lyrics.is_instrumental:
            active_blk, has_more = find_active_block(lyrics, time_sec)
            if active_blk is not None:
                render_styled_lyrics_block(
                    canvas,
                    block=active_blk,
                    has_more=has_more,
                    time_sec=time_sec,
                    bass_val=bass,
                    default_x_left=safe_x,
                    default_y_top=card_top + card_size + int(h * 0.055),
                    default_max_width=ctx["safe_w"],
                    base_preferred_font_size=max(18, int(w * 0.038)),
                    base_line_gap=max(28, int(h * 0.036)),
                    default_center_align=True,
                    style=ctx.get("text_style"),
                )

        return canvas.convert("RGB")
