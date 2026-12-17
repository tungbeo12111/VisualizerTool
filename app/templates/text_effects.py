"""Customizable lyric text styling, positioning, and 5 animated karaoke text effects."""
from __future__ import annotations

from dataclasses import dataclass
import math

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from app.core.lyrics_schema import LyricBlock, LyricLine
from app.templates.base_template import (
    compute_line_wipe_px,
    ease_out_cubic,
    fit_font_for_width,
    load_font,
    measure_text_width,
)

TEXT_EFFECTS: tuple[tuple[str, str], ...] = (
    ("karaoke_wipe", "1. Quét Sáng Karaoke Mượt (Chuẩn MV)"),
    ("neon_word_pop", "2. Bật Sáng & Phóng Nhịp Từng Từ (TikTok Pop)"),
    ("box_highlight", "3. Hộp Pill Nổi Bật Từ Đang Hát (Modern Reels)"),
    ("wave_bounce", "4. Sóng Chữ Lượn Nhịp Bass (3D Wave)"),
    ("typewriter_spark", "5. Gõ Chữ Phát Sáng & Vệt Sao (Typewriter)"),
)

POSITION_PRESETS: tuple[tuple[str, str], ...] = (
    ("template_default", "Mặc định chuẩn theo Mẫu"),
    ("bottom_center", "Giữa Dưới (Chuẩn Phụ Đề / MV)"),
    ("center", "Chính Giữa Màn Hình"),
    ("top_center", "Giữa Trên"),
    ("right_panel", "Khung Bên Phải"),
    ("left_panel", "Khung Bên Trái"),
)


def parse_hex_color(hex_str: str, fallback: tuple[int, int, int] = (255, 255, 255)) -> tuple[int, int, int]:
    s = str(hex_str or "").strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) == 6:
        try:
            return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
        except ValueError:
            return fallback
    return fallback


def rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"


@dataclass(frozen=True)
class TextStyleConfig:
    effect_id: str = "karaoke_wipe"
    font_scale: float = 1.0  # 0.50 .. 2.20
    active_color: tuple[int, int, int] = (255, 255, 255)
    inactive_color: tuple[int, int, int] = (210, 222, 238)
    stroke_width: int = 2
    position_preset: str = "template_default"
    offset_x_pct: float = 0.0  # -50.0 .. +50.0 (% of canvas width)
    offset_y_pct: float = 0.0  # -50.0 .. +50.0 (% of canvas height)
    sync_offset_ms: int = 0    # -1500 .. +1500 ms (- = lyrics earlier, + = lyrics later)


def resolve_lyrics_placement(
    canvas_size: tuple[int, int],
    *,
    default_x_left: int,
    default_y_top: int,
    default_max_width: int,
    default_center_align: bool,
    style: TextStyleConfig,
) -> tuple[int, int, int, bool]:
    w, h = canvas_size
    preset = style.position_preset or "template_default"

    if preset == "bottom_center":
        max_w = int(w * 0.86)
        x_left = (w - max_w) // 2
        y_top = int(h * 0.70)
        center = True
    elif preset == "center":
        max_w = int(w * 0.86)
        x_left = (w - max_w) // 2
        y_top = int(h * 0.42)
        center = True
    elif preset == "top_center":
        max_w = int(w * 0.86)
        x_left = (w - max_w) // 2
        y_top = int(h * 0.11)
        center = True
    elif preset == "right_panel":
        x_left = int(w * 0.49)
        max_w = int(w * 0.46)
        y_top = int(h * 0.36)
        center = False
    elif preset == "left_panel":
        x_left = int(w * 0.05)
        max_w = int(w * 0.46)
        y_top = int(h * 0.36)
        center = False
    else:
        x_left = default_x_left
        y_top = default_y_top
        max_w = default_max_width
        center = default_center_align

    dx = int(round((style.offset_x_pct / 100.0) * w))
    dy = int(round((style.offset_y_pct / 100.0) * h))
    x_final = max(8, min(w - 60, x_left + dx))
    y_final = max(8, min(h - 40, y_top + dy))
    # Keep max_w within right screen boundary unless intentionally shifted
    usable_max_w = max(120, min(max_w, w - x_final - 12)) if not center else max_w
    return x_final, y_final, usable_max_w, center


def _contrast_ink(bg_rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    lum = 0.299 * bg_rgb[0] + 0.587 * bg_rgb[1] + 0.114 * bg_rgb[2]
    return (12, 18, 30) if lum > 150 else (255, 255, 255)


def _line_tokens_with_timings(line: LyricLine) -> list[tuple[str, float, float]]:
    if line.words:
        return [(w.text, w.start, w.end) for w in line.words if w.text]
    toks = [t for t in line.text.split() if t]
    if not toks:
        return []
    span = max(0.15, line.end_sec - line.start_sec)
    step = span / len(toks)
    return [(tok, line.start_sec + i * step, line.start_sec + (i + 1) * step) for i, tok in enumerate(toks)]


def render_styled_lyrics_block(
    canvas: Image.Image,
    *,
    block: LyricBlock,
    has_more: bool,
    time_sec: float,
    bass_val: float = 0.0,
    default_x_left: int,
    default_y_top: int,
    default_max_width: int,
    base_preferred_font_size: int,
    base_line_gap: int,
    default_center_align: bool = False,
    style: TextStyleConfig | None = None,
) -> None:
    cfg = style or TextStyleConfig()
    enter_progress = ease_out_cubic((time_sec - max(0.0, block.start_sec - 0.25)) / 0.35)
    exit_progress = ease_out_cubic((block.end_sec + 0.30 - time_sec) / 0.35) if time_sec > block.end_sec - 0.05 else 1.0
    vis_progress = min(enter_progress, exit_progress)
    if vis_progress <= 0.01:
        return

    x_left, y_top, max_width, center_align = resolve_lyrics_placement(
        canvas.size,
        default_x_left=default_x_left,
        default_y_top=default_y_top,
        default_max_width=default_max_width,
        default_center_align=default_center_align,
        style=cfg,
    )

    scale = max(0.45, min(2.40, float(cfg.font_scale or 1.0)))
    preferred_font_size = max(12, int(round(base_preferred_font_size * scale)))
    line_gap = max(18, int(round(base_line_gap * max(0.75, scale * 0.96))))
    stroke_w = max(0, int(cfg.stroke_width))
    stroke_col = (8, 12, 22, int(205 * vis_progress))

    slide_offset = int((1.0 - enter_progress) * max(24, int(max_width * 0.07)))
    act_r, act_g, act_b = cfg.active_color
    inact_r, inact_g, inact_b = cfg.inactive_color
    dim_alpha = int(125 * vis_progress)
    lit_alpha = int(255 * vis_progress)

    w_canvas, h_canvas = canvas.size
    effect = cfg.effect_id

    if effect == "karaoke_wipe":
        _draw_effect_karaoke_wipe(
            canvas,
            block=block,
            time_sec=time_sec,
            x_left=x_left,
            y_top=y_top,
            max_width=max_width,
            preferred_font_size=preferred_font_size,
            line_gap=line_gap,
            center_align=center_align,
            slide_offset=slide_offset,
            active_rgba=(act_r, act_g, act_b, lit_alpha),
            inactive_rgba=(inact_r, inact_g, inact_b, dim_alpha),
            stroke_w=stroke_w,
            stroke_col=stroke_col,
        )
    elif effect == "neon_word_pop":
        _draw_effect_neon_word_pop(
            canvas,
            block=block,
            time_sec=time_sec,
            x_left=x_left,
            y_top=y_top,
            max_width=max_width,
            preferred_font_size=preferred_font_size,
            line_gap=line_gap,
            center_align=center_align,
            slide_offset=slide_offset,
            active_rgb=cfg.active_color,
            lit_alpha=lit_alpha,
            inactive_rgba=(inact_r, inact_g, inact_b, dim_alpha),
            stroke_w=stroke_w,
            stroke_col=stroke_col,
        )
    elif effect == "box_highlight":
        _draw_effect_box_highlight(
            canvas,
            block=block,
            time_sec=time_sec,
            x_left=x_left,
            y_top=y_top,
            max_width=max_width,
            preferred_font_size=preferred_font_size,
            line_gap=line_gap,
            center_align=center_align,
            slide_offset=slide_offset,
            active_rgb=cfg.active_color,
            lit_alpha=lit_alpha,
            inactive_rgba=(inact_r, inact_g, inact_b, dim_alpha),
            stroke_w=stroke_w,
            stroke_col=stroke_col,
        )
    elif effect == "wave_bounce":
        _draw_effect_wave_bounce(
            canvas,
            block=block,
            time_sec=time_sec,
            bass_val=bass_val,
            x_left=x_left,
            y_top=y_top,
            max_width=max_width,
            preferred_font_size=preferred_font_size,
            line_gap=line_gap,
            center_align=center_align,
            slide_offset=slide_offset,
            active_rgba=(act_r, act_g, act_b, lit_alpha),
            inactive_rgba=(inact_r, inact_g, inact_b, dim_alpha),
            stroke_w=stroke_w,
            stroke_col=stroke_col,
        )
    else:  # typewriter_spark
        _draw_effect_typewriter_spark(
            canvas,
            block=block,
            time_sec=time_sec,
            x_left=x_left,
            y_top=y_top,
            max_width=max_width,
            preferred_font_size=preferred_font_size,
            line_gap=line_gap,
            center_align=center_align,
            slide_offset=slide_offset,
            active_rgb=cfg.active_color,
            lit_alpha=lit_alpha,
            inactive_rgba=(inact_r, inact_g, inact_b, int(42 * enter_progress)),
            stroke_w=stroke_w,
            stroke_col=stroke_col,
        )

    if has_more:
        dots_layer = Image.new("RGBA", (w_canvas, h_canvas), (0, 0, 0, 0))
        d_draw = ImageDraw.Draw(dots_layer)
        f_dots = load_font("body", max(13, int(preferred_font_size * 0.82)))
        dots_y = y_top + len(block.lines) * line_gap - int(line_gap * 0.15)
        dots_x = int(x_left + max_width / 2 - 10) if center_align else x_left
        d_draw.text(
            (dots_x + slide_offset, dots_y),
            "...",
            font=f_dots,
            fill=(inact_r, inact_g, inact_b, int(145 * enter_progress)),
        )
        canvas.alpha_composite(dots_layer)


def _draw_effect_karaoke_wipe(
    canvas: Image.Image,
    *,
    block: LyricBlock,
    time_sec: float,
    x_left: int,
    y_top: int,
    max_width: int,
    preferred_font_size: int,
    line_gap: int,
    center_align: bool,
    slide_offset: int,
    active_rgba: tuple[int, int, int, int],
    inactive_rgba: tuple[int, int, int, int],
    stroke_w: int,
    stroke_col: tuple[int, int, int, int],
) -> None:
    w_canvas, h_canvas = canvas.size
    dim_layer = Image.new("RGBA", (w_canvas, h_canvas), (0, 0, 0, 0))
    lit_layer = Image.new("RGBA", (w_canvas, h_canvas), (0, 0, 0, 0))
    dim_draw = ImageDraw.Draw(dim_layer)

    cur_y = y_top
    for line in block.lines:
        fnt = fit_font_for_width(line.text, role="body", max_width=max_width, preferred_size=preferred_font_size)
        line_w = measure_text_width(line.text, fnt)
        draw_x = (int(x_left + (max_width - line_w) / 2) if center_align else x_left) + slide_offset

        dim_draw.text(
            (draw_x, cur_y),
            line.text,
            font=fnt,
            fill=inactive_rgba,
            stroke_width=stroke_w,
            stroke_fill=stroke_col,
        )

        wipe_px = int(round(compute_line_wipe_px(line, fnt, time_sec)))
        if wipe_px > 0:
            pad_g = 6
            strip_w = max(1, min(w_canvas - max(0, draw_x - pad_g), wipe_px + pad_g))
            line_h = int(preferred_font_size * 1.75) + pad_g * 2
            strip = Image.new("RGBA", (strip_w, line_h), (0, 0, 0, 0))
            ImageDraw.Draw(strip).text(
                (pad_g, pad_g),
                line.text,
                font=fnt,
                fill=active_rgba,
                stroke_width=stroke_w,
                stroke_fill=stroke_col,
            )
            pos_x = draw_x - pad_g
            pos_y = cur_y - pad_g
            if pos_x < w_canvas and pos_y < h_canvas:
                lit_layer.alpha_composite(strip, (max(0, pos_x), max(0, pos_y)))

        cur_y += line_gap

    canvas.alpha_composite(dim_layer)
    canvas.alpha_composite(lit_layer)


def _draw_effect_neon_word_pop(
    canvas: Image.Image,
    *,
    block: LyricBlock,
    time_sec: float,
    x_left: int,
    y_top: int,
    max_width: int,
    preferred_font_size: int,
    line_gap: int,
    center_align: bool,
    slide_offset: int,
    active_rgb: tuple[int, int, int],
    lit_alpha: int,
    inactive_rgba: tuple[int, int, int, int],
    stroke_w: int,
    stroke_col: tuple[int, int, int, int],
) -> None:
    w_canvas, h_canvas = canvas.size
    base_layer = Image.new("RGBA", (w_canvas, h_canvas), (0, 0, 0, 0))
    glow_layer = Image.new("RGBA", (w_canvas, h_canvas), (0, 0, 0, 0))
    pop_layer = Image.new("RGBA", (w_canvas, h_canvas), (0, 0, 0, 0))

    b_draw = ImageDraw.Draw(base_layer)
    g_draw = ImageDraw.Draw(glow_layer)
    p_draw = ImageDraw.Draw(pop_layer)

    cur_y = y_top
    for line in block.lines:
        fnt = fit_font_for_width(line.text, role="body", max_width=max_width, preferred_size=preferred_font_size)
        base_size = getattr(fnt, "size", preferred_font_size)
        space_w = measure_text_width(" ", fnt)
        tokens = _line_tokens_with_timings(line)
        line_w = measure_text_width(line.text, fnt)
        cursor_x = (x_left + (max_width - line_w) / 2.0 if center_align else float(x_left)) + slide_offset

        for tok, ws, we in tokens:
            tw = measure_text_width(tok, fnt)
            if ws <= time_sec <= we + 0.06:
                prog = max(0.0, min(1.0, (time_sec - ws) / max(0.04, (we - ws) + 0.06)))
                pop_factor = 1.0 + 0.22 * math.sin(math.pi * prog)
                pop_font = load_font("body", max(10, int(round(base_size * pop_factor))))
                pw = measure_text_width(tok, pop_font)
                px = int(round(cursor_x - (pw - tw) / 2.0))
                py = int(round(cur_y - (pop_factor - 1.0) * base_size * 0.65))
                g_draw.text((px, py), tok, font=pop_font, fill=(*active_rgb, lit_alpha))
                p_draw.text(
                    (px, py),
                    tok,
                    font=pop_font,
                    fill=(255, 255, 255, lit_alpha),
                    stroke_width=stroke_w,
                    stroke_fill=(*active_rgb, lit_alpha),
                )
            elif time_sec > we:
                b_draw.text(
                    (int(round(cursor_x)), cur_y),
                    tok,
                    font=fnt,
                    fill=(*active_rgb, lit_alpha),
                    stroke_width=stroke_w,
                    stroke_fill=stroke_col,
                )
            else:
                b_draw.text(
                    (int(round(cursor_x)), cur_y),
                    tok,
                    font=fnt,
                    fill=inactive_rgba,
                    stroke_width=stroke_w,
                    stroke_fill=stroke_col,
                )
            cursor_x += tw + space_w

        cur_y += line_gap

    glow_blurred = glow_layer.filter(ImageFilter.GaussianBlur(radius=max(6, preferred_font_size // 4)))
    canvas.alpha_composite(base_layer)
    canvas.alpha_composite(glow_blurred)
    canvas.alpha_composite(glow_blurred)
    canvas.alpha_composite(pop_layer)


def _draw_effect_box_highlight(
    canvas: Image.Image,
    *,
    block: LyricBlock,
    time_sec: float,
    x_left: int,
    y_top: int,
    max_width: int,
    preferred_font_size: int,
    line_gap: int,
    center_align: bool,
    slide_offset: int,
    active_rgb: tuple[int, int, int],
    lit_alpha: int,
    inactive_rgba: tuple[int, int, int, int],
    stroke_w: int,
    stroke_col: tuple[int, int, int, int],
) -> None:
    w_canvas, h_canvas = canvas.size
    layer = Image.new("RGBA", (w_canvas, h_canvas), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    pill_ink = _contrast_ink(active_rgb)

    cur_y = y_top
    for line in block.lines:
        fnt = fit_font_for_width(line.text, role="body", max_width=max_width, preferred_size=preferred_font_size)
        base_size = getattr(fnt, "size", preferred_font_size)
        space_w = measure_text_width(" ", fnt)
        tokens = _line_tokens_with_timings(line)
        line_w = measure_text_width(line.text, fnt)
        cursor_x = (x_left + (max_width - line_w) / 2.0 if center_align else float(x_left)) + slide_offset

        for tok, ws, we in tokens:
            tw = measure_text_width(tok, fnt)
            ix = int(round(cursor_x))
            if ws <= time_sec <= we + 0.05:
                pad_x = max(6, int(base_size * 0.24))
                pad_y = max(3, int(base_size * 0.14))
                bbox = fnt.getbbox(tok)
                box_top = cur_y + bbox[1] - pad_y
                box_bot = cur_y + bbox[3] + pad_y
                draw.rounded_rectangle(
                    (ix - pad_x, box_top, int(round(cursor_x + tw)) + pad_x, box_bot),
                    radius=max(6, int(base_size * 0.28)),
                    fill=(*active_rgb, lit_alpha),
                )
                draw.text((ix, cur_y), tok, font=fnt, fill=(*pill_ink, lit_alpha))
            elif time_sec > we:
                draw.text(
                    (ix, cur_y),
                    tok,
                    font=fnt,
                    fill=(*active_rgb, lit_alpha),
                    stroke_width=stroke_w,
                    stroke_fill=stroke_col,
                )
            else:
                draw.text(
                    (ix, cur_y),
                    tok,
                    font=fnt,
                    fill=inactive_rgba,
                    stroke_width=stroke_w,
                    stroke_fill=stroke_col,
                )
            cursor_x += tw + space_w

        cur_y += line_gap

    canvas.alpha_composite(layer)


def _draw_effect_wave_bounce(
    canvas: Image.Image,
    *,
    block: LyricBlock,
    time_sec: float,
    bass_val: float,
    x_left: int,
    y_top: int,
    max_width: int,
    preferred_font_size: int,
    line_gap: int,
    center_align: bool,
    slide_offset: int,
    active_rgba: tuple[int, int, int, int],
    inactive_rgba: tuple[int, int, int, int],
    stroke_w: int,
    stroke_col: tuple[int, int, int, int],
) -> None:
    w_canvas, h_canvas = canvas.size
    layer = Image.new("RGBA", (w_canvas, h_canvas), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    amp = (3.5 + 5.5 * bass_val) * (preferred_font_size / 28.0)

    cur_y = y_top
    for line_idx, line in enumerate(block.lines):
        fnt = fit_font_for_width(line.text, role="body", max_width=max_width, preferred_size=preferred_font_size)
        space_w = measure_text_width(" ", fnt)
        tokens = _line_tokens_with_timings(line)
        line_w = measure_text_width(line.text, fnt)
        cursor_x = (x_left + (max_width - line_w) / 2.0 if center_align else float(x_left)) + slide_offset
        line_active = line.start_sec - 0.15 <= time_sec <= line.end_sec + 0.35

        for w_idx, (tok, ws, we) in enumerate(tokens):
            tw = measure_text_width(tok, fnt)
            dy = (
                int(round(math.sin(time_sec * 6.8 - w_idx * 0.75 + line_idx) * amp))
                if line_active
                else 0
            )
            ix = int(round(cursor_x))
            iy = cur_y + dy
            col = active_rgba if time_sec >= ws else inactive_rgba
            # 3D depth shadow
            draw.text((ix + 2, iy + 3), tok, font=fnt, fill=(0, 0, 0, 165))
            draw.text(
                (ix, iy),
                tok,
                font=fnt,
                fill=col,
                stroke_width=stroke_w,
                stroke_fill=stroke_col,
            )
            cursor_x += tw + space_w

        cur_y += line_gap

    canvas.alpha_composite(layer)


def _draw_effect_typewriter_spark(
    canvas: Image.Image,
    *,
    block: LyricBlock,
    time_sec: float,
    x_left: int,
    y_top: int,
    max_width: int,
    preferred_font_size: int,
    line_gap: int,
    center_align: bool,
    slide_offset: int,
    active_rgb: tuple[int, int, int],
    lit_alpha: int,
    inactive_rgba: tuple[int, int, int, int],
    stroke_w: int,
    stroke_col: tuple[int, int, int, int],
) -> None:
    w_canvas, h_canvas = canvas.size
    ghost_layer = Image.new("RGBA", (w_canvas, h_canvas), (0, 0, 0, 0))
    lit_layer = Image.new("RGBA", (w_canvas, h_canvas), (0, 0, 0, 0))
    spark_layer = Image.new("RGBA", (w_canvas, h_canvas), (0, 0, 0, 0))
    g_draw = ImageDraw.Draw(ghost_layer)
    s_draw = ImageDraw.Draw(spark_layer)

    cur_y = y_top
    for line in block.lines:
        fnt = fit_font_for_width(line.text, role="body", max_width=max_width, preferred_size=preferred_font_size)
        base_size = getattr(fnt, "size", preferred_font_size)
        line_w = measure_text_width(line.text, fnt)
        draw_x = (int(x_left + (max_width - line_w) / 2) if center_align else x_left) + slide_offset

        # Subtle ghost guide
        g_draw.text((draw_x, cur_y), line.text, font=fnt, fill=inactive_rgba)

        wipe_px = int(round(compute_line_wipe_px(line, fnt, time_sec)))
        if wipe_px > 0:
            pad_g = 6
            strip_w = max(1, min(w_canvas - max(0, draw_x - pad_g), wipe_px + pad_g))
            line_h = int(preferred_font_size * 1.75) + pad_g * 2
            strip = Image.new("RGBA", (strip_w, line_h), (0, 0, 0, 0))
            ImageDraw.Draw(strip).text(
                (pad_g, pad_g),
                line.text,
                font=fnt,
                fill=(*active_rgb, lit_alpha),
                stroke_width=stroke_w,
                stroke_fill=stroke_col,
            )
            lit_layer.alpha_composite(strip, (max(0, draw_x - pad_g), max(0, cur_y - pad_g)))

            # Glowing typewriter cursor & spark orb while actively typing this line
            if line.start_sec <= time_sec <= line.end_sec:
                cx = min(w_canvas - 8, draw_x + wipe_px)
                cy_top = cur_y + int(base_size * 0.12)
                cy_bot = cur_y + int(base_size * 1.15)
                s_draw.rounded_rectangle(
                    (cx - 2, cy_top, cx + 3, cy_bot),
                    radius=2,
                    fill=(255, 255, 255, lit_alpha),
                )
                orb_r = max(5, int(base_size * 0.26))
                cy_mid = (cy_top + cy_bot) // 2
                s_draw.ellipse(
                    (cx - orb_r, cy_mid - orb_r, cx + orb_r, cy_mid + orb_r),
                    fill=(*active_rgb, int(lit_alpha * 0.85)),
                )

        cur_y += line_gap

    spark_glow = spark_layer.filter(ImageFilter.GaussianBlur(radius=4))
    canvas.alpha_composite(ghost_layer)
    canvas.alpha_composite(lit_layer)
    canvas.alpha_composite(spark_glow)
    canvas.alpha_composite(spark_layer)
