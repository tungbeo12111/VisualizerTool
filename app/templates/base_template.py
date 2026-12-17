"""Shared graphics helpers, color themes, font auto-fitting, and base template class."""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from app.audio.spectrum_analyzer import AudioSpectrumData
from app.core.lyrics_schema import LyricBlock, LyricLine, LyricsDocument
from app.runtime_paths import assets_path


@dataclass(frozen=True)
class ThemePalette:
    id: str
    name_vi: str
    # Top -> Upper-Mid -> Lower-Mid -> Bottom RGB colors for spectrum wings
    wing_stops: tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]
    title_fill: tuple[int, int, int]
    title_glow: tuple[int, int, int]
    accent_rgb: tuple[int, int, int]
    default_artwork: str


THEME_PRESETS: dict[str, ThemePalette] = {
    "sunset_rainbow": ThemePalette(
        id="sunset_rainbow",
        name_vi="Cam Vàng Cầu Vồng (Chuẩn Mẫu Super Car)",
        wing_stops=((255, 102, 18), (255, 214, 24), (162, 255, 68), (24, 208, 255)),
        title_fill=(255, 212, 140),
        title_glow=(255, 136, 28),
        accent_rgb=(255, 174, 66),
        default_artwork="neon_wave.png",
    ),
    "cyber_neon": ThemePalette(
        id="cyber_neon",
        name_vi="Tím Hồng Cyberpunk",
        wing_stops=((255, 42, 133), (178, 76, 255), (58, 134, 255), (0, 245, 212)),
        title_fill=(255, 214, 248),
        title_glow=(236, 56, 188),
        accent_rgb=(0, 245, 212),
        default_artwork="cyber_violet.png",
    ),
    "emerald_gold": ThemePalette(
        id="emerald_gold",
        name_vi="Vàng Hoàng Kim & Ngọc Lục Bảo",
        wing_stops=((255, 209, 102), (244, 162, 97), (6, 214, 160), (17, 138, 178)),
        title_fill=(255, 236, 179),
        title_glow=(244, 162, 48),
        accent_rgb=(6, 214, 160),
        default_artwork="sunset_gold.png",
    ),
}

_FONT_CACHE: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}


def ease_in_out_cubic(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return 4.0 * x * x * x if x < 0.5 else 1.0 - ((-2.0 * x + 2.0) ** 3) / 2.0


def ease_out_cubic(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return 1.0 - ((1.0 - x) ** 3)


def load_font(role: str, size: int) -> ImageFont.FreeTypeFont:
    size = max(8, int(size))
    key = (role, size)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]

    fonts_dir = Path(assets_path("fonts"))
    win_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"

    role_candidates = {
        "display": [fonts_dir / "display_bold.ttf", win_fonts / "segoeuib.ttf", win_fonts / "arialbd.ttf"],
        "body": [fonts_dir / "body_bold.ttf", win_fonts / "segoeuib.ttf", win_fonts / "arialbd.ttf"],
        "script": [fonts_dir / "script_bold.ttf", win_fonts / "segoeprb.ttf", win_fonts / "segoeuib.ttf"],
    }
    for cand in role_candidates.get(role, role_candidates["body"]):
        if cand.is_file():
            try:
                fnt = ImageFont.truetype(str(cand), size=size)
                _FONT_CACHE[key] = fnt
                return fnt
            except Exception:
                continue
    fnt = ImageFont.load_default()
    _FONT_CACHE[key] = fnt  # type: ignore
    return fnt  # type: ignore


def measure_text_width(text: str, font: ImageFont.FreeTypeFont) -> float:
    if not text:
        return 0.0
    if hasattr(font, "getlength"):
        return float(font.getlength(text))
    bbox = font.getbbox(text)
    return float(bbox[2] - bbox[0])


def fit_font_for_width(
    text: str,
    *,
    role: str,
    max_width: int,
    preferred_size: int,
    min_size: int = 8,
) -> ImageFont.FreeTypeFont:
    floor_size = min(8, min_size)
    fnt = load_font(role, preferred_size)
    w = measure_text_width(text, fnt)
    if w <= max_width or w <= 1.0:
        return fnt
    scaled = int(preferred_size * (max_width / w) * 0.97)
    size = max(floor_size, min(preferred_size, scaled))
    while size > floor_size:
        fnt = load_font(role, size)
        if measure_text_width(text, fnt) <= max_width:
            return fnt
        size -= 1
    return load_font(role, floor_size)


def build_gradient_lut(stops: tuple[tuple[int, int, int], ...], n_rows: int) -> np.ndarray:
    """Return (n_rows, 3) uint8 vertical gradient lookup table."""
    positions = np.linspace(0.0, 1.0, len(stops))
    target = np.linspace(0.0, 1.0, max(2, n_rows))
    stops_arr = np.array(stops, dtype=np.float32)
    out = np.empty((max(2, n_rows), 3), dtype=np.uint8)
    for c in range(3):
        out[:, c] = np.clip(np.interp(target, positions, stops_arr[:, c]), 0, 255).astype(np.uint8)
    return out


def make_blurred_background(cover_img: Image.Image, width: int, height: int, darken: float = 0.46) -> Image.Image:
    src_w, src_h = cover_img.size
    scale = max(width / max(1, src_w), height / max(1, src_h)) * 1.12
    nw, nh = max(width, int(src_w * scale)), max(height, int(src_h * scale))
    resized = cover_img.resize((nw, nh), Image.Resampling.BICUBIC)
    left = (nw - width) // 2
    top = (nh - height) // 2
    cropped = resized.crop((left, top, left + width, top + height))
    blurred = cropped.filter(ImageFilter.GaussianBlur(radius=max(18, int(min(width, height) * 0.038))))

    arr = np.asarray(blurred, dtype=np.float32) * (1.0 - darken)
    # Soft radial vignette
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    nx = (xx / max(1, width) - 0.5) * 2.0
    ny = (yy / max(1, height) - 0.5) * 2.0
    vig = np.clip(1.0 - 0.34 * (nx * nx + ny * ny), 0.52, 1.0)[..., None]
    arr = np.clip(arr * vig, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def make_square_album_card(
    cover_img: Image.Image,
    card_size: int,
    *,
    title: str,
    artist: str,
    remix_tag: str,
    credit_tag: str = "",
) -> Image.Image:
    """Pre-bake rounded square album art card with drop shadow, viewfinder corners, and bottom caption bar."""
    pad = max(18, int(card_size * 0.07))
    total = card_size + pad * 2
    radius = max(14, int(card_size * 0.045))

    # Drop shadow
    shadow = Image.new("RGBA", (total, total), (0, 0, 0, 0))
    s_draw = ImageDraw.Draw(shadow)
    s_draw.rounded_rectangle(
        (pad, pad + 6, pad + card_size, pad + card_size + 6),
        radius=radius,
        fill=(0, 0, 0, 155),
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=max(8, pad // 2)))

    # Center-crop cover to square
    cw, ch = cover_img.size
    side = min(cw, ch)
    sq = cover_img.crop(((cw - side) // 2, (ch - side) // 2, (cw + side) // 2, (ch + side) // 2))
    sq = sq.resize((card_size, card_size), Image.Resampling.LANCZOS).convert("RGBA")

    # Bottom dark gradient strip for card text
    grad_h = int(card_size * 0.24)
    grad_alpha = np.linspace(0, 215, grad_h, dtype=np.uint8)[:, None]
    grad_rgba = np.zeros((grad_h, card_size, 4), dtype=np.uint8)
    grad_rgba[..., 3] = np.repeat(grad_alpha, card_size, axis=1)
    sq.alpha_composite(Image.fromarray(grad_rgba, mode="RGBA"), (0, card_size - grad_h))

    c_draw = ImageDraw.Draw(sq)
    # Thin viewfinder corner brackets at top-left & top-right (matching a.mp4!)
    inset = max(14, int(card_size * 0.055))
    arm = max(20, int(card_size * 0.09))
    lw = max(2, card_size // 180)
    bracket_col = (255, 255, 255, 215)
    # Top-left
    c_draw.line([(inset, inset + arm), (inset, inset), (inset + arm, inset)], fill=bracket_col, width=lw)
    # Top-right
    c_draw.line(
        [(card_size - inset - arm, inset), (card_size - inset, inset), (card_size - inset, inset + arm)],
        fill=bracket_col,
        width=lw,
    )

    # Bottom card labels
    header_line = f"{title} - {artist}" if artist else title
    f_main = fit_font_for_width(
        header_line,
        role="body",
        max_width=int(card_size * 0.72),
        preferred_size=max(12, int(card_size * 0.042)),
        min_size=10,
    )
    f_sub = load_font("body", max(10, int(card_size * 0.030)))
    y_main = card_size - int(card_size * 0.115)
    c_draw.text((inset, y_main), header_line, font=f_main, fill=(255, 255, 255, 245))
    if remix_tag:
        c_draw.text((inset, y_main + int(card_size * 0.052)), remix_tag, font=f_sub, fill=(215, 225, 240, 215))

    if credit_tag:
        cw_txt = measure_text_width(credit_tag, f_sub)
        c_draw.text(
            (card_size - inset - cw_txt, y_main + int(card_size * 0.035)),
            credit_tag,
            font=f_sub,
            fill=(235, 240, 255, 210),
        )

    # Rounded mask + crisp border
    mask = Image.new("L", (card_size, card_size), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, card_size - 1, card_size - 1), radius=radius, fill=255)
    card_out = Image.new("RGBA", (total, total), (0, 0, 0, 0))
    card_out.alpha_composite(shadow, (0, 0))
    card_out.paste(sq, (pad, pad), mask)
    ImageDraw.Draw(card_out).rounded_rectangle(
        (pad, pad, pad + card_size - 1, pad + card_size - 1),
        radius=radius,
        outline=(255, 255, 255, 95),
        width=max(1, lw - 1),
    )
    return card_out


def draw_bokeh_particles(
    canvas: Image.Image,
    time_sec: float,
    bass_val: float,
    *,
    count: int = 58,
) -> None:
    """Deterministic floating snow/bokeh particles derived strictly from time_sec."""
    w, h = canvas.size
    rng = np.random.default_rng(20261215)
    x0 = rng.uniform(0.0, 1.0, count)
    y0 = rng.uniform(0.0, 1.0, count)
    vx = rng.uniform(-0.014, 0.018, count)
    vy = rng.uniform(-0.032, -0.009, count)
    radii = rng.uniform(1.6, 4.2, count) * (min(w, h) / 720.0)
    phases = rng.uniform(0.0, math.tau, count)

    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    boost = 1.0 + 0.25 * bass_val

    for i in range(count):
        px = ((x0[i] + vx[i] * time_sec + 0.008 * math.sin(time_sec * 1.1 + phases[i])) % 1.0) * w
        py = ((y0[i] + vy[i] * time_sec) % 1.0) * h
        twinkle = 0.55 + 0.45 * math.sin(time_sec * 2.3 + phases[i])
        alpha = int(min(215, (75 + 115 * twinkle) * boost))
        r = radii[i] * boost
        draw.ellipse((px - r, py - r, px + r, py + r), fill=(255, 255, 255, alpha))

    canvas.alpha_composite(overlay)


def draw_dual_wing_spectrum(
    canvas: Image.Image,
    *,
    card_left: int,
    card_right: int,
    card_top: int,
    card_height: int,
    band_values: np.ndarray,
    theme: ThemePalette,
    max_wing_width: int,
) -> None:
    """Draw left & right horizontal gradient spectrum bars + outer white contour & accent arcs."""
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    n_bars = len(band_values)
    inset_y = int(card_height * 0.03)
    usable_h = card_height - inset_y * 2
    step_y = usable_h / max(1, n_bars)
    bar_h = max(2, int(step_y * 0.68))
    lut = build_gradient_lut(theme.wing_stops, n_bars)

    # Mirror spectrum vertically so middle/upper-middle is energetic and top/bottom taper gracefully
    taper = np.sin(np.linspace(0.14, math.pi - 0.14, n_bars)) ** 0.75
    amps = np.clip(band_values * taper, 0.04, 1.0)
    lengths = (amps * max_wing_width).astype(np.float32)
    min_bar = max(6.0, max_wing_width * 0.10)
    lengths = np.maximum(lengths, min_bar)

    left_pts: list[tuple[float, float]] = []
    right_pts: list[tuple[float, float]] = []

    for i in range(n_bars):
        cy = card_top + inset_y + i * step_y + step_y * 0.5
        y0 = int(cy - bar_h / 2)
        y1 = y0 + bar_h
        r, g, b = int(lut[i, 0]), int(lut[i, 1]), int(lut[i, 2])
        bar_len = float(lengths[i])

        lx = card_left - bar_len
        rx = card_right + bar_len
        draw.rectangle((int(lx), y0, card_left - 2, y1), fill=(r, g, b, 228))
        draw.rectangle((card_right + 2, y0, int(rx), y1), fill=(r, g, b, 228))

        left_pts.append((lx - 3.0, cy))
        right_pts.append((rx + 3.0, cy))

    # Outer smooth white envelope contour hugging both wings
    contour_w = max(2, int(card_height / 155))
    top_anchor_l = (float(card_left - 2), float(card_top + inset_y * 0.5))
    bot_anchor_l = (float(card_left - 2), float(card_top + card_height - inset_y * 0.5))
    top_anchor_r = (float(card_right + 2), float(card_top + inset_y * 0.5))
    bot_anchor_r = (float(card_right + 2), float(card_top + card_height - inset_y * 0.5))

    draw.line([top_anchor_l, *left_pts, bot_anchor_l], fill=(255, 255, 255, 230), width=contour_w, joint="curve")
    draw.line([top_anchor_r, *right_pts, bot_anchor_r], fill=(255, 255, 255, 230), width=contour_w, joint="curve")

    # Signature outer offset white accent arcs at upper & lower shoulders (matching a.mp4!)
    offset_px = max(7.0, max_wing_width * 0.09)
    seg_len = max(6, n_bars // 5)
    for slice_obj in (slice(1, 1 + seg_len), slice(n_bars - 1 - seg_len, n_bars - 1)):
        sub_l = [(x - offset_px, y) for (x, y) in left_pts[slice_obj]]
        sub_r = [(x + offset_px, y) for (x, y) in right_pts[slice_obj]]
        if len(sub_l) >= 2:
            draw.line(sub_l, fill=(255, 255, 255, 195), width=contour_w, joint="curve")
            draw.line(sub_r, fill=(255, 255, 255, 195), width=contour_w, joint="curve")

    canvas.alpha_composite(overlay)


def find_active_block(lyrics: LyricsDocument, time_sec: float) -> tuple[LyricBlock | None, bool]:
    """Return (active_block, has_more_blocks_after) ONLY while singing is active; None during breaks/outro."""
    if lyrics.is_instrumental or not lyrics.blocks:
        return None, False
    for idx, blk in enumerate(lyrics.blocks):
        next_start = lyrics.blocks[idx + 1].start_sec if idx + 1 < len(lyrics.blocks) else float("inf")
        visible_end = min(next_start - 0.04, blk.end_sec + 0.30)
        if time_sec <= visible_end:
            if time_sec >= max(0.0, blk.start_sec - 0.25):
                has_immediate_next = (idx + 1 < len(lyrics.blocks)) and ((next_start - blk.end_sec) <= 3.0)
                return blk, has_immediate_next
            return None, False
    return None, False


def compute_line_wipe_px(line: LyricLine, font: ImageFont.FreeTypeFont, time_sec: float) -> float:
    """Compute exact horizontal pixel progress across a lyric line from word-level timestamps."""
    total_w = measure_text_width(line.text, font)
    if total_w <= 0.0 or time_sec < line.start_sec:
        return 0.0
    if time_sec >= line.end_sec or not line.words:
        if time_sec >= line.end_sec:
            return total_w + 4.0
        frac = (time_sec - line.start_sec) / max(0.05, line.end_sec - line.start_sec)
        return total_w * max(0.0, min(1.0, frac))

    prefix_tokens: list[str] = []
    for w in line.words:
        if time_sec >= w.end:
            prefix_tokens.append(w.text)
            continue
        prefix_str = (" ".join(prefix_tokens) + (" " if prefix_tokens else ""))
        prefix_px = measure_text_width(prefix_str, font)
        if time_sec <= w.start:
            return prefix_px
        word_px = measure_text_width(w.text, font)
        w_frac = (time_sec - w.start) / max(0.02, w.end - w.start)
        return prefix_px + word_px * max(0.0, min(1.0, w_frac))
    return total_w + 4.0


def draw_karaoke_block_4lines(
    canvas: Image.Image,
    *,
    block: LyricBlock,
    has_more: bool,
    time_sec: float,
    x_left: int,
    y_top: int,
    max_width: int,
    preferred_font_size: int,
    line_gap: int,
    center_align: bool = False,
) -> None:
    """Draw 4-line sliding karaoke block with auto-fit width and word-level bright wipe."""
    enter_progress = ease_out_cubic((time_sec - max(0.0, block.start_sec - 0.25)) / 0.35)
    exit_progress = ease_out_cubic((block.end_sec + 0.30 - time_sec) / 0.35) if time_sec > block.end_sec - 0.05 else 1.0
    vis_progress = min(enter_progress, exit_progress)
    if vis_progress <= 0.01:
        return

    slide_offset = int((1.0 - enter_progress) * max(28, int(max_width * 0.08)))
    alpha_scale = vis_progress

    w_canvas, h_canvas = canvas.size
    dim_layer = Image.new("RGBA", (w_canvas, h_canvas), (0, 0, 0, 0))
    lit_layer = Image.new("RGBA", (w_canvas, h_canvas), (0, 0, 0, 0))
    dim_draw = ImageDraw.Draw(dim_layer)

    cur_y = y_top
    for line in block.lines:
        fnt = fit_font_for_width(
            line.text,
            role="body",
            max_width=max_width,
            preferred_size=preferred_font_size,
            min_size=max(12, int(preferred_font_size * 0.56)),
        )
        line_w = measure_text_width(line.text, fnt)
        draw_x = int(x_left + (max_width - line_w) / 2) if center_align else x_left
        draw_x += slide_offset

        dim_alpha = int(118 * alpha_scale)
        lit_alpha = int(252 * alpha_scale)

        dim_draw.text((draw_x, cur_y), line.text, font=fnt, fill=(235, 240, 248, dim_alpha))

        wipe_px = int(round(compute_line_wipe_px(line, fnt, time_sec)))
        if wipe_px > 0:
            line_h = int(preferred_font_size * 1.65)
            strip = Image.new("RGBA", (max(1, min(w_canvas - max(0, draw_x), wipe_px)), line_h), (0, 0, 0, 0))
            s_draw = ImageDraw.Draw(strip)
            # Subtle white glow behind active sung words
            s_draw.text((0, 0), line.text, font=fnt, fill=(255, 255, 255, lit_alpha))
            if 0 <= draw_x < w_canvas and 0 <= cur_y < h_canvas:
                lit_layer.alpha_composite(strip, (draw_x, cur_y))

        cur_y += line_gap

    if has_more:
        f_dots = load_font("body", max(14, int(preferred_font_size * 0.85)))
        dots_x = int(x_left + max_width / 2 - 10) if center_align else x_left
        dim_draw.text((dots_x + slide_offset, cur_y - int(line_gap * 0.15)), "...", font=f_dots, fill=(235, 240, 248, int(135 * alpha_scale)))

    canvas.alpha_composite(dim_layer)
    canvas.alpha_composite(lit_layer)


def make_glowing_title_stamp(
    *,
    width: int,
    title: str,
    artist: str,
    show_lyrics_label: bool,
    theme: ThemePalette,
    title_size: int,
    artist_size: int,
    script_size: int,
    center_align: bool = False,
) -> tuple[Image.Image, int]:
    """Pre-bake glowing uppercase Song Title + Artist + cursive 'Lyrics:' header."""
    f_title = fit_font_for_width(title, role="display", max_width=width - 24, preferred_size=title_size, min_size=22)
    f_artist = fit_font_for_width(artist, role="body", max_width=width - 24, preferred_size=artist_size, min_size=14)
    f_script = load_font("script", script_size)

    pad = 24
    total_h = pad + int(title_size * 1.28) + int(artist_size * 1.55) + (int(script_size * 1.6) if show_lyrics_label else 12) + pad
    glow_img = Image.new("RGBA", (width + pad * 2, total_h), (0, 0, 0, 0))
    g_draw = ImageDraw.Draw(glow_img)

    tw = measure_text_width(title, f_title)
    tx = int((width - tw) / 2) + pad if center_align else pad
    ty = pad
    g_draw.text((tx, ty), title, font=f_title, fill=(*theme.title_glow, 235))
    glow_blurred = glow_img.filter(ImageFilter.GaussianBlur(radius=max(8, title_size // 6)))

    out = Image.new("RGBA", (width + pad * 2, total_h), (0, 0, 0, 0))
    out.alpha_composite(glow_blurred)
    out.alpha_composite(glow_blurred)
    draw = ImageDraw.Draw(out)
    draw.text((tx, ty), title, font=f_title, fill=(*theme.title_fill, 255))

    cur_y = ty + int(title_size * 1.18)
    if artist:
        aw = measure_text_width(artist, f_artist)
        ax = int((width - aw) / 2) + pad if center_align else pad
        draw.text((ax, cur_y), artist, font=f_artist, fill=(255, 255, 255, 245))
        cur_y += int(artist_size * 1.48)

    if show_lyrics_label:
        lw = measure_text_width("Lyrics:", f_script)
        lx = int((width - lw) / 2) + pad if center_align else pad
        draw.text((lx, cur_y), "Lyrics:", font=f_script, fill=(255, 255, 255, 238))
        cur_y += int(script_size * 1.45)

    return out, cur_y - pad


class VisualizerTemplate:
    template_id: str = "base"
    display_name_vi: str = "Mẫu Cơ Bản"
    aspect_ratio: str = "16:9"
    default_resolution: tuple[int, int] = (1920, 1080)
    description_vi: str = ""

    def prepare(
        self,
        *,
        width: int,
        height: int,
        cover_image: Image.Image,
        lyrics: LyricsDocument,
        spectrum: AudioSpectrumData,
        theme: ThemePalette,
    ) -> dict[str, Any]:
        raise NotImplementedError

    def render_frame(
        self,
        ctx: dict[str, Any],
        frame_idx: int,
        time_sec: float,
    ) -> Image.Image:
        raise NotImplementedError
