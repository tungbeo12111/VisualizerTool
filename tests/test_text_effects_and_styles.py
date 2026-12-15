"""Automated tests for all 5 lyric text effects, font scaling, custom colors, and X/Y placement."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from app.render_pipeline import prepare_session, render_still_frame
from app.services.resource_installer import install_resource
from app.templates.text_effects import POSITION_PRESETS, TEXT_EFFECTS, TextStyleConfig, parse_hex_color


def _make_short_wav(dest: Path) -> Path:
    sr = 22050
    t = np.linspace(0, 5.0, sr * 5, endpoint=False, dtype=np.float32)
    wav = 0.45 * np.sin(2 * np.pi * 110.0 * t)
    sf.write(str(dest), np.stack([wav, wav], axis=1), sr)
    return dest


def test_all_five_text_effects_and_custom_placements(tmp_path: Path) -> None:
    install_resource("core:fonts-art")
    wav_file = _make_short_wav(tmp_path / "demo_fx.wav")
    lrc = "\n".join(
        [
            "[00:01.00] AI LAU ĐÔI MI HOEN TRONG ĐÊM MƯA BUỒN",
            "[00:02.30] GIỮA PHỐ ĐÔNG NGƯỜI QUA NHƯNG CHẲNG THẤY NHAU",
            "[00:03.50] NGỌN ĐÈN KHUYA HẮT HIU BÓNG HÌNH XƯA",
            "[00:04.30] LẶNG NGHE TIẾNG SÓNG NHẠC TRÔI VỀ ĐÂU",
        ]
    )

    session = prepare_session(
        wav_file,
        template_id="supercar_dual_wing",
        custom_lyrics_text=lrc,
        fps=15,
        resolution="640x360",
    )

    baseline = render_still_frame(session, 2.7)
    base_arr = np.asarray(baseline)

    for eff_idx, (eff_id, _) in enumerate(TEXT_EFFECTS):
        pos_id = POSITION_PRESETS[eff_idx % len(POSITION_PRESETS)][0]
        style = TextStyleConfig(
            effect_id=eff_id,
            font_scale=1.25,
            active_color=parse_hex_color("#FFD166"),
            inactive_color=parse_hex_color("#9FB4CE"),
            position_preset=pos_id,
            offset_x_pct=-8.0 + eff_idx * 4.0,
            offset_y_pct=-6.0 + eff_idx * 3.0,
        )
        session.set_text_style(style)
        styled_img = render_still_frame(session, 2.7)
        assert styled_img.size == (640, 360)
        styled_arr = np.asarray(styled_img)
        # Ensure custom color/scale/position visually differs from default baseline
        assert not np.array_equal(base_arr, styled_arr)
