"""Registry of 20 built-in visualizer templates (After Effects, Trapcode, Aesthetic & 9:16) and color themes."""
from __future__ import annotations

from app.templates.ae_edm_templates import (
    BassNationShockwaveTemplate,
    ElectroHouseDualMirrorTemplate,
    MonstercatBottomBarsTemplate,
    NcsDottedCircleTemplate,
    TrapNationRingTemplate,
)
from app.templates.aesthetic_templates import (
    BalladCinematicWaveTemplate,
    DualArcWingsTemplate,
    LofiCassettePlayerTemplate,
    MinimalCornerHudTemplate,
    SynthwaveRetroSunTemplate,
)
from app.templates.base_template import THEME_PRESETS, ThemePalette, VisualizerTemplate
from app.templates.supercar_dual_wing import SupercarDualWingTemplate
from app.templates.tiktok_vertical_pulse import TikTokVerticalPulseTemplate
from app.templates.trapcode_templates import (
    TrapcodeFormGridTemplate,
    TrapcodeParticularOrbitTemplate,
    TrapcodeShineRaysTemplate,
    TrapcodeSoundkeysBlocksTemplate,
    TrapcodeStarglowDiamondTemplate,
)
from app.templates.vertical_templates import (
    TikTokBottomBarsVerticalTemplate,
    TikTokVinylVerticalTemplate,
)
from app.templates.vinyl_circular_glow import VinylCircularGlowTemplate

_TEMPLATE_INSTANCES: tuple[VisualizerTemplate, ...] = (
    # Core Signatures
    SupercarDualWingTemplate(),
    VinylCircularGlowTemplate(),
    TikTokVerticalPulseTemplate(),
    # Classic After Effects EDM / Trap / NCS / Monstercat
    TrapNationRingTemplate(),
    NcsDottedCircleTemplate(),
    MonstercatBottomBarsTemplate(),
    BassNationShockwaveTemplate(),
    ElectroHouseDualMirrorTemplate(),
    # Trapcode Suite Inspired (Sound Keys, Form, Shine, Starglow, Particular)
    TrapcodeSoundkeysBlocksTemplate(),
    TrapcodeFormGridTemplate(),
    TrapcodeShineRaysTemplate(),
    TrapcodeStarglowDiamondTemplate(),
    TrapcodeParticularOrbitTemplate(),
    # Aesthetic / Retro / Lofi / Cinematic / Minimal
    SynthwaveRetroSunTemplate(),
    LofiCassettePlayerTemplate(),
    BalladCinematicWaveTemplate(),
    MinimalCornerHudTemplate(),
    DualArcWingsTemplate(),
    # Extra 9:16 Vertical (TikTok / Reels / Shorts)
    TikTokVinylVerticalTemplate(),
    TikTokBottomBarsVerticalTemplate(),
)

TEMPLATES: dict[str, VisualizerTemplate] = {
    tmpl.template_id: tmpl for tmpl in _TEMPLATE_INSTANCES
}


def get_template(template_id: str) -> VisualizerTemplate:
    if template_id not in TEMPLATES:
        raise KeyError(f"Không tìm thấy mẫu '{template_id}'. Các mẫu hợp lệ: {list(TEMPLATES)}")
    return TEMPLATES[template_id]


def get_theme(theme_id: str) -> ThemePalette:
    return THEME_PRESETS.get(theme_id, THEME_PRESETS["sunset_rainbow"])


def list_templates() -> list[VisualizerTemplate]:
    return list(TEMPLATES.values())


def list_themes() -> list[ThemePalette]:
    return list(THEME_PRESETS.values())
