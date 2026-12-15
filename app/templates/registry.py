"""Registry of built-in visualizer templates and color themes."""
from __future__ import annotations

from app.templates.base_template import THEME_PRESETS, ThemePalette, VisualizerTemplate
from app.templates.supercar_dual_wing import SupercarDualWingTemplate
from app.templates.tiktok_vertical_pulse import TikTokVerticalPulseTemplate
from app.templates.vinyl_circular_glow import VinylCircularGlowTemplate

TEMPLATES: dict[str, VisualizerTemplate] = {
    SupercarDualWingTemplate.template_id: SupercarDualWingTemplate(),
    TikTokVerticalPulseTemplate.template_id: TikTokVerticalPulseTemplate(),
    VinylCircularGlowTemplate.template_id: VinylCircularGlowTemplate(),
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
