"""Command-line interface for VisualizerTool."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.device_profiler import detect_device_profile
from app.render_pipeline import prepare_session, render_session_to_mp4, render_still_frame
from app.runtime_paths import output_path
from app.templates.registry import list_templates, list_themes
from app.templates.text_effects import POSITION_PRESETS, TEXT_EFFECTS, TextStyleConfig, parse_hex_color


def _progress(pct: int, msg: str) -> None:
    print(f"\r[{pct:3d}%] {msg[:100].ljust(100)}", end="", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Music Visualizer Studio CLI (Dạng 1 Độc lập).")
    sub = parser.add_subparsers(dest="cmd")

    sub.add_parser("detect", help="In thông tin cấu hình thiết bị và encoder tối ưu")
    sub.add_parser("templates", help="Liệt kê danh sách Mẫu và Bảng màu có sẵn")

    p_render = sub.add_parser("render", help="Tạo video sóng nhạc từ file nhạc và mẫu đã chọn")
    p_render.add_argument("--audio", required=True, help="Đường dẫn file nhạc (.mp3, .wav, .m4a, .flac)")
    p_render.add_argument("--template", default="supercar_dual_wing", help="Mã mẫu video")
    p_render.add_argument("--theme", default="sunset_rainbow", help="Mã bảng màu")
    p_render.add_argument("--cover", default="", help="Ảnh bìa tùy chọn (bỏ trống sẽ tự lấy từ MP3 hoặc tự sinh)")
    p_render.add_argument("--lyrics", default="", help="File lời (.txt/.lrc/.srt) tùy chọn")
    p_render.add_argument("--title", default="", help="Tên bài hát tùy chọn")
    p_render.add_argument("--artist", default="", help="Tên ca sĩ tùy chọn")
    p_render.add_argument("--remix", default="", help="Nhãn Remix tùy chọn")
    p_render.add_argument("--no-karaoke", action="store_true", help="Tắt lời Karaoke (chỉ chạy sóng nhạc)")
    p_render.add_argument("--text-effect", default="karaoke_wipe", choices=[k for k, _ in TEXT_EFFECTS], help="Hiệu ứng chữ Karaoke")
    p_render.add_argument("--text-scale", type=float, default=1.0, help="Tỷ lệ cỡ chữ (vd: 1.0 = 100%%, 1.3 = 130%%)")
    p_render.add_argument("--text-color", default="#FFFFFF", help="Mã màu Hex cho chữ đang hát (vd: #FFD166)")
    p_render.add_argument("--text-dim-color", default="#D2DEEE", help="Mã màu Hex cho chữ chưa hát")
    p_render.add_argument("--text-pos", default="template_default", choices=[k for k, _ in POSITION_PRESETS], help="Vị trí đặt khối chữ")
    p_render.add_argument("--text-offset-x", type=float, default=0.0, help="Dịch ngang X (-50 đến +50 %%)")
    p_render.add_argument("--text-offset-y", type=float, default=0.0, help="Dịch dọc Y (-50 đến +50 %%)")
    p_render.add_argument("--fps", type=int, default=0, help="FPS xuất video (mặc định tự tối ưu theo máy)")
    p_render.add_argument("--resolution", default="", help="Độ phân giải tùy chọn (vd: 1920x1080, 1280x720)")
    p_render.add_argument("--duration", type=float, default=0.0, help="Giới hạn số giây xuất thử (0 = toàn bài)")
    p_render.add_argument("--check-stills", default="", help="Xuất thêm ảnh tĩnh kiểm tra (vd: '3.0,16.0')")
    p_render.add_argument("--out", default="", help="Đường dẫn file MP4 đầu ra")

    args = parser.parse_args()

    if args.cmd == "detect":
        prof = detect_device_profile(force_refresh=True)
        print(json.dumps(prof.to_dict(), ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "templates":
        payload = {
            "templates": [
                {
                    "id": t.template_id,
                    "name": t.display_name_vi,
                    "aspect_ratio": t.aspect_ratio,
                    "default_resolution": f"{t.default_resolution[0]}x{t.default_resolution[1]}",
                    "description": t.description_vi,
                }
                for t in list_templates()
            ],
            "themes": [{"id": th.id, "name": th.name_vi} for th in list_themes()],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "render":
        audio_file = Path(args.audio).resolve()
        lyrics_txt = ""
        if args.lyrics and Path(args.lyrics).is_file():
            lyrics_txt = Path(args.lyrics).read_text(encoding="utf-8-sig", errors="replace")

        style_cfg = TextStyleConfig(
            effect_id=args.text_effect,
            font_scale=args.text_scale,
            active_color=parse_hex_color(args.text_color, (255, 255, 255)),
            inactive_color=parse_hex_color(args.text_dim_color, (210, 222, 238)),
            position_preset=args.text_pos,
            offset_x_pct=args.text_offset_x,
            offset_y_pct=args.text_offset_y,
        )

        session = prepare_session(
            audio_file,
            template_id=args.template,
            theme_id=args.theme,
            text_style=style_cfg,
            custom_cover_path=args.cover or None,
            custom_title=args.title,
            custom_artist=args.artist,
            custom_remix_tag=args.remix,
            custom_lyrics_text=lyrics_txt,
            enable_karaoke=not args.no_karaoke,
            fps=args.fps,
            resolution=args.resolution,
            max_duration_sec=args.duration if args.duration > 0 else None,
            progress_cb=_progress,
        )

        out_mp4 = Path(args.out).resolve() if args.out else Path(output_path(f"{audio_file.stem}_{args.template}.mp4"))
        if args.check_stills:
            for item in args.check_stills.split(","):
                item = item.strip()
                if not item:
                    continue
                t_sec = float(item)
                still_img = render_still_frame(session, t_sec)
                still_file = out_mp4.with_name(f"{out_mp4.stem}_still_{t_sec:.1f}s.png")
                still_file.parent.mkdir(parents=True, exist_ok=True)
                still_img.save(still_file, format="PNG")

        render_session_to_mp4(session, out_mp4, progress_cb=_progress)
        print(f"\nHoàn tất: {out_mp4}")
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
