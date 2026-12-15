"""CLI utility to inspect hardware profile and install VisualizerTool resources."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.device_profiler import detect_device_profile
from app.services.resource_catalog import SPEC_BY_ID, list_resources_with_status
from app.services.resource_installer import install_resource


def _console_progress(pct: int, msg: str) -> None:
    line = f"\r  [{pct:3d}%] {msg}" if pct >= 0 else f"\r  {msg}"
    print(line[:110].ljust(110), end="", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Quản lý tài nguyên và tối ưu phần cứng cho VisualizerTool.")
    parser.add_argument("--detect", action="store_true", help="Quét cấu hình thiết bị và gợi ý gói cài thêm")
    parser.add_argument("--json", action="store_true", help="Xuất báo cáo dạng JSON")
    parser.add_argument("--install-core", action="store_true", help="Cài đặt các thành phần Lõi bắt buộc")
    parser.add_argument("--install-recommended", action="store_true", help="Cài trọn bộ tối ưu khuyên dùng cho máy này")
    parser.add_argument("--install", nargs="*", default=[], help="Cài đặt các mã gói cụ thể")
    args = parser.parse_args()

    profile = detect_device_profile(force_refresh=True)
    resources = list_resources_with_status(profile)

    if args.json and not (args.install_core or args.install_recommended or args.install):
        print(json.dumps({"device": profile.to_dict(), "resources": resources}, ensure_ascii=False, indent=2))
        return 0

    print("=== CẤU HÌNH THIẾT BỊ PHÁT HIỆN ===")
    print(f"  Tóm tắt : {profile.summary_vi()}")
    print(f"  Phân bậc: {profile.tier} (AI Backend: {profile.ai_compute_backend})")
    print(f"  Gợi ý   : {profile.advice_vi()}")
    print()

    to_install: list[str] = []
    if args.install_core:
        to_install.extend([r["id"] for r in resources if r["required_for_base"] and r["status"] != "installed"])
    if args.install_recommended:
        for rid in profile.recommended_pack_ids:
            if rid not in to_install:
                to_install.append(rid)
    for rid in args.install:
        if rid not in to_install:
            to_install.append(rid)

    if not to_install:
        print("=== TRẠNG THÁI CÁC GÓI THÀNH PHẦN ===")
        for item in resources:
            badge = "READY  " if item["status"] == "installed" else "MISSING"
            star = " [★ Khuyên dùng cho máy này]" if item["recommended_for_device"] else ""
            req = " [Bắt buộc]" if item["required_for_base"] else ""
            print(f"  {badge} | {item['id']:22} | {item['name_vi']} ({item['size_label']}){req}{star}")
        return 0

    failures = 0
    for rid in to_install:
        spec = SPEC_BY_ID.get(rid)
        if not spec:
            print(f"Không rõ mã gói: {rid}")
            failures += 1
            continue
        print(f"-> Đang xử lý: {spec.name_vi} ({rid})")
        try:
            install_resource(rid, _console_progress)
            print()
        except Exception as exc:
            print(f"\n  [LỖI] Không thể cài {rid}: {exc}")
            failures += 1

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
