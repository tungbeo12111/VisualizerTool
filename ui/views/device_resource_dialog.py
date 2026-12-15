"""Device optimization & mandatory resource manager dialog (PySide6 Dark UI)."""
from __future__ import annotations

from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.core.device_profiler import DeviceProfile, detect_device_profile
from app.services.resource_catalog import list_resources_with_status, missing_core_resources
from app.services.resource_installer import install_resource


class BatchResourceInstallWorker(QThread):
    progress = Signal(int, str)
    finished_batch = Signal(str)

    def __init__(self, resource_ids: list[str], parent=None):
        super().__init__(parent)
        self.resource_ids = list(resource_ids)

    def run(self) -> None:
        total = max(1, len(self.resource_ids))
        for idx, rid in enumerate(self.resource_ids):
            base_pct = int((idx / total) * 100)
            span = max(1, int(100 / total))

            def _cb(p: int, msg: str, b=base_pct, s=span) -> None:
                val = b + int(max(0, min(100, p)) * s / 100)
                self.progress.emit(val, msg)

            try:
                install_resource(rid, _cb)
            except Exception as exc:
                self.finished_batch.emit(f"Lỗi khi cài đặt '{rid}':\n{exc}")
                return
        self.progress.emit(100, "Đã hoàn tất cài đặt tất cả thành phần được chọn!")
        self.finished_batch.emit("")


class DeviceResourceDialog(QDialog):
    def __init__(self, parent=None, *, mandatory_gate: bool = False):
        super().__init__(parent)
        self.mandatory_gate = mandatory_gate
        self.profile: DeviceProfile = detect_device_profile(force_refresh=True)
        self._worker: BatchResourceInstallWorker | None = None

        self.setWindowTitle("Quản Lý Thành Phần & Tối Ưu Thiết Bị")
        self.setModal(True)
        self.resize(880, 620)
        self.setStyleSheet(
            """
            QDialog { background-color: #0f1724; color: #e2ecf8; }
            QLabel { color: #d7e3f4; background: transparent; }
            QFrame#bannerCard {
                background-color: #15263d; border: 1px solid #355b8c; border-radius: 12px;
            }
            QFrame#resCard {
                background-color: #132033; border: 1px solid #283f5e; border-radius: 10px;
            }
            QScrollArea { border: none; background-color: #0f1724; }
            QTabWidget::pane { border: none; background-color: #0f1724; }
            QTabBar::tab {
                background: #17263a; color: #9fb3ca; padding: 8px 16px;
                border-top-left-radius: 7px; border-top-right-radius: 7px; margin-right: 4px; font-weight: 600;
            }
            QTabBar::tab:selected { background: #234063; color: #8ad7ff; }
            QPushButton {
                background-color: #22344d; color: #f8fbff; border: 1px solid #355275;
                border-radius: 8px; padding: 7px 14px; font-weight: 600;
            }
            QPushButton:hover { background-color: #2b4363; }
            QPushButton:disabled { color: #6e849c; background-color: #172334; border-color: #23354d; }
            QPushButton#accentBtn {
                background-color: #144d56; color: #7ef7e6; border: 1px solid #38d9c0; font-weight: 700;
            }
            QPushButton#accentBtn:hover { background-color: #1a636e; }
            QProgressBar {
                background-color: #152234; border: 1px solid #2b4463; border-radius: 6px;
                text-align: center; color: #ffffff; font-weight: 700; height: 22px;
            }
            QProgressBar::chunk { background-color: #2bb6a3; border-radius: 5px; }
            """
        )

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(18, 18, 18, 18)
        root_layout.setSpacing(12)

        # Device Hardware Auto-Detection Banner
        banner = QFrame(self)
        banner.setObjectName("bannerCard")
        b_layout = QVBoxLayout(banner)
        b_layout.setContentsMargins(16, 14, 16, 14)
        b_layout.setSpacing(6)

        hw_title = QLabel(f"🖥️ Thiết bị phát hiện: {self.profile.summary_vi()}", banner)
        hw_title.setStyleSheet("font-size: 15px; font-weight: 700; color: #8ad7ff;")
        b_layout.addWidget(hw_title)

        hw_advice = QLabel(self.profile.advice_vi(), banner)
        hw_advice.setWordWrap(True)
        hw_advice.setStyleSheet("font-size: 12.5px; color: #c8daef;")
        b_layout.addWidget(hw_advice)

        btn_row = QHBoxLayout()
        self.btn_install_core = QPushButton("Cài Thành Phần Lõi Bắt Buộc", banner)
        self.btn_install_core.clicked.connect(self._install_core_only)
        btn_row.addWidget(self.btn_install_core)

        self.btn_install_rec = QPushButton("⚡ 1-Click Cài Trọn Bộ Tối Ưu Cho Thiết Bị Này", banner)
        self.btn_install_rec.setObjectName("accentBtn")
        self.btn_install_rec.clicked.connect(self._install_recommended)
        btn_row.addWidget(self.btn_install_rec, 1)
        b_layout.addLayout(btn_row)

        root_layout.addWidget(banner)

        if self.mandatory_gate:
            gate_warn = QLabel(
                "⚠️ Cần cài đủ mục [Lõi Bắt Buộc] trước khi bắt đầu tạo video. Bấm nút bên trên để cài tự động.",
                self,
            )
            gate_warn.setStyleSheet("color: #ffd166; font-weight: 700; font-size: 12.5px;")
            root_layout.addWidget(gate_warn)

        self.tabs = QTabWidget(self)
        root_layout.addWidget(self.tabs, 1)

        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("Sẵn sàng")
        root_layout.addWidget(self.progress_bar)

        footer = QHBoxLayout()
        self.btn_refresh = QPushButton("🔄 Kiểm tra lại", self)
        self.btn_refresh.clicked.connect(self.refresh_cards)
        footer.addWidget(self.btn_refresh)
        footer.addStretch(1)

        self.btn_close = QPushButton("Tiếp tục vào Tool" if self.mandatory_gate else "Đóng", self)
        self.btn_close.clicked.connect(self._on_close_clicked)
        footer.addWidget(self.btn_close)
        root_layout.addLayout(footer)

        self.refresh_cards()

    def refresh_cards(self) -> None:
        self.tabs.clear()
        items = list_resources_with_status(self.profile)
        categories = [
            ("core", "1. Lõi Bắt Buộc"),
            ("device_accel", "2. Tăng Tốc Theo Loại Thiết Bị"),
            ("audio_ai", "3. AI Tách Nhạc Remix & Karaoke"),
        ]
        for cat_key, tab_label in categories:
            scroll = QScrollArea(self.tabs)
            scroll.setWidgetResizable(True)
            container = QWidget()
            container.setStyleSheet("background-color: #0f1724;")
            v_lay = QVBoxLayout(container)
            v_lay.setContentsMargins(6, 10, 6, 10)
            v_lay.setSpacing(10)

            for item in [x for x in items if x["category"] == cat_key]:
                v_lay.addWidget(self._build_card(item))
            v_lay.addStretch(1)
            scroll.setWidget(container)
            self.tabs.addTab(scroll, tab_label)

        missing_core = missing_core_resources()
        if self.mandatory_gate:
            self.btn_close.setEnabled(len(missing_core) == 0)

    def _build_card(self, item: dict) -> QFrame:
        card = QFrame(self)
        card.setObjectName("resCard")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(5)

        top = QHBoxLayout()
        name_lbl = QLabel(item["name_vi"], card)
        name_lbl.setStyleSheet("font-size: 13.5px; font-weight: 700; color: #f5f9ff;")
        top.addWidget(name_lbl, 1)

        if item["recommended_for_device"]:
            rec_badge = QLabel("★ Khuyên dùng cho máy này", card)
            rec_badge.setStyleSheet(
                "color: #ffd166; background-color: #3a2e10; border: 1px solid #ffd16688;"
                " border-radius: 9px; padding: 2px 10px; font-size: 11.5px; font-weight: 700;"
            )
            top.addWidget(rec_badge)

        is_ready = item["status"] == "installed"
        fg, bg, txt = ("#3ddc97", "#183829", "Đã cài đặt") if is_ready else ("#ff7b7b", "#3b1c1c", "Chưa cài")
        pill = QLabel(txt, card)
        pill.setStyleSheet(
            f"color: {fg}; background-color: {bg}; border: 1px solid {fg}66;"
            " border-radius: 9px; padding: 2px 10px; font-size: 11.5px; font-weight: 700;"
        )
        top.addWidget(pill)
        lay.addLayout(top)

        meta = QLabel(f"Thiết bị mục tiêu: {item['target_devices_vi']}  •  Dung lượng: {item['size_label']}", card)
        meta.setStyleSheet("color: #88a4c4; font-size: 11.5px;")
        lay.addWidget(meta)

        desc = QLabel(item["description_vi"], card)
        desc.setWordWrap(True)
        desc.setStyleSheet("color: #c3d5ea; font-size: 12px;")
        lay.addWidget(desc)

        act_row = QHBoxLayout()
        act_row.addStretch(1)
        btn = QPushButton("Cài lại / Cập nhật" if is_ready else "Cài đặt gói này", card)
        if not is_ready and item["recommended_for_device"]:
            btn.setObjectName("accentBtn")
        rid = item["id"]
        btn.clicked.connect(lambda _=False, r=rid: self._start_install([r]))
        act_row.addWidget(btn)
        lay.addLayout(act_row)
        return card

    def _install_core_only(self) -> None:
        items = list_resources_with_status(self.profile)
        targets = [x["id"] for x in items if x["required_for_base"]]
        self._start_install(targets)

    def _install_recommended(self) -> None:
        self._start_install(list(self.profile.recommended_pack_ids))

    def _start_install(self, rids: list[str]) -> None:
        if self._worker is not None and self._worker.isRunning():
            QMessageBox.information(self, "Đang cài đặt", "Hệ thống đang tải một gói khác, vui lòng đợi hoàn tất.")
            return
        self.btn_install_core.setEnabled(False)
        self.btn_install_rec.setEnabled(False)
        self.btn_close.setEnabled(False)
        self._worker = BatchResourceInstallWorker(rids, self)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_batch.connect(self._on_finished)
        self._worker.start()

    def _on_progress(self, pct: int, msg: str) -> None:
        self.progress_bar.setValue(max(0, min(100, pct)))
        self.progress_bar.setFormat(f"{pct}% — {msg}")

    def _on_finished(self, error: str) -> None:
        self.btn_install_core.setEnabled(True)
        self.btn_install_rec.setEnabled(True)
        self.btn_close.setEnabled(True)
        self.refresh_cards()
        if error:
            QMessageBox.warning(self, "Cài đặt chưa hoàn tất", error)
        else:
            QMessageBox.information(self, "Thành công", "Đã cài đặt và kích hoạt thành công các thành phần!")

    def _on_close_clicked(self) -> None:
        if self.mandatory_gate and missing_core_resources():
            QMessageBox.warning(self, "Thiếu thành phần bắt buộc", "Vui lòng cài đủ mục Lõi Bắt Buộc trước khi tiếp tục.")
            return
        self.accept()
