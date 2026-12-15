"""Main PySide6 2-step window ('Drop Music + Pick Template -> Create Video')."""
from __future__ import annotations

import os
from pathlib import Path
import threading

from PIL.ImageQt import ImageQt
from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from app.core.device_profiler import detect_device_profile
from app.render_pipeline import (
    PreparedRenderSession,
    prepare_session,
    render_session_to_mp4,
    render_still_frame,
)
from app.runtime_paths import output_path
from app.templates.registry import list_templates, list_themes
from ui.views.device_resource_dialog import DeviceResourceDialog

AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac"}


class AudioDropFrame(QFrame):
    files_dropped = Signal(list)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setObjectName("dropZone")

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        paths: list[str] = []
        for url in event.mimeData().urls():
            p = Path(url.toLocalFile())
            if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
                paths.append(str(p))
        if paths:
            self.files_dropped.emit(paths)


class QueueRenderWorker(QThread):
    progress = Signal(int, str)
    file_done = Signal(str)
    finished_all = Signal(str)

    def __init__(
        self,
        audio_files: list[str],
        *,
        template_id: str,
        theme_id: str,
        custom_cover: str,
        custom_title: str,
        custom_artist: str,
        custom_remix: str,
        custom_lyrics: str,
        enable_karaoke: bool,
        parent=None,
    ):
        super().__init__(parent)
        self.audio_files = audio_files
        self.template_id = template_id
        self.theme_id = theme_id
        self.custom_cover = custom_cover
        self.custom_title = custom_title
        self.custom_artist = custom_artist
        self.custom_remix = custom_remix
        self.custom_lyrics = custom_lyrics
        self.enable_karaoke = enable_karaoke
        self.cancel_event = threading.Event()

    def cancel(self) -> None:
        self.cancel_event.set()

    def run(self) -> None:
        total = max(1, len(self.audio_files))
        for idx, audio_str in enumerate(self.audio_files):
            if self.cancel_event.is_set():
                self.finished_all.emit("Đã huỷ hàng đợi xuất video.")
                return
            apath = Path(audio_str)
            prefix = f"[{idx + 1}/{total}] " if total > 1 else ""

            def _cb(pct: int, msg: str, p=prefix, i=idx) -> None:
                overall = int(((i + pct / 100.0) / total) * 100)
                self.progress.emit(overall, p + msg)

            try:
                # Only apply single-song manual overrides when rendering 1 track
                single = total == 1
                session = prepare_session(
                    apath,
                    template_id=self.template_id,
                    theme_id=self.theme_id,
                    custom_cover_path=(self.custom_cover if single and self.custom_cover else None),
                    custom_title=(self.custom_title if single else ""),
                    custom_artist=(self.custom_artist if single else ""),
                    custom_remix_tag=(self.custom_remix if single else ""),
                    custom_lyrics_text=(self.custom_lyrics if single else ""),
                    enable_karaoke=self.enable_karaoke,
                    progress_cb=_cb,
                )
                out_file = Path(output_path(f"{apath.stem}_{self.template_id}.mp4"))
                render_session_to_mp4(
                    session,
                    out_file,
                    progress_cb=_cb,
                    cancel_event=self.cancel_event,
                )
                self.file_done.emit(str(out_file))
            except InterruptedError:
                self.finished_all.emit("Đã huỷ quá trình xuất video.")
                return
            except Exception as exc:
                self.finished_all.emit(f"Lỗi khi xử lý '{apath.name}':\n{exc}")
                return
        self.progress.emit(100, "Đã xuất xong toàn bộ video!")
        self.finished_all.emit("")


class VisualizerMainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Music Visualizer Studio — Thả Nhạc & Chọn Mẫu")
        self.resize(1260, 790)
        self.profile = detect_device_profile()
        self.audio_queue: list[str] = []
        self.preview_session: PreparedRenderSession | None = None
        self.render_worker: QueueRenderWorker | None = None

        self.setStyleSheet(
            """
            QMainWindow, QWidget#rootWidget { background-color: #0b121e; color: #e5eef9; }
            QLabel { color: #d8e5f5; }
            QFrame#headerBar {
                background-color: #111c2e; border-bottom: 1px solid #243854;
            }
            QFrame#dropZone {
                background-color: #132238; border: 2px dashed #3b6998; border-radius: 12px;
            }
            QFrame#panelCard {
                background-color: #111d2f; border: 1px solid #233854; border-radius: 12px;
            }
            QListWidget, QPlainTextEdit, QLineEdit, QComboBox {
                background-color: #0e1828; color: #eef5ff; border: 1px solid #2b4466;
                border-radius: 8px; padding: 6px;
            }
            QListWidget::item { padding: 8px; border-radius: 6px; }
            QListWidget::item:selected { background-color: #1f4870; color: #8ff7e8; font-weight: 700; }
            QPushButton {
                background-color: #1e324d; color: #f4f8ff; border: 1px solid #35547a;
                border-radius: 8px; padding: 7px 14px; font-weight: 600;
            }
            QPushButton:hover { background-color: #274163; }
            QPushButton#renderBtn {
                background-color: #126158; color: #ffffff; border: 1px solid #3cf0d5;
                font-size: 15px; font-weight: 800; padding: 12px 20px; border-radius: 10px;
            }
            QPushButton#renderBtn:hover { background-color: #177a6f; }
            QPushButton#renderBtn:disabled { background-color: #1b2a3c; color: #6c829c; border-color: #283d56; }
            QProgressBar {
                background-color: #121f33; border: 1px solid #2b4566; border-radius: 7px;
                text-align: center; color: #ffffff; font-weight: 700; height: 24px;
            }
            QProgressBar::chunk { background-color: #27b89f; border-radius: 6px; }
            """
        )

        root = QWidget(self)
        root.setObjectName("rootWidget")
        self.setCentralWidget(root)
        main_lay = QVBoxLayout(root)
        main_lay.setContentsMargins(0, 0, 0, 0)
        main_lay.setSpacing(0)

        # Header bar with hardware status & device optimization manager button
        header = QFrame(root)
        header.setObjectName("headerBar")
        h_lay = QHBoxLayout(header)
        h_lay.setContentsMargins(18, 10, 18, 10)

        app_title = QLabel("🎵 Music Visualizer Studio", header)
        app_title.setStyleSheet("font-size: 17px; font-weight: 800; color: #ffffff;")
        h_lay.addWidget(app_title)

        h_lay.addSpacing(14)
        self.lbl_hw_badge = QLabel(f"⚡ {self.profile.summary_vi()}", header)
        self.lbl_hw_badge.setStyleSheet(
            "color: #7ef7e6; background-color: #13353d; border: 1px solid #2d8a85;"
            " border-radius: 10px; padding: 4px 12px; font-size: 12px; font-weight: 700;"
        )
        h_lay.addWidget(self.lbl_hw_badge)
        h_lay.addStretch(1)

        btn_device_opt = QPushButton("⚙️ Gói Cài Thêm & Tối Ưu Thiết Bị", header)
        btn_device_opt.clicked.connect(self._open_device_dialog)
        h_lay.addWidget(btn_device_opt)
        main_lay.addWidget(header)

        # Body 2-column splitter
        splitter = QSplitter(Qt.Horizontal, root)
        splitter.setContentsMargins(16, 14, 16, 16)
        main_lay.addWidget(splitter, 1)

        # LEFT COLUMN: Step 1 (Music) + Step 2 (Template) + Collapsible Customizations
        left_panel = QWidget(splitter)
        l_lay = QVBoxLayout(left_panel)
        l_lay.setContentsMargins(0, 0, 10, 0)
        l_lay.setSpacing(12)

        # Step 1 Card
        step1_card = QFrame(left_panel)
        step1_card.setObjectName("panelCard")
        s1_lay = QVBoxLayout(step1_card)
        s1_lay.setContentsMargins(14, 12, 14, 12)
        s1_title = QLabel("BƯỚC 1 — Đưa Nhạc Vào (Tự nhận Ảnh bìa & Tên bài)", step1_card)
        s1_title.setStyleSheet("font-size: 13.5px; font-weight: 800; color: #8ad7ff;")
        s1_lay.addWidget(s1_title)

        self.drop_zone = AudioDropFrame(step1_card)
        dz_lay = QHBoxLayout(self.drop_zone)
        dz_lay.setContentsMargins(14, 14, 14, 14)
        self.lbl_drop_info = QLabel("Kéo thả file .mp3 / .wav / .m4a / .flac vào đây\n(Có thể chọn 1 bài hoặc nhiều bài chạy hàng đợi)", self.drop_zone)
        self.lbl_drop_info.setStyleSheet("color: #b7cde8; font-size: 12.5px;")
        dz_lay.addWidget(self.lbl_drop_info, 1)

        btn_pick_audio = QPushButton("📂 Chọn File Nhạc...", self.drop_zone)
        btn_pick_audio.clicked.connect(self._pick_audio_files)
        dz_lay.addWidget(btn_pick_audio)
        self.drop_zone.files_dropped.connect(self._set_audio_files)
        s1_lay.addWidget(self.drop_zone)
        l_lay.addWidget(step1_card)

        # Step 2 Card: Template Gallery + Theme
        step2_card = QFrame(left_panel)
        step2_card.setObjectName("panelCard")
        s2_lay = QVBoxLayout(step2_card)
        s2_lay.setContentsMargins(14, 12, 14, 12)
        s2_title = QLabel("BƯỚC 2 — Chọn Mẫu Sóng Nhạc & Tông Màu", step2_card)
        s2_title.setStyleSheet("font-size: 13.5px; font-weight: 800; color: #8ad7ff;")
        s2_lay.addWidget(s2_title)

        self.template_list = QListWidget(step2_card)
        self.template_list.setMinimumHeight(138)
        for tmpl in list_templates():
            item = QListWidgetItem(f"🎬 {tmpl.display_name_vi}\n   {tmpl.description_vi}")
            item.setData(Qt.UserRole, tmpl.template_id)
            self.template_list.addItem(item)
        self.template_list.setCurrentRow(0)
        self.template_list.currentRowChanged.connect(lambda _: self._rebuild_preview())
        s2_lay.addWidget(self.template_list)

        theme_row = QHBoxLayout()
        theme_row.addWidget(QLabel("Bảng màu sóng:", step2_card))
        self.combo_theme = QComboBox(step2_card)
        for th in list_themes():
            self.combo_theme.addItem(th.name_vi, th.id)
        self.combo_theme.currentIndexChanged.connect(lambda _: self._rebuild_preview())
        theme_row.addWidget(self.combo_theme, 1)

        self.chk_karaoke = QCheckBox("Bật chữ Karaoke tự động", step2_card)
        self.chk_karaoke.setChecked(True)
        self.chk_karaoke.toggled.connect(lambda _: self._rebuild_preview())
        theme_row.addWidget(self.chk_karaoke)
        s2_lay.addLayout(theme_row)
        l_lay.addWidget(step2_card)

        # Optional Collapsible Overrides
        self.btn_toggle_adv = QPushButton("▸ Tùy chỉnh thêm (Tùy chọn: Đổi ảnh bìa / Sửa tên / Dán lời bài hát)", left_panel)
        self.btn_toggle_adv.setCheckable(True)
        self.btn_toggle_adv.toggled.connect(self._toggle_advanced)
        l_lay.addWidget(self.btn_toggle_adv)

        self.adv_card = QFrame(left_panel)
        self.adv_card.setObjectName("panelCard")
        self.adv_card.setVisible(False)
        adv_lay = QVBoxLayout(self.adv_card)
        adv_lay.setContentsMargins(14, 10, 14, 10)
        adv_lay.setSpacing(7)

        cov_row = QHBoxLayout()
        self.edt_cover = QLineEdit(self.adv_card)
        self.edt_cover.setPlaceholderText("Bỏ trống = Tự lấy ảnh nhúng từ MP3 hoặc tự sinh Artwork...")
        cov_row.addWidget(self.edt_cover, 1)
        btn_cov = QPushButton("Chọn Ảnh...", self.adv_card)
        btn_cov.clicked.connect(self._pick_cover_image)
        cov_row.addWidget(btn_cov)
        adv_lay.addLayout(cov_row)

        meta_row = QHBoxLayout()
        self.edt_title = QLineEdit(self.adv_card)
        self.edt_title.setPlaceholderText("Tên bài hát (Tự nhận)")
        self.edt_artist = QLineEdit(self.adv_card)
        self.edt_artist.setPlaceholderText("Ca sĩ (Tự nhận)")
        self.edt_remix = QLineEdit(self.adv_card)
        self.edt_remix.setPlaceholderText("Tag Remix (vd: VANXI REMIX)")
        meta_row.addWidget(self.edt_title)
        meta_row.addWidget(self.edt_artist)
        meta_row.addWidget(self.edt_remix)
        adv_lay.addLayout(meta_row)

        self.txt_lyrics = QPlainTextEdit(self.adv_card)
        self.txt_lyrics.setPlaceholderText(
            "Bỏ trống = AI tự nghe chép lời (hoặc đọc file .lrc/.txt cạnh bài nhạc).\n"
            "Hoặc dán lời bài hát chuẩn (.txt / .lrc / .srt) vào đây để khớp chữ chính xác 100%..."
        )
        self.txt_lyrics.setMaximumHeight(110)
        adv_lay.addWidget(self.txt_lyrics)

        btn_apply_adv = QPushButton("🔄 Cập nhật vào Khung Xem Trước", self.adv_card)
        btn_apply_adv.clicked.connect(self._rebuild_preview)
        adv_lay.addWidget(btn_apply_adv)
        l_lay.addWidget(self.adv_card)
        l_lay.addStretch(1)

        # RIGHT COLUMN: Live Still Preview + Timeline Scrubber + Render Action
        right_panel = QFrame(splitter)
        right_panel.setObjectName("panelCard")
        r_lay = QVBoxLayout(right_panel)
        r_lay.setContentsMargins(16, 14, 16, 14)
        r_lay.setSpacing(10)

        p_top = QHBoxLayout()
        p_lbl = QLabel("👁️ Xem Trước Khung Hình Thực Tế", right_panel)
        p_lbl.setStyleSheet("font-size: 14px; font-weight: 800; color: #8ad7ff;")
        p_top.addWidget(p_lbl)
        p_top.addStretch(1)

        btn_jump_intro = QPushButton("Intro (0:03)", right_panel)
        btn_jump_intro.clicked.connect(lambda: self._jump_preview_sec(3.0))
        p_top.addWidget(btn_jump_intro)

        btn_jump_vocal = QPushButton("Vào Lời / Điệp Khúc", right_panel)
        btn_jump_vocal.clicked.connect(self._jump_to_vocal_preview)
        p_top.addWidget(btn_jump_vocal)
        r_lay.addLayout(p_top)

        self.lbl_preview = QLabel("Thả 1 file nhạc ở Bước 1 để xem trước ngay bố cục Mẫu video tại đây", right_panel)
        self.lbl_preview.setAlignment(Qt.AlignCenter)
        self.lbl_preview.setMinimumSize(540, 340)
        self.lbl_preview.setStyleSheet(
            "background-color: #080d16; border: 1px solid #22354f; border-radius: 10px; color: #7e97b8;"
        )
        r_lay.addWidget(self.lbl_preview, 1)

        scrub_row = QHBoxLayout()
        self.lbl_time = QLabel("00:03.0", right_panel)
        scrub_row.addWidget(self.lbl_time)
        self.slider_time = QSlider(Qt.Horizontal, right_panel)
        self.slider_time.setRange(0, 600)
        self.slider_time.setValue(30)
        self.slider_time.valueChanged.connect(self._on_slider_changed)
        scrub_row.addWidget(self.slider_time, 1)
        r_lay.addLayout(scrub_row)

        self.progress_bar = QProgressBar(right_panel)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("Sẵn sàng tạo video")
        r_lay.addWidget(self.progress_bar)

        action_row = QHBoxLayout()
        self.btn_render = QPushButton("🎬 TẠO VIDEO MP4 NGAY", right_panel)
        self.btn_render.setObjectName("renderBtn")
        self.btn_render.setEnabled(False)
        self.btn_render.clicked.connect(self._start_or_cancel_render)
        action_row.addWidget(self.btn_render, 1)

        btn_open_out = QPushButton("📁 Mở Thư Mục Output", right_panel)
        btn_open_out.clicked.connect(self._open_output_folder)
        action_row.addWidget(btn_open_out)
        r_lay.addLayout(action_row)

        splitter.setStretchFactor(0, 45)
        splitter.setStretchFactor(1, 55)

    def _selected_template_id(self) -> str:
        item = self.template_list.currentItem()
        return str(item.data(Qt.UserRole)) if item else "supercar_dual_wing"

    def _selected_theme_id(self) -> str:
        return str(self.combo_theme.currentData() or "sunset_rainbow")

    def _toggle_advanced(self, checked: bool) -> None:
        self.adv_card.setVisible(checked)
        self.btn_toggle_adv.setText(
            ("▾ " if checked else "▸ ")
            + "Tùy chỉnh thêm (Tùy chọn: Đổi ảnh bìa / Sửa tên / Dán lời bài hát)"
        )

    def _open_device_dialog(self) -> None:
        dlg = DeviceResourceDialog(self, mandatory_gate=False)
        dlg.exec()
        self.profile = detect_device_profile(force_refresh=True)
        self.lbl_hw_badge.setText(f"⚡ {self.profile.summary_vi()}")

    def _pick_audio_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Chọn 1 hoặc nhiều file nhạc",
            "",
            "Audio Files (*.mp3 *.wav *.m4a *.flac *.ogg *.aac)",
        )
        if files:
            self._set_audio_files(files)

    def _pick_cover_image(self) -> None:
        f, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn ảnh bìa tùy chọn",
            "",
            "Images (*.jpg *.jpeg *.png *.webp)",
        )
        if f:
            self.edt_cover.setText(f)
            self._rebuild_preview()

    def _set_audio_files(self, files: list[str]) -> None:
        self.audio_queue = list(files)
        if len(files) == 1:
            p = Path(files[0])
            self.lbl_drop_info.setText(f"✅ Đã chọn: {p.name}\n({p.parent})")
        else:
            self.lbl_drop_info.setText(f"✅ Đã nạp hàng đợi {len(files)} bài nhạc\n(Bài đầu: {Path(files[0]).name})")
        self.btn_render.setEnabled(True)
        self._rebuild_preview()

    def _rebuild_preview(self) -> None:
        if not self.audio_queue:
            return
        try:
            # Build fast preview session at lightweight 960x540 / 540x960 resolution for instant UI responsiveness
            tmpl_id = self._selected_template_id()
            prev_res = "540x960" if "vertical" in tmpl_id else "960x540"
            self.preview_session = prepare_session(
                self.audio_queue[0],
                template_id=tmpl_id,
                theme_id=self._selected_theme_id(),
                custom_cover_path=self.edt_cover.text().strip() or None,
                custom_title=self.edt_title.text().strip(),
                custom_artist=self.edt_artist.text().strip(),
                custom_remix_tag=self.edt_remix.text().strip(),
                custom_lyrics_text=self.txt_lyrics.toPlainText().strip(),
                enable_karaoke=self.chk_karaoke.isChecked(),
                fps=15,
                resolution=prev_res,
            )
            dur = max(5.0, self.preview_session.spectrum.duration_sec)
            self.slider_time.blockSignals(True)
            self.slider_time.setRange(0, int(dur * 10))
            default_t = (
                min(dur - 0.5, self.preview_session.lyrics.intro_end_sec + 2.5)
                if not self.preview_session.lyrics.is_instrumental
                else min(dur * 0.3, 6.0)
            )
            self.slider_time.setValue(int(default_t * 10))
            self.slider_time.blockSignals(False)
            self._render_preview_at(default_t)
        except Exception as exc:
            self.lbl_preview.setText(f"Không thể tạo bản xem trước:\n{exc}")

    def _on_slider_changed(self, val: int) -> None:
        self._render_preview_at(val / 10.0)

    def _jump_preview_sec(self, sec: float) -> None:
        self.slider_time.setValue(int(sec * 10))

    def _jump_to_vocal_preview(self) -> None:
        if self.preview_session and not self.preview_session.lyrics.is_instrumental:
            self._jump_preview_sec(self.preview_session.lyrics.intro_end_sec + 2.2)
        else:
            self._jump_preview_sec(12.0)

    def _render_preview_at(self, sec: float) -> None:
        mins = int(sec // 60)
        rem = sec - mins * 60
        self.lbl_time.setText(f"{mins:02d}:{rem:04.1f}")
        if self.preview_session is None:
            return
        img = render_still_frame(self.preview_session, sec)
        qim = ImageQt(img.convert("RGBA"))
        pix = QPixmap.fromImage(qim)
        scaled = pix.scaled(
            self.lbl_preview.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
        self.lbl_preview.setPixmap(scaled)

    def _start_or_cancel_render(self) -> None:
        if self.render_worker is not None and self.render_worker.isRunning():
            self.render_worker.cancel()
            self.btn_render.setEnabled(False)
            return
        if not self.audio_queue:
            return

        self.btn_render.setText("⏹️ Huỷ Xuất Video")
        self.render_worker = QueueRenderWorker(
            self.audio_queue,
            template_id=self._selected_template_id(),
            theme_id=self._selected_theme_id(),
            custom_cover=self.edt_cover.text().strip(),
            custom_title=self.edt_title.text().strip(),
            custom_artist=self.edt_artist.text().strip(),
            custom_remix=self.edt_remix.text().strip(),
            custom_lyrics=self.txt_lyrics.toPlainText().strip(),
            enable_karaoke=self.chk_karaoke.isChecked(),
            parent=self,
        )
        self.render_worker.progress.connect(self._on_render_progress)
        self.render_worker.finished_all.connect(self._on_render_finished)
        self.render_worker.start()

    def _on_render_progress(self, pct: int, msg: str) -> None:
        self.progress_bar.setValue(max(0, min(100, pct)))
        self.progress_bar.setFormat(f"{pct}% — {msg}")

    def _on_render_finished(self, err: str) -> None:
        self.btn_render.setEnabled(True)
        self.btn_render.setText("🎬 TẠO VIDEO MP4 NGAY")
        if err:
            QMessageBox.warning(self, "Thông báo", err)
        else:
            QMessageBox.information(
                self,
                "Xuất Video Thành Công",
                f"Đã xuất xong {len(self.audio_queue)} video vào thư mục:\n{output_path()}",
            )

    def _open_output_folder(self) -> None:
        folder = output_path()
        os.makedirs(folder, exist_ok=True)
        if os.name == "nt":
            os.startfile(folder)
