"""Main PySide6 window with 5 lyric text effects, live size/color/position controls & background GPU ASR."""
from __future__ import annotations

import os
from pathlib import Path
import threading

from PIL.ImageQt import ImageQt
from PySide6.QtCore import QPoint, QThread, Qt, Signal
from PySide6.QtGui import QColor, QDragEnterEvent, QDropEvent, QMouseEvent, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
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
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from app.audio.lyrics_aligner import build_lyrics_document
from app.audio.media_ingest import IngestedTrack, ingest_audio_track
from app.audio.spectrum_analyzer import AudioSpectrumData, analyze_spectrum
from app.core.device_profiler import detect_device_profile
from app.core.lyrics_schema import (
    LyricLine,
    LyricsDocument,
    group_lines_into_blocks,
    synthesize_even_word_timings,
)
from app.render_pipeline import (
    PreparedRenderSession,
    prepare_session,
    render_session_to_mp4,
    render_still_frame,
)
from app.runtime_paths import output_path
from app.services.resource_catalog import best_installed_whisper_model_dir
from app.templates.registry import get_template, get_theme, list_templates, list_themes
from app.templates.text_effects import (
    POSITION_PRESETS,
    TEXT_EFFECTS,
    TextStyleConfig,
    rgb_to_hex,
)
from ui.views.device_resource_dialog import DeviceResourceDialog

AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac"}

QUICK_COLOR_SWATCHES: tuple[tuple[str, tuple[int, int, int]], ...] = (
    ("Trắng", (255, 255, 255)),
    ("Vàng Gold", (255, 212, 100)),
    ("Hồng Neon", (255, 77, 166)),
    ("Xanh Cyan", (0, 238, 255)),
    ("Xanh Ngọc", (56, 242, 162)),
)


def _make_placeholder_preview_lyrics(ingested: IngestedTrack, waiting_ai: bool) -> LyricsDocument:
    dur = max(10.0, ingested.duration_sec or 30.0)
    if waiting_ai:
        sample_texts = [
            "AI ĐANG TÁCH GIỌNG & NHẬN DIỆN LỜI BÀI HÁT...",
            "BẠN CÓ THỂ CHỈNH THỬ HIỆU ỨNG, CỠ, MÀU & VỊ TRÍ CHỮ NGAY",
            "GIỮ CHUỘT KÉO TRÊN KHUNG XEM TRƯỚC ĐỂ ĐẶT VỊ TRÍ TEXT",
            "LỜI THẬT SẼ TỰ CẬP NHẬT NGAY KHI AI XỬ LÝ XONG",
        ]
    else:
        sample_texts = [
            "BÀI NHẠC CHƯA CÓ LỜI HOẶC CHƯA CÀI GÓI AI KARAOKE",
            "MỞ 'GÓI CÀI THÊM' ĐỂ CÀI AI TỰ CHÉP LỜI WHISPER",
            "HOẶC DÁN LỜI (.TXT / .LRC) VÀO MỤC TÙY CHỈNH THÊM",
            "ĐÂY LÀ KHUNG XEM THỬ HIỆU ỨNG & VỊ TRÍ ĐẶT CHỮ",
        ]
    lines: list[LyricLine] = []
    t_cur = 1.5
    for txt in sample_texts:
        lines.append(
            LyricLine(
                text=txt,
                start_sec=t_cur,
                end_sec=t_cur + 2.2,
                words=synthesize_even_word_timings(txt, t_cur, t_cur + 2.2),
            )
        )
        t_cur += 2.3
    blocks = group_lines_into_blocks(lines, lines_per_block=4, duration_sec=dur)
    if blocks:
        blocks[0].start_sec = 0.5
        blocks[0].end_sec = dur
    return LyricsDocument(
        title=ingested.title,
        artist=ingested.artist,
        remix_tag=ingested.remix_tag,
        duration_sec=dur,
        intro_end_sec=1.0,
        is_instrumental=False,
        blocks=blocks,
    )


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


class DraggablePreviewLabel(QLabel):
    """Preview canvas supporting direct mouse drag to reposition lyrics offset X/Y."""

    dragged_pct = Signal(float, float)

    def __init__(self, text: str = "", parent=None):
        super().__init__(text, parent)
        self._dragging = False
        self._last_pos = QPoint()
        self.setCursor(Qt.OpenHandCursor)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.LeftButton:
            self._dragging = True
            self._last_pos = event.position().toPoint()
            self.setCursor(Qt.ClosedHandCursor)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging:
            cur = event.position().toPoint()
            dx = (cur.x() - self._last_pos.x()) / max(100, self.width()) * 100.0
            dy = (cur.y() - self._last_pos.y()) / max(100, self.height()) * 100.0
            self._last_pos = cur
            self.dragged_pct.emit(dx, dy)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.LeftButton:
            self._dragging = False
            self.setCursor(Qt.OpenHandCursor)
        super().mouseReleaseEvent(event)


class PreviewLyricsWorker(QThread):
    progress = Signal(int, str)
    finished_lyrics = Signal(str, object)

    def __init__(
        self,
        track_key: str,
        ingested: IngestedTrack,
        *,
        language_mode: str = "vi",
        auto_fetch_online_lyrics: bool = True,
        parent=None,
    ):
        super().__init__(parent)
        self.track_key = track_key
        self.ingested = ingested
        self.language_mode = language_mode
        self.auto_fetch_online_lyrics = auto_fetch_online_lyrics

    def run(self) -> None:
        try:
            doc = build_lyrics_document(
                self.ingested,
                enable_karaoke=True,
                language_mode=self.language_mode,
                auto_fetch_online_lyrics=self.auto_fetch_online_lyrics,
                progress_cb=lambda p, m: self.progress.emit(p, m),
            )
            self.finished_lyrics.emit(self.track_key, doc)
        except Exception as exc:
            print(f"[PreviewLyricsWorker] {exc}")
            self.finished_lyrics.emit(self.track_key, None)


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
        text_style: TextStyleConfig,
        custom_cover: str,
        custom_title: str,
        custom_artist: str,
        custom_remix: str,
        custom_lyrics: str,
        cached_single_lyrics: LyricsDocument | None,
        enable_karaoke: bool,
        language_mode: str = "vi",
        auto_fetch_online_lyrics: bool = True,
        parent=None,
    ):
        super().__init__(parent)
        self.audio_files = audio_files
        self.template_id = template_id
        self.theme_id = theme_id
        self.text_style = text_style
        self.custom_cover = custom_cover
        self.custom_title = custom_title
        self.custom_artist = custom_artist
        self.custom_remix = custom_remix
        self.custom_lyrics = custom_lyrics
        self.cached_single_lyrics = cached_single_lyrics
        self.enable_karaoke = enable_karaoke
        self.language_mode = language_mode
        self.auto_fetch_online_lyrics = auto_fetch_online_lyrics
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
                single = total == 1
                reuse_doc = (
                    self.cached_single_lyrics
                    if (single and self.enable_karaoke and self.cached_single_lyrics and not self.cached_single_lyrics.is_instrumental)
                    else None
                )
                session = prepare_session(
                    apath,
                    template_id=self.template_id,
                    theme_id=self.theme_id,
                    text_style=self.text_style,
                    custom_cover_path=(self.custom_cover if single and self.custom_cover else None),
                    custom_title=(self.custom_title if single else ""),
                    custom_artist=(self.custom_artist if single else ""),
                    custom_remix_tag=(self.custom_remix if single else ""),
                    custom_lyrics_text=(self.custom_lyrics if single else ""),
                    existing_lyrics_doc=reuse_doc,
                    enable_karaoke=self.enable_karaoke,
                    language_mode=self.language_mode,
                    auto_fetch_online_lyrics=self.auto_fetch_online_lyrics,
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
        self.setWindowTitle("Music Visualizer Studio — Sóng Nhạc & Hiệu Ứng Text Karaoke")
        self.resize(1340, 860)
        self.profile = detect_device_profile()
        self.audio_queue: list[str] = []
        self.preview_session: PreparedRenderSession | None = None
        self.render_worker: QueueRenderWorker | None = None
        self.lyrics_worker: PreviewLyricsWorker | None = None

        # Cached preview artifacts per track so tweaking UI sliders takes <15ms
        self._cached_track_key: str = ""
        self._cached_ingested: IngestedTrack | None = None
        self._cached_spectrum: AudioSpectrumData | None = None
        self._cached_real_lyrics: LyricsDocument | None = None

        self._active_rgb: tuple[int, int, int] = (255, 255, 255)
        self._inactive_rgb: tuple[int, int, int] = (210, 222, 238)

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
            QScrollArea { border: none; background-color: transparent; }
            QListWidget, QPlainTextEdit, QLineEdit, QComboBox, QSpinBox {
                background-color: #0e1828; color: #eef5ff; border: 1px solid #2b4466;
                border-radius: 8px; padding: 5px 8px;
            }
            QListWidget::item { padding: 7px; border-radius: 6px; margin-bottom: 2px; }
            QListWidget::item:selected { background-color: #1f4870; color: #8ff7e8; font-weight: 700; }
            QPushButton {
                background-color: #1e324d; color: #f4f8ff; border: 1px solid #35547a;
                border-radius: 8px; padding: 6px 12px; font-weight: 600;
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

        # Header bar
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

        splitter = QSplitter(Qt.Horizontal, root)
        splitter.setContentsMargins(14, 12, 14, 14)
        main_lay.addWidget(splitter, 1)

        # Scrollable LEFT COLUMN so controls stay clean on 720p & 1080p screens
        left_scroll = QScrollArea(splitter)
        left_scroll.setWidgetResizable(True)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        left_panel = QWidget()
        left_panel.setStyleSheet("background-color: #0b121e;")
        l_lay = QVBoxLayout(left_panel)
        l_lay.setContentsMargins(0, 0, 10, 0)
        l_lay.setSpacing(10)
        left_scroll.setWidget(left_panel)

        # STEP 1: Drop Music
        step1_card = QFrame(left_panel)
        step1_card.setObjectName("panelCard")
        s1_lay = QVBoxLayout(step1_card)
        s1_lay.setContentsMargins(14, 11, 14, 11)
        s1_title = QLabel("BƯỚC 1 — Đưa Nhạc Vào (Tự nhận Ảnh bìa, Tên bài & Lời Karaoke)", step1_card)
        s1_title.setStyleSheet("font-size: 13px; font-weight: 800; color: #8ad7ff;")
        s1_lay.addWidget(s1_title)

        self.drop_zone = AudioDropFrame(step1_card)
        dz_lay = QHBoxLayout(self.drop_zone)
        dz_lay.setContentsMargins(12, 10, 12, 10)
        self.lbl_drop_info = QLabel(
            "Kéo thả file .mp3 / .wav / .m4a / .flac vào đây\n(Hỗ trợ chọn 1 bài hoặc nhiều bài chạy hàng đợi)",
            self.drop_zone,
        )
        self.lbl_drop_info.setWordWrap(True)
        self.lbl_drop_info.setStyleSheet("color: #b7cde8; font-size: 12px;")
        dz_lay.addWidget(self.lbl_drop_info, 1)

        btn_pick_audio = QPushButton("📂 Chọn Nhạc...", self.drop_zone)
        btn_pick_audio.clicked.connect(self._pick_audio_files)
        dz_lay.addWidget(btn_pick_audio)
        self.drop_zone.files_dropped.connect(self._set_audio_files)
        s1_lay.addWidget(self.drop_zone)

        lang_row = QHBoxLayout()
        lang_row.addWidget(QLabel("Ngôn ngữ AI:", step1_card))
        self.combo_lang = QComboBox(step1_card)
        self.combo_lang.addItem("🇻🇳 Tiếng Việt (VinAI PhoWhisper — Khuyên dùng)", "vi")
        self.combo_lang.addItem("🌐 Tự động (Đa ngôn ngữ)", "auto")
        self.combo_lang.addItem("🇬🇧 Tiếng Anh (Whisper Large-v3-Turbo)", "en")
        self.combo_lang.currentIndexChanged.connect(lambda _: self._reload_track_with_overrides())
        lang_row.addWidget(self.combo_lang, 1)

        btn_quick_lyrics = QPushButton("📝 Dán lời gốc (Khớp 100%)", step1_card)
        btn_quick_lyrics.setToolTip("Dán lời bài hát chuẩn để AI căn khớp chính xác từng chữ 100% bằng Stable-TS GPU")
        btn_quick_lyrics.clicked.connect(self._open_lyrics_editor)
        lang_row.addWidget(btn_quick_lyrics)
        s1_lay.addLayout(lang_row)

        self.chk_online_lyrics = QCheckBox("🌐 Tự động tra lời gốc chuẩn (LRCLIB) rồi căn khớp GPU (Khuyên bật)", step1_card)
        self.chk_online_lyrics.setChecked(True)
        self.chk_online_lyrics.toggled.connect(lambda _: self._reload_track_with_overrides())
        s1_lay.addWidget(self.chk_online_lyrics)

        self.lbl_lyrics_status = QLabel("🎙️ Trạng thái lời bài hát: Đang chờ chọn nhạc", step1_card)
        self.lbl_lyrics_status.setWordWrap(True)
        self.lbl_lyrics_status.setStyleSheet("color: #9ec0e6; font-size: 11.5px; font-weight: 600;")
        s1_lay.addWidget(self.lbl_lyrics_status)
        l_lay.addWidget(step1_card)

        # STEP 2: Template & Wave Color Theme
        step2_card = QFrame(left_panel)
        step2_card.setObjectName("panelCard")
        s2_lay = QVBoxLayout(step2_card)
        s2_lay.setContentsMargins(14, 11, 14, 11)
        all_tmpls = list_templates()
        n_all = len(all_tmpls)
        n_16_9 = sum(1 for t in all_tmpls if t.aspect_ratio == "16:9")
        n_9_16 = sum(1 for t in all_tmpls if t.aspect_ratio == "9:16")

        s2_hdr = QHBoxLayout()
        s2_title = QLabel(f"BƯỚC 2 — Chọn Mẫu Sóng Nhạc ({n_all} mẫu) & Bảng Màu", step2_card)
        s2_title.setStyleSheet("font-size: 13px; font-weight: 800; color: #8ad7ff;")
        s2_hdr.addWidget(s2_title)
        s2_hdr.addStretch(1)
        self.combo_aspect_filter = QComboBox(step2_card)
        self.combo_aspect_filter.addItem(f"Tất cả ({n_all})", "all")
        self.combo_aspect_filter.addItem(f"16:9 Ngang ({n_16_9})", "16:9")
        self.combo_aspect_filter.addItem(f"9:16 Dọc ({n_9_16})", "9:16")
        self.combo_aspect_filter.currentIndexChanged.connect(lambda _: self._populate_template_list())
        s2_hdr.addWidget(self.combo_aspect_filter)
        s2_lay.addLayout(s2_hdr)

        self.template_list = QListWidget(step2_card)
        self.template_list.setWordWrap(True)
        self.template_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.template_list.setMinimumHeight(185)
        self._populate_template_list(initial=True)
        self.template_list.currentRowChanged.connect(lambda _: self._rebuild_template_context())
        s2_lay.addWidget(self.template_list)

        theme_row = QHBoxLayout()
        theme_row.addWidget(QLabel("Màu sóng:", step2_card))
        self.combo_theme = QComboBox(step2_card)
        for th in list_themes():
            self.combo_theme.addItem(th.name_vi, th.id)
        self.combo_theme.currentIndexChanged.connect(lambda _: self._rebuild_template_context())
        theme_row.addWidget(self.combo_theme, 1)

        self.chk_karaoke = QCheckBox("Hiển thị Text Lời", step2_card)
        self.chk_karaoke.setChecked(True)
        self.chk_karaoke.toggled.connect(lambda _: self._rebuild_template_context())
        theme_row.addWidget(self.chk_karaoke)
        s2_lay.addLayout(theme_row)
        l_lay.addWidget(step2_card)

        # STEP 3: 5 Text Effects + Font Size + Text Colors + Position X/Y
        step3_card = QFrame(left_panel)
        step3_card.setObjectName("panelCard")
        s3_lay = QVBoxLayout(step3_card)
        s3_lay.setContentsMargins(14, 11, 14, 11)
        s3_lay.setSpacing(8)

        s3_title = QLabel("BƯỚC 3 — Hiệu Ứng Text, Cỡ Chữ, Màu Chữ & Vị Trí Đặt Text", step3_card)
        s3_title.setStyleSheet("font-size: 13px; font-weight: 800; color: #ffd166;")
        s3_lay.addWidget(s3_title)

        # 5 Effects Combo
        eff_row = QHBoxLayout()
        eff_row.addWidget(QLabel("Hiệu ứng Text:", step3_card))
        self.combo_effect = QComboBox(step3_card)
        for eff_id, eff_label in TEXT_EFFECTS:
            self.combo_effect.addItem(eff_label, eff_id)
        self.combo_effect.currentIndexChanged.connect(lambda _: self._apply_live_text_style())
        eff_row.addWidget(self.combo_effect, 1)
        s3_lay.addLayout(eff_row)

        # Font Size Scale (50% .. 200%)
        sz_row = QHBoxLayout()
        sz_row.addWidget(QLabel("Cỡ chữ (%):", step3_card))
        self.slider_font_scale = QSlider(Qt.Horizontal, step3_card)
        self.slider_font_scale.setRange(50, 200)
        self.slider_font_scale.setValue(100)
        sz_row.addWidget(self.slider_font_scale, 1)
        self.spin_font_scale = QSpinBox(step3_card)
        self.spin_font_scale.setRange(50, 200)
        self.spin_font_scale.setSuffix(" %")
        self.spin_font_scale.setValue(100)
        sz_row.addWidget(self.spin_font_scale)
        self.slider_font_scale.valueChanged.connect(self.spin_font_scale.setValue)
        self.spin_font_scale.valueChanged.connect(self.slider_font_scale.setValue)
        self.spin_font_scale.valueChanged.connect(lambda _: self._apply_live_text_style())
        s3_lay.addLayout(sz_row)

        # Active & Inactive Colors + Quick Swatches
        col_row = QHBoxLayout()
        col_row.addWidget(QLabel("Màu chữ:", step3_card))
        self.btn_active_color = QPushButton("Màu Sáng (#FFFFFF)", step3_card)
        self.btn_active_color.clicked.connect(self._pick_active_color)
        col_row.addWidget(self.btn_active_color)

        self.btn_inactive_color = QPushButton("Chữ Mờ (#D2DEEE)", step3_card)
        self.btn_inactive_color.clicked.connect(self._pick_inactive_color)
        col_row.addWidget(self.btn_inactive_color)
        s3_lay.addLayout(col_row)

        swatch_row = QHBoxLayout()
        swatch_row.addWidget(QLabel("Màu nhanh:", step3_card))
        for sw_label, sw_rgb in QUICK_COLOR_SWATCHES:
            b_sw = QPushButton(sw_label, step3_card)
            hex_c = rgb_to_hex(sw_rgb)
            ink = "#0b121e" if (0.299 * sw_rgb[0] + 0.587 * sw_rgb[1] + 0.114 * sw_rgb[2]) > 150 else "#ffffff"
            b_sw.setStyleSheet(
                f"background-color: {hex_c}; color: {ink}; border-radius: 6px; padding: 3px 7px; font-size: 11px; font-weight: 800;"
            )
            b_sw.clicked.connect(lambda _=False, c=sw_rgb: self._set_active_rgb(c))
            swatch_row.addWidget(b_sw)
        swatch_row.addStretch(1)
        s3_lay.addLayout(swatch_row)
        self._refresh_color_buttons()

        # Position Preset + X/Y Offset Sliders
        pos_row = QHBoxLayout()
        pos_row.addWidget(QLabel("Vị trí Text:", step3_card))
        self.combo_pos = QComboBox(step3_card)
        for pos_id, pos_label in POSITION_PRESETS:
            self.combo_pos.addItem(pos_label, pos_id)
        self.combo_pos.currentIndexChanged.connect(lambda _: self._apply_live_text_style())
        pos_row.addWidget(self.combo_pos, 1)

        btn_reset_pos = QPushButton("↺ Reset Vị Trí", step3_card)
        btn_reset_pos.clicked.connect(self._reset_text_position)
        pos_row.addWidget(btn_reset_pos)
        s3_lay.addLayout(pos_row)

        xy_row = QHBoxLayout()
        xy_row.addWidget(QLabel("Ngang X:", step3_card))
        self.slider_pos_x = QSlider(Qt.Horizontal, step3_card)
        self.slider_pos_x.setRange(-50, 50)
        self.slider_pos_x.setValue(0)
        xy_row.addWidget(self.slider_pos_x, 1)
        self.spin_pos_x = QSpinBox(step3_card)
        self.spin_pos_x.setRange(-50, 50)
        self.spin_pos_x.setSuffix(" %")
        xy_row.addWidget(self.spin_pos_x)

        xy_row.addSpacing(8)
        xy_row.addWidget(QLabel("Dọc Y:", step3_card))
        self.slider_pos_y = QSlider(Qt.Horizontal, step3_card)
        self.slider_pos_y.setRange(-50, 50)
        self.slider_pos_y.setValue(0)
        xy_row.addWidget(self.slider_pos_y, 1)
        self.spin_pos_y = QSpinBox(step3_card)
        self.spin_pos_y.setRange(-50, 50)
        self.spin_pos_y.setSuffix(" %")
        xy_row.addWidget(self.spin_pos_y)

        self.slider_pos_x.valueChanged.connect(self.spin_pos_x.setValue)
        self.spin_pos_x.valueChanged.connect(self.slider_pos_x.setValue)
        self.spin_pos_x.valueChanged.connect(lambda _: self._apply_live_text_style())
        self.slider_pos_y.valueChanged.connect(self.spin_pos_y.setValue)
        self.spin_pos_y.valueChanged.connect(self.slider_pos_y.setValue)
        self.spin_pos_y.valueChanged.connect(lambda _: self._apply_live_text_style())
        s3_lay.addLayout(xy_row)

        sync_row = QHBoxLayout()
        sync_row.addWidget(QLabel("Khớp nhịp (ms):", step3_card))
        self.slider_sync_ms = QSlider(Qt.Horizontal, step3_card)
        self.slider_sync_ms.setRange(-1500, 1500)
        self.slider_sync_ms.setSingleStep(50)
        self.slider_sync_ms.setValue(0)
        sync_row.addWidget(self.slider_sync_ms, 1)
        self.spin_sync_ms = QSpinBox(step3_card)
        self.spin_sync_ms.setRange(-1500, 1500)
        self.spin_sync_ms.setSingleStep(50)
        self.spin_sync_ms.setSuffix(" ms")
        self.spin_sync_ms.setToolTip("Âm (-ms) = Lời hiện sớm hơn | Dương (+ms) = Lời hiện trễ hơn")
        sync_row.addWidget(self.spin_sync_ms)
        self.slider_sync_ms.valueChanged.connect(self.spin_sync_ms.setValue)
        self.spin_sync_ms.valueChanged.connect(self.slider_sync_ms.setValue)
        self.spin_sync_ms.valueChanged.connect(lambda _: self._apply_live_text_style())
        s3_lay.addLayout(sync_row)

        drag_tip = QLabel("💡 Mẹo: Kéo chuột trên khung Xem trước để đặt vị trí Text; chỉnh 'Khớp nhịp (ms)' nếu muốn chữ chạy sớm/trễ hơn nhạc.", step3_card)
        drag_tip.setWordWrap(True)
        drag_tip.setStyleSheet("color: #8ab0d8; font-size: 11px;")
        s3_lay.addWidget(drag_tip)
        l_lay.addWidget(step3_card)

        # Collapsible Custom Cover / Manual Lyrics Drawer
        self.btn_toggle_adv = QPushButton("▸ Tùy chỉnh thêm (Đổi ảnh bìa / Sửa tên bài / Xem & sửa lời bài hát)", left_panel)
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
            "Bỏ trống = AI tự nghe chép lời trên GPU.\n"
            "Hoặc dán lời bài hát chuẩn (.txt / .lrc / .srt) vào đây rồi bấm nút Cập nhật bên dưới..."
        )
        self.txt_lyrics.setMinimumHeight(105)
        adv_lay.addWidget(self.txt_lyrics)

        btn_apply_adv = QPushButton("🔄 Áp dụng Ảnh / Tên / Lời Đã Nhập", self.adv_card)
        btn_apply_adv.clicked.connect(self._reload_track_with_overrides)
        adv_lay.addWidget(btn_apply_adv)
        l_lay.addWidget(self.adv_card)
        l_lay.addStretch(1)

        # RIGHT COLUMN: Live Draggable Preview + Scrubber + Render Button
        right_panel = QFrame(splitter)
        right_panel.setObjectName("panelCard")
        r_lay = QVBoxLayout(right_panel)
        r_lay.setContentsMargins(16, 14, 16, 14)
        r_lay.setSpacing(10)

        p_top = QHBoxLayout()
        p_lbl = QLabel("👁️ Xem Trước Thực Tế (Kéo chuột trên khung để đặt vị trí chữ)", right_panel)
        p_lbl.setStyleSheet("font-size: 13.5px; font-weight: 800; color: #8ad7ff;")
        p_top.addWidget(p_lbl)
        p_top.addStretch(1)

        btn_jump_intro = QPushButton("Intro (0:03)", right_panel)
        btn_jump_intro.clicked.connect(lambda: self._jump_preview_sec(3.0))
        p_top.addWidget(btn_jump_intro)

        btn_jump_vocal = QPushButton("Vào Lời / Điệp Khúc", right_panel)
        btn_jump_vocal.clicked.connect(self._jump_to_vocal_preview)
        p_top.addWidget(btn_jump_vocal)
        r_lay.addLayout(p_top)

        self.lbl_preview = DraggablePreviewLabel(
            "Thả 1 file nhạc ở Bước 1 để xem trước ngay bố cục Mẫu & Hiệu ứng Text tại đây",
            right_panel,
        )
        self.lbl_preview.setAlignment(Qt.AlignCenter)
        self.lbl_preview.setMinimumSize(540, 360)
        self.lbl_preview.setStyleSheet(
            "background-color: #080d16; border: 1px solid #22354f; border-radius: 10px; color: #7e97b8;"
        )
        self.lbl_preview.dragged_pct.connect(self._on_preview_dragged)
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

        splitter.setStretchFactor(0, 46)
        splitter.setStretchFactor(1, 54)

    def _current_text_style(self) -> TextStyleConfig:
        return TextStyleConfig(
            effect_id=str(self.combo_effect.currentData() or "karaoke_wipe"),
            font_scale=self.spin_font_scale.value() / 100.0,
            active_color=self._active_rgb,
            inactive_color=self._inactive_rgb,
            stroke_width=2,
            position_preset=str(self.combo_pos.currentData() or "template_default"),
            offset_x_pct=float(self.spin_pos_x.value()),
            offset_y_pct=float(self.spin_pos_y.value()),
            sync_offset_ms=int(self.spin_sync_ms.value()),
        )

    def _refresh_color_buttons(self) -> None:
        act_hex = rgb_to_hex(self._active_rgb)
        act_ink = "#0b121e" if (0.299 * self._active_rgb[0] + 0.587 * self._active_rgb[1] + 0.114 * self._active_rgb[2]) > 150 else "#ffffff"
        self.btn_active_color.setText(f"Màu Sáng ({act_hex})")
        self.btn_active_color.setStyleSheet(
            f"background-color: {act_hex}; color: {act_ink}; font-weight: 800; border-radius: 7px; padding: 6px 10px;"
        )

        inact_hex = rgb_to_hex(self._inactive_rgb)
        inact_ink = "#0b121e" if (0.299 * self._inactive_rgb[0] + 0.587 * self._inactive_rgb[1] + 0.114 * self._inactive_rgb[2]) > 150 else "#ffffff"
        self.btn_inactive_color.setText(f"Chữ Mờ ({inact_hex})")
        self.btn_inactive_color.setStyleSheet(
            f"background-color: {inact_hex}; color: {inact_ink}; font-weight: 700; border-radius: 7px; padding: 6px 10px;"
        )

    def _set_active_rgb(self, rgb: tuple[int, int, int]) -> None:
        self._active_rgb = rgb
        self._refresh_color_buttons()
        self._apply_live_text_style()

    def _pick_active_color(self) -> None:
        col = QColorDialog.getColor(QColor(*self._active_rgb), self, "Chọn màu chữ đang hát (Active Color)")
        if col.isValid():
            self._set_active_rgb((col.red(), col.green(), col.blue()))

    def _pick_inactive_color(self) -> None:
        col = QColorDialog.getColor(QColor(*self._inactive_rgb), self, "Chọn màu chữ chưa hát (Inactive Color)")
        if col.isValid():
            self._inactive_rgb = (col.red(), col.green(), col.blue())
            self._refresh_color_buttons()
            self._apply_live_text_style()

    def _reset_text_position(self) -> None:
        self.combo_pos.setCurrentIndex(0)
        self.spin_pos_x.setValue(0)
        self.spin_pos_y.setValue(0)
        self._apply_live_text_style()

    def _on_preview_dragged(self, dx_pct: float, dy_pct: float) -> None:
        new_x = max(-50, min(50, int(round(self.spin_pos_x.value() + dx_pct))))
        new_y = max(-50, min(50, int(round(self.spin_pos_y.value() + dy_pct))))
        self.spin_pos_x.blockSignals(True)
        self.slider_pos_x.blockSignals(True)
        self.spin_pos_y.blockSignals(True)
        self.slider_pos_y.blockSignals(True)
        self.spin_pos_x.setValue(new_x)
        self.slider_pos_x.setValue(new_x)
        self.spin_pos_y.setValue(new_y)
        self.slider_pos_y.setValue(new_y)
        self.spin_pos_x.blockSignals(False)
        self.slider_pos_x.blockSignals(False)
        self.spin_pos_y.blockSignals(False)
        self.slider_pos_y.blockSignals(False)
        self._apply_live_text_style()

    def _apply_live_text_style(self) -> None:
        if self.preview_session is None:
            return
        self.preview_session.set_text_style(self._current_text_style())
        self._render_preview_at(self.slider_time.value() / 10.0)

    def _populate_template_list(self, *, initial: bool = False) -> None:
        prev_id = None if initial else self._selected_template_id()
        aspect = str(self.combo_aspect_filter.currentData() or "all")
        self.template_list.blockSignals(True)
        self.template_list.clear()
        select_row = 0
        for tmpl in list_templates():
            if aspect != "all" and tmpl.aspect_ratio != aspect:
                continue
            item = QListWidgetItem(f"🎬 {tmpl.display_name_vi}\n{tmpl.description_vi}")
            item.setData(Qt.UserRole, tmpl.template_id)
            self.template_list.addItem(item)
            if prev_id and tmpl.template_id == prev_id:
                select_row = self.template_list.count() - 1
        if self.template_list.count() > 0:
            self.template_list.setCurrentRow(select_row)
        self.template_list.blockSignals(False)
        if not initial:
            self._rebuild_template_context()

    def _selected_template_id(self) -> str:
        item = self.template_list.currentItem()
        return str(item.data(Qt.UserRole)) if item else "supercar_dual_wing"

    def _selected_theme_id(self) -> str:
        return str(self.combo_theme.currentData() or "sunset_rainbow")

    def _toggle_advanced(self, checked: bool) -> None:
        self.adv_card.setVisible(checked)
        self.btn_toggle_adv.setText(
            ("▾ " if checked else "▸ ")
            + "Tùy chỉnh thêm (Đổi ảnh bìa / Sửa tên bài / Xem & sửa lời bài hát)"
        )

    def _open_device_dialog(self) -> None:
        dlg = DeviceResourceDialog(self, mandatory_gate=False)
        dlg.exec()
        self.profile = detect_device_profile(force_refresh=True)
        self.lbl_hw_badge.setText(f"⚡ {self.profile.summary_vi()}")
        if self.audio_queue:
            self._reload_track_with_overrides()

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
            self._reload_track_with_overrides()

    def _set_audio_files(self, files: list[str]) -> None:
        self.audio_queue = list(files)
        if len(files) == 1:
            p = Path(files[0])
            self.lbl_drop_info.setText(f"✅ Đã chọn: {p.name}\n({p.parent})")
        else:
            self.lbl_drop_info.setText(
                f"✅ Đã nạp hàng đợi {len(files)} bài nhạc\n(Bài đầu: {Path(files[0]).name})"
            )
        self.btn_render.setEnabled(True)
        self.txt_lyrics.clear()
        self._reload_track_with_overrides()

    def _open_lyrics_editor(self) -> None:
        self.btn_toggle_adv.setChecked(True)
        self.txt_lyrics.setFocus()

    def _selected_language_mode(self) -> str:
        return str(self.combo_lang.currentData() or "vi")

    def _reload_track_with_overrides(self) -> None:
        if not self.audio_queue:
            return
        try:
            audio_p = self.audio_queue[0]
            theme = get_theme(self._selected_theme_id())
            custom_txt = self.txt_lyrics.toPlainText().strip()
            lang_mode = self._selected_language_mode()
            online_on = self.chk_online_lyrics.isChecked()
            track_key = f"{audio_p}|{lang_mode}|{int(online_on)}|{custom_txt}"

            ingested = ingest_audio_track(
                audio_p,
                custom_cover_path=self.edt_cover.text().strip() or None,
                custom_title=self.edt_title.text().strip(),
                custom_artist=self.edt_artist.text().strip(),
                custom_remix_tag=self.edt_remix.text().strip(),
                custom_lyrics_text=custom_txt,
                theme_artwork_name=theme.default_artwork,
            )
            self._cached_ingested = ingested
            self._cached_spectrum = analyze_spectrum(ingested.audio_path, fps=15, n_bands=72)
            self._cached_track_key = track_key
            self._cached_real_lyrics = None

            if ingested.pretimed_lyrics is not None:
                self._cached_real_lyrics = ingested.pretimed_lyrics
                n_lines = sum(len(b.lines) for b in self._cached_real_lyrics.blocks)
                self.lbl_lyrics_status.setText(f"✅ Đã nạp sẵn {n_lines} câu lời bài hát có mốc thời gian.")
                self.lbl_lyrics_status.setStyleSheet("color: #3ddc97; font-size: 11.5px; font-weight: 700;")
                self._rebuild_template_context(jump_to_lyrics=True)
                return

            has_whisper = best_installed_whisper_model_dir() is not None
            if custom_txt or has_whisper:
                self.lbl_lyrics_status.setText("⏳ AI đang tách giọng & nhận diện lời Karaoke trên GPU...")
                self.lbl_lyrics_status.setStyleSheet("color: #ffd166; font-size: 11.5px; font-weight: 700;")
                self._rebuild_template_context(waiting_ai=True, jump_to_lyrics=True)
                self._start_background_lyrics(track_key, ingested)
            else:
                self.lbl_lyrics_status.setText(
                    "⚠️ Máy chưa cài gói AI Karaoke & chưa có lời (.lrc/.txt). Mở 'Gói Cài Thêm' hoặc dán lời vào 'Tùy chỉnh thêm'."
                )
                self.lbl_lyrics_status.setStyleSheet("color: #ff9f68; font-size: 11.5px; font-weight: 700;")
                self._rebuild_template_context(waiting_ai=False, jump_to_lyrics=True)
        except Exception as exc:
            self.lbl_preview.setText(f"Không thể nạp file nhạc:\n{exc}")

    def _start_background_lyrics(self, track_key: str, ingested: IngestedTrack) -> None:
        self.lyrics_worker = PreviewLyricsWorker(
            track_key,
            ingested,
            language_mode=self._selected_language_mode(),
            auto_fetch_online_lyrics=self.chk_online_lyrics.isChecked(),
            parent=self,
        )
        self.lyrics_worker.progress.connect(self._on_bg_lyrics_progress)
        self.lyrics_worker.finished_lyrics.connect(self._on_bg_lyrics_done)
        self.lyrics_worker.start()

    def _on_bg_lyrics_progress(self, pct: int, msg: str) -> None:
        if self.render_worker is None or not self.render_worker.isRunning():
            self.progress_bar.setValue(max(5, min(95, pct)))
            self.progress_bar.setFormat(f"🎙️ {msg}")

    def _on_bg_lyrics_done(self, track_key: str, doc_obj: object) -> None:
        if track_key != self._cached_track_key:
            return
        if self.render_worker is None or not self.render_worker.isRunning():
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat("Sẵn sàng tạo video")

        if isinstance(doc_obj, LyricsDocument) and not doc_obj.is_instrumental and doc_obj.blocks:
            self._cached_real_lyrics = doc_obj
            n_lines = sum(len(b.lines) for b in doc_obj.blocks)
            self.lbl_lyrics_status.setText(
                f"✅ Đã nhận diện {n_lines} câu hát Karaoke! (Mở 'Tùy chỉnh thêm' nếu muốn xem/sửa chữ)"
            )
            self.lbl_lyrics_status.setStyleSheet("color: #3ddc97; font-size: 11.5px; font-weight: 700;")
            if not self.txt_lyrics.toPlainText().strip():
                lrc_preview = []
                for b in doc_obj.blocks:
                    for ln in b.lines:
                        mm = int(ln.start_sec // 60)
                        ss = ln.start_sec - mm * 60
                        lrc_preview.append(f"[{mm:02d}:{ss:05.2f}] {ln.text}")
                self.txt_lyrics.setPlainText("\n".join(lrc_preview))
            self._rebuild_template_context(jump_to_lyrics=True)
        else:
            self.lbl_lyrics_status.setText(
                "ℹ️ Không phát hiện giọng hát rõ (Instrumental) hoặc chưa có lời. Bạn có thể dán lời thủ công ở 'Tùy chỉnh thêm'."
            )
            self.lbl_lyrics_status.setStyleSheet("color: #9ec0e6; font-size: 11.5px; font-weight: 600;")
            self._rebuild_template_context(waiting_ai=False)

    def _rebuild_template_context(self, *, waiting_ai: bool = False, jump_to_lyrics: bool = False) -> None:
        if not self.audio_queue or self._cached_ingested is None or self._cached_spectrum is None:
            return
        try:
            tmpl_id = self._selected_template_id()
            prev_res = "540x960" if get_template(tmpl_id).aspect_ratio == "9:16" else "960x540"

            if not self.chk_karaoke.isChecked():
                lyrics_for_preview = LyricsDocument(
                    title=self._cached_ingested.title,
                    artist=self._cached_ingested.artist,
                    remix_tag=self._cached_ingested.remix_tag,
                    duration_sec=self._cached_ingested.duration_sec,
                    is_instrumental=True,
                )
            elif self._cached_real_lyrics is not None:
                lyrics_for_preview = self._cached_real_lyrics
            else:
                lyrics_for_preview = _make_placeholder_preview_lyrics(self._cached_ingested, waiting_ai=waiting_ai)

            self.preview_session = prepare_session(
                self.audio_queue[0],
                template_id=tmpl_id,
                theme_id=self._selected_theme_id(),
                text_style=self._current_text_style(),
                custom_cover_path=self.edt_cover.text().strip() or None,
                custom_title=self.edt_title.text().strip(),
                custom_artist=self.edt_artist.text().strip(),
                custom_remix_tag=self.edt_remix.text().strip(),
                existing_lyrics_doc=lyrics_for_preview,
                existing_spectrum=self._cached_spectrum,
                enable_karaoke=self.chk_karaoke.isChecked(),
                fps=15,
                resolution=prev_res,
            )

            dur = max(5.0, self.preview_session.spectrum.duration_sec)
            self.slider_time.blockSignals(True)
            self.slider_time.setRange(0, int(dur * 10))
            if jump_to_lyrics and not lyrics_for_preview.is_instrumental and lyrics_for_preview.blocks:
                target_t = min(dur - 0.3, lyrics_for_preview.blocks[0].lines[0].start_sec + 0.8)
            else:
                target_t = min(dur - 0.3, self.slider_time.value() / 10.0)
            self.slider_time.setValue(int(target_t * 10))
            self.slider_time.blockSignals(False)
            self._render_preview_at(target_t)
        except Exception as exc:
            self.lbl_preview.setText(f"Không thể tạo bản xem trước:\n{exc}")

    def _on_slider_changed(self, val: int) -> None:
        self._render_preview_at(val / 10.0)

    def _jump_preview_sec(self, sec: float) -> None:
        self.slider_time.setValue(int(sec * 10))

    def _jump_to_vocal_preview(self) -> None:
        if self.preview_session and not self.preview_session.lyrics.is_instrumental and self.preview_session.lyrics.blocks:
            first_line = self.preview_session.lyrics.blocks[0].lines[0]
            self._jump_preview_sec((first_line.start_sec + first_line.end_sec) * 0.5)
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
            text_style=self._current_text_style(),
            custom_cover=self.edt_cover.text().strip(),
            custom_title=self.edt_title.text().strip(),
            custom_artist=self.edt_artist.text().strip(),
            custom_remix=self.edt_remix.text().strip(),
            custom_lyrics=self.txt_lyrics.toPlainText().strip(),
            cached_single_lyrics=self._cached_real_lyrics,
            enable_karaoke=self.chk_karaoke.isChecked(),
            language_mode=self._selected_language_mode(),
            auto_fetch_online_lyrics=self.chk_online_lyrics.isChecked(),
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
