# Music Visualizer Studio (`VisualizerTool` — Dạng 1 Độc Lập)

Ứng dụng Windows độc lập giúp tạo video **Sóng Nhạc (Audio Spectrum) + Lời Bài Hát Karaoke Sáng Dần Từng Từ** chỉ với **2 bước: Thả Nhạc + Chọn Mẫu**.

## Tính năng nổi bật

- **Luồng 2 bước tối giản:** Thả file nhạc (`.mp3`, `.wav`, `.m4a`, `.flac`) + Chọn Mẫu video → Tự trích ảnh bìa nhúng ID3 (hoặc tự sinh Artwork theo mẫu), tự phân tích tên bài/ca sĩ và xuất `.mp4`.
- **20 mẫu sóng nhạc** (17 mẫu 16:9 + 3 mẫu dọc 9:16): Supercar Sóng Đôi, Đĩa Than 360°, phong cách Trap Nation / NCS / Monstercat / Bass Nation / Electro House, bộ lấy cảm hứng Trapcode (Sound Keys, Form, Shine, Starglow, Particular), Synthwave 80s, Lofi Cassette, Ballad Điện Ảnh, Tối Giản HUD, Cánh Cung Halo, cùng các bản TikTok / Reels / Shorts.
- **Bước 3: Hiệu ứng chữ karaoke:** 5 hiệu ứng (Quét sáng Karaoke, Bật sáng từng từ, Hộp Pill, Sóng chữ 3D, Gõ chữ phát sáng), chỉnh cỡ chữ, màu chữ sáng/mờ, 6 vị trí đặt chữ + dịch X/Y, hoặc kéo chuột trực tiếp trên khung xem trước.
- **3 bảng màu sóng:** Cam Vàng Cầu Vồng, Tím Hồng Cyberpunk, Vàng Hoàng Kim & Ngọc Lục Bảo.
- **Tối ưu công năng theo từng loại thiết bị (`Device Profiler`):**
  - **NVIDIA GPU (GTX 16xx, RTX 20/30/40/50-series kể cả Blackwell RTX 5060):** Gói `accel:nvidia-cuda128` + xuất phần cứng `h264_nvenc`.
  - **AMD Radeon / Intel Arc / Intel Iris Xe:** Gói `accel:directml-vulkan` + xuất phần cứng `h264_amf` / `h264_qsv`.
  - **Laptop văn phòng / Máy yếu CPU-Only (RAM ≤ 8 GB):** Gói `accel:cpu-lowmem` (INT8 CPU + cơ chế xả sạch RAM trước khi mở FFmpeg).
- **Kho AI Tách Giọng Remix & Karaoke Tùy Chọn:** `UVR MDX-NET Light (67 MB)`, `Demucs 4-Stem`, và `Faster-Whisper Small / Medium / Large-v3-Turbo`.

## Cách cài đặt & sử dụng

1. Chạy `setup_tool.bat` (chỉ cần chạy lần đầu để tạo `.venv` và cài gói Lõi Bắt Buộc).
2. Nhấp đúp `run_visualizer.bat` để mở giao diện Desktop.
3. *(Tùy chọn)* Trong giao diện, bấm **`⚙️ Gói Cài Thêm & Tối Ưu Thiết Bị`** → bấm **`⚡ 1-Click Cài Trọn Bộ Tối Ưu Cho Thiết Bị Này`**.

## Sử dụng qua dòng lệnh (CLI)

```powershell
.venv\Scripts\python.exe cli.py detect
.venv\Scripts\python.exe cli.py templates
.venv\Scripts\python.exe cli.py render --audio "bai_hat.mp3" --template supercar_dual_wing
```

## Ghi chú

- Font chữ không đi kèm repo: lần đầu chạy, vào **Gói Cài Thêm** để app tự tải font mở (Montserrat, Dancing Script).
- Thư mục `.venv`, model AI và FFmpeg được tải/cài khi chạy `setup_tool.bat` hoặc từ giao diện, không lưu trong repo.
