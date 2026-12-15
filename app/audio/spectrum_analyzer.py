"""FFT spectrum and bass-pulse envelope extraction with temporal & spatial smoothing."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess

import librosa
import numpy as np
from scipy.ndimage import gaussian_filter1d

from app.runtime_paths import find_ffmpeg, subprocess_hidden_kwargs


@dataclass
class AudioSpectrumData:
    fps: int
    n_frames: int
    n_bands: int
    duration_sec: float
    # Shape: (n_frames, n_bands) normalized in [0.0, 1.0]
    bands: np.ndarray
    # Shape: (n_frames,) normalized in [0.0, 1.0]
    bass_pulse: np.ndarray


def decode_audio_mono(audio_path: str | Path, sr: int = 22050, max_duration_sec: float | None = None) -> np.ndarray:
    ffmpeg = find_ffmpeg()
    if ffmpeg:
        cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(audio_path)]
        if max_duration_sec and max_duration_sec > 0:
            cmd.extend(["-t", f"{max_duration_sec:.3f}"])
        cmd.extend(["-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"])
        proc = subprocess.run(cmd, capture_output=True, **subprocess_hidden_kwargs())
        if proc.returncode == 0 and proc.stdout:
            samples = np.frombuffer(proc.stdout, dtype=np.float32).copy()
            if samples.size > 0:
                return samples

    y, _ = librosa.load(str(audio_path), sr=sr, mono=True, duration=max_duration_sec)
    return y.astype(np.float32)


def analyze_spectrum(
    audio_path: str | Path,
    *,
    fps: int = 30,
    n_bands: int = 72,
    max_duration_sec: float | None = None,
    attack: float = 0.68,
    decay: float = 0.24,
) -> AudioSpectrumData:
    sr = 22050
    y = decode_audio_mono(audio_path, sr=sr, max_duration_sec=max_duration_sec)
    if y.size < 512:
        y = np.zeros(sr, dtype=np.float32)

    duration_sec = float(y.size / sr)
    n_frames = max(1, int(round(duration_sec * fps)))

    n_fft = 2048
    hop_length = max(64, int(round(sr / fps)))
    mel_spec = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_bands,
        fmin=32.0,
        fmax=9500.0,
        power=1.6,
    )
    log_mel = librosa.power_to_db(mel_spec + 1e-9, ref=np.max)
    # Map [-58 dB, 0 dB] -> [0, 1] for punchy, clean dynamic range
    norm_mel = np.clip((log_mel + 58.0) / 58.0, 0.0, 1.0).T.astype(np.float32)  # (time, n_bands)

    # Resample time axis cleanly to exact video frame count
    src_idx = np.linspace(0, max(0, norm_mel.shape[0] - 1), num=n_frames)
    raw_bands = np.empty((n_frames, n_bands), dtype=np.float32)
    base_x = np.arange(norm_mel.shape[0], dtype=np.float32)
    for b in range(n_bands):
        raw_bands[:, b] = np.interp(src_idx, base_x, norm_mel[:, b])

    # Spatial smoothing across frequency bars so the contour curve is organic and silky
    raw_bands = gaussian_filter1d(raw_bands, sigma=1.15, axis=1)

    # Asymmetric temporal smoothing (Fast Attack / Smooth Decay)
    smoothed = np.zeros_like(raw_bands)
    prev = np.zeros(n_bands, dtype=np.float32)
    for f in range(n_frames):
        curr = raw_bands[f]
        rising = curr > prev
        alpha = np.where(rising, attack, decay).astype(np.float32)
        prev = prev + alpha * (curr - prev)
        smoothed[f] = prev

    # Normalize overall peak gracefully while preserving quiet sections
    p99 = float(np.percentile(smoothed, 99.2)) if smoothed.size else 1.0
    if p99 > 0.05:
        smoothed = np.clip(smoothed / p99, 0.0, 1.0)

    # Extract bass pulse from lowest 10 mel bands (~32 - 160 Hz)
    raw_bass = np.mean(smoothed[:, : max(4, n_bands // 7)], axis=1)
    bass_p98 = float(np.percentile(raw_bass, 98.5)) if raw_bass.size else 1.0
    bass_pulse = np.clip(raw_bass / max(0.08, bass_p98), 0.0, 1.0) ** 1.35

    return AudioSpectrumData(
        fps=fps,
        n_frames=n_frames,
        n_bands=n_bands,
        duration_sec=duration_sec,
        bands=smoothed.astype(np.float32),
        bass_pulse=bass_pulse.astype(np.float32),
    )
