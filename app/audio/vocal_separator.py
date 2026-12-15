"""Device-adaptive vocal separation (UVR-MDX ONNX / Demucs fallback)."""
from __future__ import annotations

from pathlib import Path
import subprocess

import librosa
import numpy as np
from scipy.signal.windows import hann as periodic_hann
import soundfile as sf

from app.core.device_profiler import DeviceProfile, detect_device_profile
from app.runtime_paths import bin_path, find_ffmpeg, subprocess_hidden_kwargs, temp_path
from app.services.resource_catalog import is_resource_installed

DIM_F = 3072
DIM_T = 256
N_FFT = DIM_F * 2
HOP = 1024
SR = 44100


def _decode_stereo_44k(audio_path: Path) -> np.ndarray:
    ffmpeg = find_ffmpeg()
    if ffmpeg:
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(audio_path),
            "-vn",
            "-ac",
            "2",
            "-ar",
            str(SR),
            "-f",
            "f32le",
            "-",
        ]
        proc = subprocess.run(cmd, capture_output=True, **subprocess_hidden_kwargs())
        if proc.returncode == 0 and proc.stdout:
            raw = np.frombuffer(proc.stdout, dtype=np.float32).copy()
            frames = raw.size // 2
            if frames > 0:
                return raw[: frames * 2].reshape(frames, 2).T
    y, _ = librosa.load(str(audio_path), sr=SR, mono=False)
    if y.ndim == 1:
        y = np.vstack([y, y])
    return y[:2].astype(np.float32)


def _select_ort_providers(profile: DeviceProfile) -> list[str]:
    import onnxruntime as ort

    avail = ort.get_available_providers()
    preferred: list[str] = []
    if profile.ai_compute_backend == "cuda" and "CUDAExecutionProvider" in avail:
        preferred.append("CUDAExecutionProvider")
    if profile.ai_compute_backend == "directml" and "DmlExecutionProvider" in avail:
        preferred.append("DmlExecutionProvider")
    for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"):
        if p in avail and p not in preferred:
            preferred.append(p)
    return preferred or ["CPUExecutionProvider"]


def separate_vocals_if_available(
    audio_path: str | Path,
    *,
    profile: DeviceProfile | None = None,
) -> Path:
    """Return isolated vocals WAV path if vocal separation add-on is installed, else original audio_path."""
    src = Path(audio_path).resolve()
    prof = profile or detect_device_profile()

    if not is_resource_installed("addon:vocal-uvr"):
        return src

    try:
        import onnxruntime as ort
    except ImportError:
        return src

    out_vocals = Path(temp_path(f"vocals_{src.stem}.wav"))
    if out_vocals.is_file() and out_vocals.stat().st_size > 40_000:
        return out_vocals

    try:
        model_file = bin_path("UVR-MDX-NET-Inst_HQ_3.onnx")
        providers = _select_ort_providers(prof)
        session = ort.InferenceSession(model_file, providers=providers)
        input_name = session.get_inputs()[0].name

        mix = _decode_stereo_44k(src)  # (2, N)
        orig_len = mix.shape[1]
        chunk_size = HOP * (DIM_T - 1)
        pad = (chunk_size - (orig_len % chunk_size)) % chunk_size
        padded = np.pad(mix, ((0, 0), (0, pad)), mode="constant")

        window = periodic_hann(N_FFT, sym=False).astype(np.float32)
        inst_chunks: list[np.ndarray] = []
        n_chunks = padded.shape[1] // chunk_size

        for idx in range(n_chunks):
            seg = padded[:, idx * chunk_size : (idx + 1) * chunk_size]
            stfts = []
            for ch in range(2):
                z = librosa.stft(seg[ch], n_fft=N_FFT, hop_length=HOP, window=window, center=True)
                z = z[:DIM_F, :DIM_T]
                stfts.extend([np.real(z), np.imag(z)])
            inp = np.stack(stfts, axis=0)[None, ...].astype(np.float32)  # (1, 4, DIM_F, DIM_T)
            pred = session.run(None, {input_name: inp})[0][0]  # (4, DIM_F, DIM_T)

            n_bins = N_FFT // 2 + 1
            rec_ch = []
            for ch in range(2):
                real_p = np.pad(pred[ch * 2], ((0, n_bins - DIM_F), (0, 0)))
                imag_p = np.pad(pred[ch * 2 + 1], ((0, n_bins - DIM_F), (0, 0)))
                spec_c = real_p + 1j * imag_p
                wav_c = librosa.istft(spec_c, hop_length=HOP, window=window, center=True, length=chunk_size)
                rec_ch.append(wav_c)
            inst_chunks.append(np.stack(rec_ch, axis=0))

        inst = np.concatenate(inst_chunks, axis=1)[:, :orig_len]
        vocals = np.clip(mix - inst, -1.0, 1.0)
        sf.write(str(out_vocals), vocals.T, SR)
        del session
        return out_vocals
    except Exception:
        return src
