"""Device-adaptive vocal separation (overlap-trimmed UVR-MDX ONNX with bounded VRAM)."""
from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys

import librosa
import numpy as np
from scipy.signal.windows import hann as periodic_hann
import soundfile as sf

from app.core.device_profiler import DeviceProfile, detect_device_profile
from app.runtime_paths import bin_path, ensure_gpu_dll_paths, find_ffmpeg, subprocess_hidden_kwargs, temp_path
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


def _separate_with_demucs(src: Path, out_vocals: Path) -> bool:
    """Run Demucs htdemucs two-stems=vocals for studio-clean vocal isolation."""
    work_dir = Path(temp_path("demucs_work"))
    work_dir.mkdir(parents=True, exist_ok=True)
    safe_wav = work_dir / f"in_{src.stat().st_size}.wav"
    ffmpeg = find_ffmpeg()
    try:
        if ffmpeg:
            subprocess.run(
                [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(src), "-vn", "-ac", "2", "-ar", "44100", str(safe_wav)],
                check=True,
                capture_output=True,
                **subprocess_hidden_kwargs(),
            )
        else:
            cmix = _decode_stereo_44k(src)
            sf.write(str(safe_wav), cmix.T, SR)

        cmd = [
            sys.executable,
            "-m",
            "demucs",
            "--two-stems=vocals",
            "-n",
            "htdemucs",
            "-o",
            str(work_dir),
            str(safe_wav),
        ]
        proc = subprocess.run(cmd, capture_output=True, **subprocess_hidden_kwargs())
        produced = work_dir / "htdemucs" / safe_wav.stem / "vocals.wav"
        if proc.returncode == 0 and produced.is_file() and produced.stat().st_size > 40_000:
            shutil.move(str(produced), str(out_vocals))
            return True
    except Exception as exc:
        print(f"[VocalSeparator] Demucs fallback to UVR: {exc}")
    finally:
        try:
            if safe_wav.is_file():
                safe_wav.unlink()
        except Exception:
            pass
    return False


def separate_vocals_if_available(
    audio_path: str | Path,
    *,
    profile: DeviceProfile | None = None,
) -> Path:
    """Return isolated vocals WAV path (preferring studio Demucs htdemucs, fallback to UVR-MDX-NET)."""
    src = Path(audio_path).resolve()
    prof = profile or detect_device_profile()
    # Avoid re-separating an already separated vocals temp file
    if src.name.startswith(("vocals_demucs_", "vocals_v3_")):
        return src

    st = src.stat()

    # 1. Prefer studio-grade Demucs htdemucs when installed (eliminates intro synth & guitar solo bleed)
    if is_resource_installed("addon:vocal-demucs"):
        demucs_out = Path(temp_path(f"vocals_demucs_{src.stem}_{st.st_size}.wav"))
        if demucs_out.is_file() and demucs_out.stat().st_size > 40_000:
            return demucs_out
        if _separate_with_demucs(src, demucs_out):
            return demucs_out

    if not is_resource_installed("addon:vocal-uvr"):
        return src

    ensure_gpu_dll_paths()
    try:
        import onnxruntime as ort
    except Exception:
        return src

    out_vocals = Path(temp_path(f"vocals_v3_{src.stem}_{st.st_size}.wav"))
    if out_vocals.is_file() and out_vocals.stat().st_size > 40_000:
        return out_vocals

    try:
        model_file = bin_path("UVR-MDX-NET-Inst_HQ_3.onnx")
        providers = _select_ort_providers(prof)
        session = ort.InferenceSession(model_file, providers=providers)
        input_name = session.get_inputs()[0].name

        cmix = _decode_stereo_44k(src)  # (2, N)
        n_sample = cmix.shape[1]
        if n_sample < 4096:
            return src

        chunk_size = HOP * (DIM_T - 1)
        trim = N_FFT // 2
        gen_size = chunk_size - 2 * trim
        pad = (gen_size - (n_sample % gen_size)) % gen_size

        mix_p = np.concatenate(
            [
                np.zeros((2, trim), dtype=np.float32),
                cmix,
                np.zeros((2, pad + trim), dtype=np.float32),
            ],
            axis=1,
        )

        window = periodic_hann(N_FFT, sym=False).astype(np.float32)
        n_bins = N_FFT // 2 + 1
        inst_pieces: list[np.ndarray] = []

        for pos in range(0, n_sample + pad, gen_size):
            wv = mix_p[:, pos : pos + chunk_size]
            z0 = librosa.stft(wv[0], n_fft=N_FFT, hop_length=HOP, window=window, center=True)
            z1 = librosa.stft(wv[1], n_fft=N_FFT, hop_length=HOP, window=window, center=True)
            inp = np.stack(
                [np.real(z0), np.imag(z0), np.real(z1), np.imag(z1)],
                axis=0,
            )[None, :, :DIM_F, :DIM_T].astype(np.float32)

            pred = session.run(None, {input_name: inp})[0][0]  # (4, DIM_F, DIM_T)
            pred_pad = np.pad(pred, ((0, 0), (0, n_bins - DIM_F), (0, 0)))

            rec_ch = []
            for ch in range(2):
                spec_c = pred_pad[ch * 2] + 1j * pred_pad[ch * 2 + 1]
                wav_c = librosa.istft(spec_c, hop_length=HOP, window=window, center=True, length=chunk_size)
                rec_ch.append(wav_c[trim:-trim])
            inst_pieces.append(np.stack(rec_ch, axis=0))

        inst = np.concatenate(inst_pieces, axis=1)[:, :n_sample]
        vocals = np.clip(cmix - inst, -1.0, 1.0)
        sf.write(str(out_vocals), vocals.T, SR)
        del session
        return out_vocals
    except Exception as exc:
        print(f"[VocalSeparator] Fallback to original mix: {exc}")
        return src
