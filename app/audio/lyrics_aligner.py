"""Vietnamese-first karaoke word-level alignment (VinAI PhoWhisper + Stable-TS GPU Forced Alignment)."""
from __future__ import annotations

from difflib import SequenceMatcher
import gc
import hashlib
import re
from pathlib import Path
from typing import Callable

import librosa
import numpy as np

from app.audio.media_ingest import IngestedTrack, parse_lrc_text
from app.audio.online_lyrics import fetch_online_lyrics
from app.audio.spectrum_analyzer import decode_audio_mono
from app.audio.vocal_separator import separate_vocals_if_available
from app.core.device_profiler import DeviceProfile, detect_device_profile
from app.core.lyrics_schema import (
    LyricLine,
    LyricsDocument,
    WordTiming,
    group_lines_into_blocks,
    synthesize_even_word_timings,
)
from app.runtime_paths import ensure_gpu_dll_paths, temp_path
from app.services.resource_catalog import best_installed_whisper_model_dir

ProgressFn = Callable[[int, str], None]

_CACHE_VERSION = "v7_lowercase_phowhisper_autohide"

_HALLUCINATION_RE = re.compile(
    r"(hãy\s+subscribe|đăng\s+k[ýí]\s*(cho\s*)?kênh|ủng\s+hộ\s*(kênh|nhóm\s+nhạc)|"
    r"ghiền\s+mì\s+gõ|lalaschool|la\s+la\s+school|không\s+bỏ\s+lỡ\s+những\s+video|"
    r"cảm\s+ơn\s+các\s+bạn\s+đã\s+(theo\s+dõi|xem)|chào\s+tạm\s+biệt(\s+và\s+hẹn\s+gặp\s+lại)?|"
    r"hẹn\s+gặp\s+lại(\s+các\s+bạn)?|thông\s+tin\s+tiếp\s+theo|video\s+tiếp\s+theo|"
    r"thank\s+you\s+for\s+watching|thanks\s+for\s+watching|subtitles\s+by|amara\.org|"
    r"nhằm\s+tiếp\s+tục\s+đăng\s+ký)",
    re.IGNORECASE,
)

_VI_DIACRITIC_RE = re.compile(r"[ăâđêôơưĂÂĐÊÔƠƯảấầẩẫậắằẳẵặẻếềểễệỉốồổỗộớờởỡợủứừửữựỳỷỹỵ]")


def _is_hallucination(text: str, no_speech_prob: float = 0.0) -> bool:
    t = text.strip()
    if not t:
        return True
    if _HALLUCINATION_RE.search(t):
        return True
    if no_speech_prob > 0.85 and t.upper() in {"THANK YOU.", "THANK YOU", "CẢM ƠN.", "LET'S GO."}:
        return True
    return False


def _lyrics_cache_file(
    ingested: IngestedTrack,
    *,
    language_mode: str = "vi",
    auto_fetch_online_lyrics: bool = True,
) -> Path:
    st = ingested.audio_path.stat()
    key_raw = (
        f"{_CACHE_VERSION}|{language_mode}|{int(auto_fetch_online_lyrics)}|"
        f"{ingested.audio_path}|{st.st_size}|{st.st_mtime_ns}|{ingested.raw_lyrics_text}"
    )
    digest = hashlib.sha1(key_raw.encode("utf-8", errors="ignore")).hexdigest()[:16]
    cache_dir = Path(temp_path("lyrics_cache"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"{ingested.audio_path.stem}_{digest}.lyrics.json"


def _sanitize_word_timings(words: list[WordTiming], *, max_word_dur: float = 1.15) -> list[WordTiming]:
    """Fix premature intro-noise latching, pause absorption, and end-of-line tail stretching."""
    if not words:
        return []
    raw = [WordTiming(text=w.text, start=max(0.0, float(w.start)), end=max(float(w.start) + 0.05, float(w.end))) for w in words]

    # Guard against first 1-4 words latching onto an instrumental intro chop seconds before the rest of the line
    n = len(raw)
    if n >= 4:
        for split_idx in range(1, min(5, n)):
            gap = raw[split_idx].start - raw[split_idx - 1].end
            if gap > 2.6:
                anchor = raw[split_idx].start
                step = 0.28
                for k in range(split_idx):
                    ns = max(0.0, anchor - (split_idx - k) * step)
                    ne = max(ns + 0.06, anchor - (split_idx - k - 1) * step - 0.02)
                    raw[k] = WordTiming(text=raw[k].text, start=ns, end=ne)
                break

    cleaned: list[WordTiming] = []
    for idx, w in enumerate(raw):
        s, e = w.start, w.end
        if e - s > max_word_dur:
            if idx == n - 1:
                e = s + min(max_word_dur, 0.95)
            else:
                s = max(s, e - 0.55)
        if cleaned and s < cleaned[-1].end:
            mid = max(cleaned[-1].start + 0.04, min(s, cleaned[-1].end))
            cleaned[-1] = WordTiming(text=cleaned[-1].text, start=cleaned[-1].start, end=mid)
            s = mid
            e = max(s + 0.05, e)
        cleaned.append(WordTiming(text=w.text, start=s, end=e))
    return cleaned


def _align_plain_text_by_energy(
    raw_text: str,
    audio_path: Path,
    *,
    title: str,
    artist: str,
    remix_tag: str,
    duration_sec: float,
) -> LyricsDocument:
    """Fallback offline energy-guided line alignment when no AI Whisper model is installed."""
    raw_lines = [ln.strip().upper() for ln in raw_text.splitlines() if ln.strip()]
    if not raw_lines:
        return LyricsDocument(
            title=title,
            artist=artist,
            remix_tag=remix_tag,
            duration_sec=duration_sec,
            is_instrumental=True,
        )

    y = decode_audio_mono(audio_path, sr=16000)
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=512)[0]
    times = librosa.frames_to_time(np.arange(len(rms)), sr=16000, hop_length=512)
    thresh = float(np.percentile(rms, 35)) if rms.size else 0.01
    active_idx = np.where(rms > thresh)[0]
    start_anchor = float(times[active_idx[0]]) if active_idx.size else min(2.0, duration_sec * 0.1)
    end_anchor = float(times[active_idx[-1]]) if active_idx.size else max(start_anchor + 2.0, duration_sec * 0.94)
    start_anchor = max(0.8, min(start_anchor, duration_sec * 0.35))
    end_anchor = max(start_anchor + 1.0, min(duration_sec - 0.3, end_anchor))

    weights = [max(4, len(ln)) for ln in raw_lines]
    total_w = sum(weights)
    span = max(1.0, end_anchor - start_anchor)
    cursor = start_anchor
    lines: list[LyricLine] = []
    for ln, w in zip(raw_lines, weights):
        seg_dur = span * (w / total_w)
        line_end = cursor + seg_dur * 0.92
        words = synthesize_even_word_timings(ln, cursor, max(cursor + 0.25, line_end))
        lines.append(LyricLine(text=ln, start_sec=cursor, end_sec=max(cursor + 0.25, line_end), words=words))
        cursor += seg_dur

    blocks = group_lines_into_blocks(lines, lines_per_block=4, duration_sec=duration_sec)
    return LyricsDocument(
        title=title,
        artist=artist,
        remix_tag=remix_tag,
        duration_sec=duration_sec,
        intro_end_sec=max(0.0, lines[0].start_sec - 0.35),
        is_instrumental=False,
        blocks=blocks,
    )


def _match_reference_lines_to_asr_words(
    ref_lines: list[str],
    asr_words: list[WordTiming],
    duration_sec: float,
) -> list[LyricLine]:
    if not asr_words:
        return []

    ref_tokens_per_line = [[tok for tok in ln.upper().split() if tok] for ln in ref_lines if ln.strip()]
    flat_ref = [tok for line_toks in ref_tokens_per_line for tok in line_toks]
    norm_ref = ["".join(ch for ch in tok.lower() if ch.isalnum()) for tok in flat_ref]
    norm_asr = ["".join(ch for ch in w.text.lower() if ch.isalnum()) for w in asr_words]

    matcher = SequenceMatcher(None, norm_ref, norm_asr, autojunk=False)
    mapped_times: list[tuple[float, float] | None] = [None] * len(flat_ref)

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for offset in range(i2 - i1):
                w = asr_words[j1 + offset]
                mapped_times[i1 + offset] = (w.start, w.end)
        elif tag == "replace" and (j2 - j1) > 0 and (i2 - i1) > 0:
            s_t = asr_words[j1].start
            e_t = asr_words[j2 - 1].end
            step = max(0.05, (e_t - s_t) / (i2 - i1))
            for idx_off, r_idx in enumerate(range(i1, i2)):
                mapped_times[r_idx] = (s_t + idx_off * step, s_t + (idx_off + 1) * step)

    known = [(idx, val[0], val[1]) for idx, val in enumerate(mapped_times) if val is not None]
    if not known:
        s0, e0 = asr_words[0].start, asr_words[-1].end
        step = max(0.08, (e0 - s0) / max(1, len(flat_ref)))
        mapped_times = [(s0 + i * step, s0 + (i + 1) * step) for i in range(len(flat_ref))]
    else:
        first_idx, first_s, _ = known[0]
        if first_idx > 0:
            pre_start = max(0.2, first_s - first_idx * 0.28)
            step = max(0.05, (first_s - pre_start) / first_idx)
            for k in range(first_idx):
                mapped_times[k] = (pre_start + k * step, pre_start + (k + 1) * step)

        for (idx_a, _, end_a), (idx_b, start_b, _) in zip(known, known[1:]):
            gap_count = idx_b - idx_a - 1
            if gap_count > 0:
                span = max(0.05 * gap_count, start_b - end_a)
                step = span / gap_count
                for g in range(gap_count):
                    mapped_times[idx_a + 1 + g] = (end_a + g * step, end_a + (g + 1) * step)

        last_idx, _, last_e = known[-1]
        tail_count = len(flat_ref) - 1 - last_idx
        if tail_count > 0:
            tail_end = min(duration_sec - 0.1, last_e + tail_count * 0.32)
            step = max(0.05, (tail_end - last_e) / tail_count)
            for g in range(tail_count):
                mapped_times[last_idx + 1 + g] = (last_e + g * step, last_e + (g + 1) * step)

    lines: list[LyricLine] = []
    cursor_idx = 0
    for line_toks in ref_tokens_per_line:
        if not line_toks:
            continue
        w_list: list[WordTiming] = []
        for tok in line_toks:
            st, en = mapped_times[cursor_idx] or (0.0, 0.3)
            w_list.append(WordTiming(text=tok, start=st, end=max(st + 0.04, en)))
            cursor_idx += 1
        w_list = _sanitize_word_timings(w_list, max_word_dur=1.45)
        lines.append(
            LyricLine(
                text=" ".join(line_toks),
                start_sec=w_list[0].start,
                end_sec=w_list[-1].end,
                words=w_list,
            )
        )
    return lines


def _split_active_vocal_regions(
    y_16k: np.ndarray,
    sr: int = 16000,
    *,
    top_db: int = 20,
    max_window_sec: float = 16.0,
    overlap_sec: float = 1.2,
) -> list[tuple[float, float]]:
    """Detect active vocal regions gently (top_db=26) and slice long choruses into overlapping 16s windows."""
    if y_16k.size < sr:
        return [(0.0, float(y_16k.size / sr))]
    total_dur = float(y_16k.size / sr)
    intervals = librosa.effects.split(y_16k, top_db=top_db, frame_length=2048, hop_length=512)
    merged: list[list[float]] = []
    for s_idx, e_idx in intervals:
        ts = max(0.0, s_idx / sr - 0.20)
        te = min(total_dur, e_idx / sr + 0.30)
        if te - ts < 0.45:
            continue
        if merged and (ts - merged[-1][1] < 1.0):
            merged[-1][1] = te
        else:
            merged.append([ts, te])

    if not merged:
        merged = [[0.0, total_dur]]

    # Slice any long continuous chorus (> max_window_sec) into overlapping windows so Whisper never stalls
    windows: list[tuple[float, float]] = []
    step = max(4.0, max_window_sec - overlap_sec)
    for start_t, end_t in merged:
        if end_t - start_t <= max_window_sec + 1.5:
            windows.append((start_t, end_t))
        else:
            cur = start_t
            while cur < end_t - 0.6:
                win_end = min(end_t, cur + max_window_sec)
                windows.append((cur, win_end))
                if win_end >= end_t:
                    break
                cur += step
    return windows


def _run_stable_ts_forced_align(
    vocals_path: Path,
    raw_lyrics_text: str,
    model_dir: Path,
    profile: DeviceProfile,
    *,
    language: str,
    duration_sec: float,
    auto_trim_unsung_lines: bool = False,
) -> list[LyricLine]:
    """Run millisecond-accurate forced alignment on GPU/CPU using stable-ts + Faster-Whisper/PhoWhisper."""
    import stable_whisper  # type: ignore

    ensure_gpu_dll_paths()
    threads = max(2, profile.cpu_threads // 2)
    # IMPORTANT: PhoWhisper BPE vocabulary expects lowercase Vietnamese diacritics ("ập", "đến", "mỗi")!
    # Passing ALL-UPPERCASE breaks Vietnamese diacritics into raw byte tokens (p=0.00). Align in lowercase, uppercase after!
    raw_ref_lines = [ln.strip() for ln in raw_lyrics_text.splitlines() if ln.strip()]
    ref_lines_lower: list[str] = []
    for ln in raw_ref_lines:
        toks = [re.sub(r"[^\w]", "", t.lower(), flags=re.UNICODE).strip() for t in ln.split()]
        toks = [t for t in toks if t]
        if toks:
            ref_lines_lower.append(" ".join(toks))
    if not ref_lines_lower:
        return []

    y_voc = decode_audio_mono(vocals_path, sr=16000)
    win_rms = librosa.feature.rms(y=y_voc, frame_length=2048, hop_length=1024)[0]
    active_rms = win_rms[win_rms > 1e-4]
    ref_vocal_rms = float(np.percentile(active_rms, 90)) if active_rms.size else 0.05
    ref_vocal_db = 20.0 * np.log10(ref_vocal_rms + 1e-12)

    attempts = (
        [("cuda", "float16"), ("cpu", "int8")]
        if profile.ai_compute_backend == "cuda"
        else [("cpu", "int8")]
    )
    last_exc: Exception | None = None
    for dev, ctype in attempts:
        model = None
        try:
            model = stable_whisper.load_faster_whisper(
                str(model_dir),
                device=dev,
                compute_type=ctype,
                cpu_threads=threads,
            )
            aligned = model.align(str(vocals_path), "\n".join(ref_lines_lower), language=language)
            aligned_raw = [
                w
                for seg in (getattr(aligned, "segments", None) or [])
                for w in (getattr(seg, "words", None) or [])
                if str(getattr(w, "word", "") or "").strip()
            ]
            if not aligned_raw:
                continue

            def _norm_w(s: str) -> str:
                return re.sub(r"[^\w]", "", s.lower(), flags=re.UNICODE)

            # Consume aligned words sequentially 1-to-1 per line (merging any split subword token)
            scored_lines: list[tuple[LyricLine, float, float, float]] = []
            cursor = 0
            n_raw = len(aligned_raw)
            for ln_low in ref_lines_lower:
                if cursor >= n_raw:
                    break
                toks_low = ln_low.split()
                w_list: list[WordTiming] = []
                probs: list[float] = []
                complete_line = True
                for tok_l in toks_low:
                    if cursor >= n_raw:
                        complete_line = False
                        break
                    w0 = aligned_raw[cursor]
                    t0 = _norm_w(str(getattr(w0, "word", "")))
                    ws = float(getattr(w0, "start", 0.0))
                    we = float(getattr(w0, "end", ws + 0.1))
                    wp = float(getattr(w0, "probability", 0.5) or 0.0)
                    cursor += 1
                    # If tokenizer split one word into two subword tokens, merge them cleanly
                    if t0 != tok_l and cursor < n_raw:
                        t1 = _norm_w(str(getattr(aligned_raw[cursor], "word", "")))
                        if t0 + t1 == tok_l:
                            we = float(getattr(aligned_raw[cursor], "end", we))
                            wp = max(wp, float(getattr(aligned_raw[cursor], "probability", 0.5) or 0.0))
                            cursor += 1
                    w_list.append(WordTiming(text=tok_l.upper(), start=ws, end=max(ws + 0.05, we)))
                    probs.append(wp)

                if not complete_line:
                    if auto_trim_unsung_lines or not w_list:
                        break
                    rem_toks = [t.upper() for t in toks_low[len(w_list) :]]
                    s_last = w_list[-1].end
                    w_list.extend(synthesize_even_word_timings(" ".join(rem_toks), s_last, s_last + 0.35 * len(rem_toks)))

                raw_dur = w_list[-1].end - w_list[0].start
                w_list = _sanitize_word_timings(w_list, max_word_dur=1.45)
                s_idx = max(0, min(y_voc.size - 1, int(w_list[0].start * 16000)))
                e_idx = max(s_idx + 160, min(y_voc.size, int(w_list[-1].end * 16000)))
                seg_rms = float(np.sqrt(np.mean(y_voc[s_idx:e_idx] ** 2) + 1e-12))
                line_db = 20.0 * np.log10(seg_rms + 1e-12)
                avg_p = float(np.mean(probs)) if probs else 0.0
                ln_upper = " ".join(w.text for w in w_list)
                scored_lines.append((
                    LyricLine(text=ln_upper, start_sec=w_list[0].start, end_sec=w_list[-1].end, words=w_list),
                    avg_p,
                    raw_dur,
                    line_db,
                ))

            if auto_trim_unsung_lines and len(scored_lines) >= 4:
                # Trim trailing un-sung lines at the end of a remix using BOTH alignment confidence AND Demucs vocal RMS
                last_good = len(scored_lines) - 1
                while last_good >= 2:
                    ln_o, avg_p, raw_dur, line_db = scored_lines[last_good]
                    at_track_end = duration_sec > 20.0 and ln_o.start_sec >= duration_sec - 3.5
                    quiet_outro = line_db < (ref_vocal_db - 13.0)
                    if avg_p < 0.25 or raw_dur < 0.45 or at_track_end or quiet_outro:
                        last_good -= 1
                    else:
                        break
                scored_lines = scored_lines[: last_good + 1]
            return [ln for ln, _, _, _ in scored_lines]
        except Exception as exc:
            last_exc = exc
            print(f"[StableTS-Align] {dev}/{ctype} failed: {exc}")
        finally:
            if model is not None:
                del model
            gc.collect()
    if last_exc:
        raise last_exc
    return []


def _transcribe_with_device(
    vocals_path: Path,
    model_dir: Path,
    *,
    device: str,
    compute_type: str,
    cpu_threads: int,
    beam_size: int,
    language_hint: str | None = None,
) -> list[tuple[float, object]]:
    from faster_whisper import WhisperModel
    from faster_whisper.audio import decode_audio

    y_16k = decode_audio(str(vocals_path), sampling_rate=16000)
    regions = _split_active_vocal_regions(y_16k, sr=16000)

    model = WhisperModel(
        str(model_dir),
        device=device,
        compute_type=compute_type,
        cpu_threads=cpu_threads,
    )
    try:
        bad_ids = [-1]
        if hasattr(model, "hf_tokenizer") and model.hf_tokenizer is not None:
            for spam_tok in (" subscribe", " Subscribe", " Subtitles", " đăng ký"):
                enc = model.hf_tokenizer.encode(spam_tok, add_special_tokens=False).ids
                if len(enc) == 1:
                    bad_ids.append(enc[0])
        bad_ids = sorted(set(bad_ids))

        lang = language_hint
        if not lang and regions:
            loudest = max(
                regions,
                key=lambda r: float(np.sqrt(np.mean(y_16k[int(r[0] * 16000) : int(r[1] * 16000)] ** 2) + 1e-9))
                * min(15.0, r[1] - r[0]),
            )
            clip0 = y_16k[int(loudest[0] * 16000) : int(loudest[1] * 16000)]
            _, info0 = model.transcribe(clip0, vad_filter=False, suppress_tokens=bad_ids)
            if getattr(info0, "language_probability", 0.0) >= 0.50:
                lang = info0.language

        collected: list[tuple[float, object]] = []
        for ts, te in regions:
            clip = y_16k[int(ts * 16000) : int(te * 16000)]
            if clip.size < 4000:
                continue
            segs_gen, _ = model.transcribe(
                clip,
                language=lang,
                word_timestamps=True,
                vad_filter=True,
                vad_parameters={"threshold": 0.30, "min_silence_duration_ms": 450, "speech_pad_ms": 220},
                suppress_tokens=bad_ids,
                beam_size=beam_size,
                condition_on_previous_text=False,
                no_speech_threshold=0.70,
            )
            for seg in segs_gen:
                collected.append((ts, seg))
        return collected
    finally:
        del model


def _run_faster_whisper_words(
    vocals_path: Path,
    model_dir: Path,
    profile: DeviceProfile,
    language_hint: str | None = None,
) -> tuple[list[LyricLine], list[WordTiming]]:
    ensure_gpu_dll_paths()
    threads = max(2, profile.cpu_threads // 2)
    beam = 3 if profile.tier == "cpu_saver" else 5

    seg_pairs: list[tuple[float, object]] = []
    if profile.ai_compute_backend == "cuda":
        try:
            seg_pairs = _transcribe_with_device(
                vocals_path,
                model_dir,
                device="cuda",
                compute_type="float16",
                cpu_threads=threads,
                beam_size=beam,
                language_hint=language_hint,
            )
        except Exception as cuda_exc:
            print(f"[Whisper] CUDA execution failed ({cuda_exc}), falling back to CPU int8...")
            seg_pairs = _transcribe_with_device(
                vocals_path,
                model_dir,
                device="cpu",
                compute_type="int8",
                cpu_threads=threads,
                beam_size=3,
                language_hint=language_hint,
            )
    else:
        seg_pairs = _transcribe_with_device(
            vocals_path,
            model_dir,
            device="cpu",
            compute_type="int8",
            cpu_threads=threads,
            beam_size=beam,
            language_hint=language_hint,
        )

    asr_lines: list[LyricLine] = []
    all_words: list[WordTiming] = []
    last_end_ts = -1.0

    for base_ts, seg in seg_pairs:
        raw_seg_txt = str(getattr(seg, "text", "") or "").strip().upper()
        no_speech = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
        avg_lp = float(getattr(seg, "avg_logprob", 0.0) or 0.0)
        if no_speech > 0.55 or avg_lp < -0.95 or _is_hallucination(raw_seg_txt, no_speech):
            continue

        seg_words: list[WordTiming] = []
        for w in getattr(seg, "words", None) or []:
            tok = str(w.word or "").strip().upper()
            if not tok:
                continue
            ws = base_ts + float(w.start)
            we = base_ts + max(float(w.start) + 0.05, float(w.end))
            # Skip duplicate words already captured in the overlapping previous window
            if ws < last_end_ts - 0.12:
                continue
            wt = WordTiming(text=tok, start=ws, end=we)
            seg_words.append(wt)

        seg_text = " ".join(w.text for w in seg_words) or raw_seg_txt
        if not seg_text or _is_hallucination(seg_text, no_speech):
            continue
        if not seg_words:
            s_abs = base_ts + float(getattr(seg, "start", 0.0))
            e_abs = base_ts + float(getattr(seg, "end", 1.5))
            if s_abs < last_end_ts - 0.15:
                continue
            seg_words = synthesize_even_word_timings(seg_text, s_abs, e_abs)

        seg_words = _sanitize_word_timings(seg_words, max_word_dur=1.15)
        if not seg_words:
            continue
        last_end_ts = max(last_end_ts, seg_words[-1].end)
        all_words.extend(seg_words)

        n_w = len(seg_words)
        if n_w <= 11:
            chunks = [seg_words]
        else:
            n_parts = (n_w + 9) // 10
            part_sz = (n_w + n_parts - 1) // n_parts
            chunks = [seg_words[i : i + part_sz] for i in range(0, n_w, part_sz)]

        for sub_w in chunks:
            asr_lines.append(
                LyricLine(
                    text=" ".join(x.text for x in sub_w),
                    start_sec=sub_w[0].start,
                    end_sec=sub_w[-1].end,
                    words=sub_w,
                )
            )

    if profile.unload_ai_before_encode:
        gc.collect()
    return asr_lines, all_words


def build_lyrics_document(
    ingested: IngestedTrack,
    *,
    enable_karaoke: bool = True,
    language_mode: str = "vi",
    auto_fetch_online_lyrics: bool = True,
    use_cache: bool = True,
    profile: DeviceProfile | None = None,
    progress_cb: ProgressFn | None = None,
) -> LyricsDocument:
    prof = profile or detect_device_profile()

    if not enable_karaoke:
        return LyricsDocument(
            title=ingested.title,
            artist=ingested.artist,
            remix_tag=ingested.remix_tag,
            duration_sec=ingested.duration_sec,
            is_instrumental=True,
        )

    if ingested.pretimed_lyrics is not None:
        doc = ingested.pretimed_lyrics
        doc.title = ingested.title
        doc.artist = ingested.artist
        doc.remix_tag = ingested.remix_tag
        doc.duration_sec = ingested.duration_sec
        return doc

    cache_path = _lyrics_cache_file(
        ingested,
        language_mode=language_mode,
        auto_fetch_online_lyrics=auto_fetch_online_lyrics,
    )
    if use_cache and cache_path.is_file():
        try:
            cached = LyricsDocument.load(cache_path)
            if not cached.is_instrumental and cached.blocks:
                cached.title = ingested.title
                cached.artist = ingested.artist
                cached.remix_tag = ingested.remix_tag
                cached.duration_sec = ingested.duration_sec
                return cached
        except Exception:
            pass

    ensure_gpu_dll_paths()

    # 0. Auto-lookup official lyrics from LRCLIB when user didn't paste manual lyrics
    effective_raw_lyrics = ingested.raw_lyrics_text.strip()
    fetched_from_online = False
    if not effective_raw_lyrics and auto_fetch_online_lyrics:
        if progress_cb:
            progress_cb(15, "Đang tự động tra lời gốc chuẩn trên kho LRCLIB...")
        online_match = fetch_online_lyrics(
            title=ingested.title,
            artist=ingested.artist,
            filename_stem=ingested.audio_path.stem,
        )
        if online_match is not None:
            # If original track duration matches synced LRC closely (within 3.5s), use synced LRC directly
            dur_close = (
                online_match.synced_lyrics
                and online_match.duration_sec > 10.0
                and ingested.duration_sec > 10.0
                and abs(online_match.duration_sec - ingested.duration_sec) <= 3.5
            )
            if dur_close:
                parsed_lrc = parse_lrc_text(
                    online_match.synced_lyrics,
                    title=ingested.title,
                    artist=ingested.artist,
                    remix_tag=ingested.remix_tag,
                    duration_sec=ingested.duration_sec,
                )
                if parsed_lrc is not None and parsed_lrc.blocks:
                    parsed_lrc.save(cache_path)
                    return parsed_lrc
            if online_match.plain_lyrics:
                effective_raw_lyrics = online_match.plain_lyrics
                fetched_from_online = True
                print(f"[OnlineLyrics] Matched LRCLIB: '{online_match.track_name}' - {online_match.artist_name}")

    prefer_vi = language_mode == "vi" or (
        language_mode == "auto"
        and bool(_VI_DIACRITIC_RE.search(f"{ingested.title} {ingested.artist} {effective_raw_lyrics}"))
    )
    whisper_dir = best_installed_whisper_model_dir(prefer_vietnamese=prefer_vi)
    lang_hint = "vi" if prefer_vi else ("en" if language_mode == "en" else None)

    # 1. Forced Alignment with stable-ts + PhoWhisper / Faster-Whisper when lyrics text is available (manual or LRCLIB)
    if effective_raw_lyrics and whisper_dir is not None:
        try:
            if progress_cb:
                progress_cb(22, "Đang tách giọng hát để căn khớp 100% lời gốc...")
            vocals = separate_vocals_if_available(ingested.audio_path, profile=prof)
            if progress_cb:
                src_lbl = "LRCLIB + " if fetched_from_online else ""
                progress_cb(48, f"Đang căn khớp từng từ ({src_lbl}{whisper_dir.name} + Stable-TS GPU)...")
            aligned_lines = _run_stable_ts_forced_align(
                vocals,
                effective_raw_lyrics,
                whisper_dir,
                prof,
                language=lang_hint or "vi",
                duration_sec=ingested.duration_sec,
                auto_trim_unsung_lines=fetched_from_online,
            )
            if aligned_lines:
                blocks = group_lines_into_blocks(aligned_lines, lines_per_block=4, duration_sec=ingested.duration_sec)
                doc = LyricsDocument(
                    title=ingested.title,
                    artist=ingested.artist,
                    remix_tag=ingested.remix_tag,
                    duration_sec=ingested.duration_sec,
                    intro_end_sec=max(0.0, aligned_lines[0].start_sec - 0.35),
                    is_instrumental=False,
                    blocks=blocks,
                )
                doc.save(cache_path)
                return doc
        except Exception as exc:
            print(f"[LyricsAligner] Stable-TS Forced Alignment fallback: {exc}")

    # 2. Offline auto-transcribe fallback (with Silero VAD to reject instrumental intros/outros)
    if whisper_dir is not None:
        try:
            if progress_cb:
                progress_cb(22, "Đang tách giọng hát khỏi nhạc nền Remix...")
            vocals = separate_vocals_if_available(ingested.audio_path, profile=prof)
            if progress_cb:
                progress_cb(48, f"AI ({whisper_dir.name}) đang nhận diện lời & căn mốc Karaoke từng từ...")
            asr_lines, asr_words = _run_faster_whisper_words(vocals, whisper_dir, prof, language_hint=lang_hint)
            if effective_raw_lyrics and asr_words:
                ref_lines = [ln.strip().upper() for ln in effective_raw_lyrics.splitlines() if ln.strip()]
                matched = _match_reference_lines_to_asr_words(ref_lines, asr_words, ingested.duration_sec)
                blocks = group_lines_into_blocks(matched, lines_per_block=4, duration_sec=ingested.duration_sec)
                doc = LyricsDocument(
                    title=ingested.title,
                    artist=ingested.artist,
                    remix_tag=ingested.remix_tag,
                    duration_sec=ingested.duration_sec,
                    intro_end_sec=max(0.0, matched[0].start_sec - 0.35),
                    is_instrumental=False,
                    blocks=blocks,
                )
                doc.save(cache_path)
                return doc
            if asr_lines:
                blocks = group_lines_into_blocks(asr_lines, lines_per_block=4, duration_sec=ingested.duration_sec)
                doc = LyricsDocument(
                    title=ingested.title,
                    artist=ingested.artist,
                    remix_tag=ingested.remix_tag,
                    duration_sec=ingested.duration_sec,
                    intro_end_sec=max(0.0, asr_lines[0].start_sec - 0.35),
                    is_instrumental=False,
                    blocks=blocks,
                )
                doc.save(cache_path)
                return doc
        except Exception as exc:
            print(f"[LyricsAligner] Faster-Whisper error: {exc}")

    if effective_raw_lyrics:
        return _align_plain_text_by_energy(
            effective_raw_lyrics,
            ingested.audio_path,
            title=ingested.title,
            artist=ingested.artist,
            remix_tag=ingested.remix_tag,
            duration_sec=ingested.duration_sec,
        )

    return LyricsDocument(
        title=ingested.title,
        artist=ingested.artist,
        remix_tag=ingested.remix_tag,
        duration_sec=ingested.duration_sec,
        is_instrumental=True,
    )
