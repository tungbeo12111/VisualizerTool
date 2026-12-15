"""Automatic karaoke word-level alignment, CUDA->CPU failover, and persistent lyrics cache."""
from __future__ import annotations

from difflib import SequenceMatcher
import gc
import hashlib
import re
from pathlib import Path
from typing import Callable

import librosa
import numpy as np

from app.audio.media_ingest import IngestedTrack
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

_HALLUCINATION_RE = re.compile(
    r"(hãy\s+subscribe|đăng\s+k[ýí]\s*(cho\s*)?kênh|ủng\s+hộ\s+kênh|ghiền\s+mì\s+gõ|"
    r"lalaschool|la\s+la\s+school|không\s+bỏ\s+lỡ\s+những\s+video|"
    r"cảm\s+ơn\s+các\s+bạn\s+đã\s+(theo\s+dõi|xem)|hẹn\s+gặp\s+lại|"
    r"video\s+tiếp\s+theo|thank\s+you\s+for\s+watching|thanks\s+for\s+watching|"
    r"subtitles\s+by|amara\.org)",
    re.IGNORECASE,
)

_VI_DIACRITIC_RE = re.compile(r"[ăâđêôơưĂÂĐÊÔƠƯảấầẩẫậắằẳẵặẻếềểễệỉốồổỗộớờởỡợủứừửữựỳỷỹỵ]")


def _is_hallucination(text: str, no_speech_prob: float) -> bool:
    t = text.strip()
    if not t:
        return True
    if _HALLUCINATION_RE.search(t):
        return True
    if no_speech_prob > 0.82 and t.upper() in {"THANK YOU.", "THANK YOU", "CẢM ƠN.", "LET'S GO."}:
        return True
    return False


def _lyrics_cache_file(ingested: IngestedTrack) -> Path:
    st = ingested.audio_path.stat()
    key_raw = f"{ingested.audio_path}|{st.st_size}|{st.st_mtime_ns}|{ingested.raw_lyrics_text}"
    digest = hashlib.sha1(key_raw.encode("utf-8", errors="ignore")).hexdigest()[:16]
    cache_dir = Path(temp_path("lyrics_cache"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"{ingested.audio_path.stem}_{digest}.lyrics.json"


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
        lines.append(
            LyricLine(
                text=" ".join(line_toks),
                start_sec=w_list[0].start,
                end_sec=w_list[-1].end,
                words=w_list,
            )
        )
    return lines


def _split_active_vocal_regions(y_16k: np.ndarray, sr: int = 16000) -> list[tuple[float, float]]:
    if y_16k.size < sr:
        return [(0.0, float(y_16k.size / sr))]
    intervals = librosa.effects.split(y_16k, top_db=16, frame_length=2048, hop_length=512)
    total_dur = float(y_16k.size / sr)
    merged: list[list[float]] = []
    for s_idx, e_idx in intervals:
        ts = max(0.0, s_idx / sr - 0.15)
        te = min(total_dur, e_idx / sr + 0.25)
        if te - ts < 0.50:
            continue
        if merged and (ts - merged[-1][1] < 1.20) and (te - merged[-1][0] < 24.0):
            merged[-1][1] = te
        else:
            merged.append([ts, te])
    return [(a, b) for a, b in merged] or [(0.0, total_dur)]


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
        # Suppress single-token YouTube spam triggers (' subscribe', ' Subscribe', ' Subtitles')
        bad_ids = [-1]
        if hasattr(model, "hf_tokenizer") and model.hf_tokenizer is not None:
            for spam_tok in (" subscribe", " Subscribe", " Subtitles"):
                enc = model.hf_tokenizer.encode(spam_tok, add_special_tokens=False).ids
                if len(enc) == 1:
                    bad_ids.append(enc[0])
        bad_ids = sorted(set(bad_ids))

        lang = language_hint
        if not lang and regions:
            loudest = max(
                regions,
                key=lambda r: float(np.sqrt(np.mean(y_16k[int(r[0] * 16000) : int(r[1] * 16000)] ** 2) + 1e-9))
                * min(16.0, r[1] - r[0]),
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
                vad_filter=False,
                suppress_tokens=bad_ids,
                hallucination_silence_threshold=1.2,
                beam_size=beam_size,
                condition_on_previous_text=False,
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
    for base_ts, seg in seg_pairs:
        raw_seg_txt = str(getattr(seg, "text", "") or "").strip().upper()
        no_speech = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
        if _is_hallucination(raw_seg_txt, no_speech):
            continue

        seg_words: list[WordTiming] = []
        for w in getattr(seg, "words", None) or []:
            tok = str(w.word or "").strip().upper()
            if not tok:
                continue
            ws = base_ts + float(w.start)
            we = base_ts + max(float(w.start) + 0.04, float(w.end))
            wt = WordTiming(text=tok, start=ws, end=we)
            seg_words.append(wt)
            all_words.append(wt)

        seg_text = " ".join(w.text for w in seg_words) or raw_seg_txt
        if not seg_text or _is_hallucination(seg_text, no_speech):
            continue
        if not seg_words:
            seg_words = synthesize_even_word_timings(
                seg_text,
                base_ts + float(getattr(seg, "start", 0.0)),
                base_ts + float(getattr(seg, "end", 1.5)),
            )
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

    cache_path = _lyrics_cache_file(ingested)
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
    whisper_dir = best_installed_whisper_model_dir()

    # 1. Try stable-ts forced alignment if raw lyrics text + stable_whisper are installed
    if ingested.raw_lyrics_text:
        try:
            import stable_whisper  # type: ignore

            if progress_cb:
                progress_cb(20, "Đang tách giọng hát để căn khớp lời chính xác...")
            vocals = separate_vocals_if_available(ingested.audio_path, profile=prof)
            if progress_cb:
                progress_cb(45, "Đang căn mốc từng chữ bằng Stable-TS Forced Alignment...")
            st_model = stable_whisper.load_model("base")
            aligned = st_model.align(str(vocals), ingested.raw_lyrics_text)
            ref_lines = [ln.strip().upper() for ln in ingested.raw_lyrics_text.splitlines() if ln.strip()]
            aligned_words: list[WordTiming] = []
            for seg in aligned.segments:
                for w in seg.words:
                    tok = str(w.word or "").strip().upper()
                    if tok:
                        aligned_words.append(WordTiming(text=tok, start=float(w.start), end=float(w.end)))
            del st_model
            if aligned_words:
                lines = _match_reference_lines_to_asr_words(ref_lines, aligned_words, ingested.duration_sec)
                blocks = group_lines_into_blocks(lines, lines_per_block=4, duration_sec=ingested.duration_sec)
                doc = LyricsDocument(
                    title=ingested.title,
                    artist=ingested.artist,
                    remix_tag=ingested.remix_tag,
                    duration_sec=ingested.duration_sec,
                    intro_end_sec=max(0.0, lines[0].start_sec - 0.35),
                    is_instrumental=False,
                    blocks=blocks,
                )
                doc.save(cache_path)
                return doc
        except Exception:
            pass

    # 2. Faster-Whisper GPU/CPU word-level transcription
    if whisper_dir is not None:
        try:
            if progress_cb:
                progress_cb(22, "Đang lọc giọng hát khỏi nhạc nền Remix...")
            vocals = separate_vocals_if_available(ingested.audio_path, profile=prof)
            if progress_cb:
                progress_cb(48, "AI đang nhận diện lời bài hát & căn mốc Karaoke từng từ...")
            lang_hint = "vi" if _VI_DIACRITIC_RE.search(f"{ingested.title} {ingested.artist}") else None
            asr_lines, asr_words = _run_faster_whisper_words(vocals, whisper_dir, prof, language_hint=lang_hint)
            if ingested.raw_lyrics_text and asr_words:
                ref_lines = [ln.strip().upper() for ln in ingested.raw_lyrics_text.splitlines() if ln.strip()]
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

    if ingested.raw_lyrics_text:
        return _align_plain_text_by_energy(
            ingested.raw_lyrics_text,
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
