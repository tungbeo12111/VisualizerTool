"""Automatic karaoke word-level alignment and transcription across all device tiers."""
from __future__ import annotations

from difflib import SequenceMatcher
import gc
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
from app.services.resource_catalog import best_installed_whisper_model_dir

ProgressFn = Callable[[int, str], None]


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

    # Interpolate any unmatched reference tokens smoothly between known neighbors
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


def _run_faster_whisper_words(
    vocals_path: Path,
    model_dir: Path,
    profile: DeviceProfile,
) -> tuple[list[LyricLine], list[WordTiming]]:
    from faster_whisper import WhisperModel

    use_cuda = profile.ai_compute_backend == "cuda"
    device = "cuda" if use_cuda else "cpu"
    compute_type = "float16" if use_cuda else "int8"

    try:
        model = WhisperModel(
            str(model_dir),
            device=device,
            compute_type=compute_type,
            cpu_threads=max(2, profile.cpu_threads // 2),
        )
    except Exception:
        model = WhisperModel(str(model_dir), device="cpu", compute_type="int8")

    segments, _ = model.transcribe(
        str(vocals_path),
        word_timestamps=True,
        vad_filter=True,
        beam_size=3 if profile.tier == "cpu_saver" else 5,
    )

    asr_lines: list[LyricLine] = []
    all_words: list[WordTiming] = []
    for seg in segments:
        seg_words: list[WordTiming] = []
        for w in getattr(seg, "words", None) or []:
            tok = str(w.word or "").strip().upper()
            if not tok:
                continue
            wt = WordTiming(text=tok, start=float(w.start), end=max(float(w.start) + 0.04, float(w.end)))
            seg_words.append(wt)
            all_words.append(wt)

        seg_text = " ".join(w.text for w in seg_words) or str(seg.text or "").strip().upper()
        if not seg_text:
            continue
        if not seg_words:
            seg_words = synthesize_even_word_timings(seg_text, float(seg.start), float(seg.end))
            all_words.extend(seg_words)

        # Split overly long segments (> 10 words) into readable lyric lines
        max_words_per_line = 9
        for chunk_i in range(0, len(seg_words), max_words_per_line):
            sub_w = seg_words[chunk_i : chunk_i + max_words_per_line]
            asr_lines.append(
                LyricLine(
                    text=" ".join(x.text for x in sub_w),
                    start_sec=sub_w[0].start,
                    end_sec=sub_w[-1].end,
                    words=sub_w,
                )
            )

    del model
    if profile.unload_ai_before_encode:
        gc.collect()
    return asr_lines, all_words


def build_lyrics_document(
    ingested: IngestedTrack,
    *,
    enable_karaoke: bool = True,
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

    whisper_dir = best_installed_whisper_model_dir()

    # Try stable-ts forced alignment first if both raw lyrics text and stable_whisper are installed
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
                return LyricsDocument(
                    title=ingested.title,
                    artist=ingested.artist,
                    remix_tag=ingested.remix_tag,
                    duration_sec=ingested.duration_sec,
                    intro_end_sec=max(0.0, lines[0].start_sec - 0.35),
                    is_instrumental=False,
                    blocks=blocks,
                )
        except Exception:
            pass

    if whisper_dir is not None:
        try:
            if progress_cb:
                progress_cb(20, "Đang lọc giọng hát khỏi nhạc nền Remix...")
            vocals = separate_vocals_if_available(ingested.audio_path, profile=prof)
            if progress_cb:
                progress_cb(50, "Đang nhận diện & căn mốc Karaoke từng từ bằng AI...")
            asr_lines, asr_words = _run_faster_whisper_words(vocals, whisper_dir, prof)
            if ingested.raw_lyrics_text and asr_words:
                ref_lines = [ln.strip().upper() for ln in ingested.raw_lyrics_text.splitlines() if ln.strip()]
                matched = _match_reference_lines_to_asr_words(ref_lines, asr_words, ingested.duration_sec)
                blocks = group_lines_into_blocks(matched, lines_per_block=4, duration_sec=ingested.duration_sec)
                return LyricsDocument(
                    title=ingested.title,
                    artist=ingested.artist,
                    remix_tag=ingested.remix_tag,
                    duration_sec=ingested.duration_sec,
                    intro_end_sec=max(0.0, matched[0].start_sec - 0.35),
                    is_instrumental=False,
                    blocks=blocks,
                )
            if asr_lines:
                blocks = group_lines_into_blocks(asr_lines, lines_per_block=4, duration_sec=ingested.duration_sec)
                return LyricsDocument(
                    title=ingested.title,
                    artist=ingested.artist,
                    remix_tag=ingested.remix_tag,
                    duration_sec=ingested.duration_sec,
                    intro_end_sec=max(0.0, asr_lines[0].start_sec - 0.35),
                    is_instrumental=False,
                    blocks=blocks,
                )
        except Exception:
            pass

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
