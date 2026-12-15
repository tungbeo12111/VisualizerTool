"""Zero-config audio metadata, embedded cover art, and sidecar lyrics ingestion."""
from __future__ import annotations

from dataclasses import dataclass
import io
import json
from pathlib import Path
import re
import subprocess

import mutagen
from mutagen.flac import FLAC
from mutagen.id3 import ID3
from mutagen.mp4 import MP4
from PIL import Image

from app.core.lyrics_schema import (
    LyricLine,
    LyricsDocument,
    group_lines_into_blocks,
    synthesize_even_word_timings,
)
from app.runtime_paths import assets_path, find_ffprobe, subprocess_text_kwargs, temp_path
from app.services.resource_installer import _generate_procedural_artwork


@dataclass
class IngestedTrack:
    audio_path: Path
    duration_sec: float
    title: str
    artist: str
    remix_tag: str
    cover_image_path: Path
    cover_source: str  # "custom" | "sidecar" | "embedded" | "generated"
    raw_lyrics_text: str
    pretimed_lyrics: LyricsDocument | None


_REMIX_PATTERNS = re.compile(
    r"[\(\[\-–—]\s*([^()\[\]]*?(?:remix|mix|bootleg|mashup|lofi|slowed|reverb|vip|edit|ver|version)[^()\[\]]*)\s*[\)\]]?",
    re.IGNORECASE,
)


def parse_filename_metadata(stem: str) -> tuple[str, str, str]:
    cleaned = stem.replace("_", " ").strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    remix_tag = ""
    match = _REMIX_PATTERNS.search(cleaned)
    if match:
        remix_tag = match.group(1).strip().upper()
        cleaned = (cleaned[: match.start()] + " " + cleaned[match.end() :]).strip(" -–—")

    for sep in (" - ", " – ", " — ", " | "):
        if sep in cleaned:
            left, right = cleaned.split(sep, 1)
            return left.strip().upper(), right.strip().upper(), remix_tag
    return cleaned.upper() or "UNTITLED TRACK", "", remix_tag


def probe_audio_duration(audio_path: Path) -> float:
    ffprobe = find_ffprobe()
    if ffprobe:
        try:
            proc = subprocess.run(
                [
                    ffprobe,
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "json",
                    str(audio_path),
                ],
                capture_output=True,
                timeout=8,
                **subprocess_text_kwargs(),
            )
            if proc.returncode == 0 and proc.stdout.strip():
                data = json.loads(proc.stdout)
                dur = float(data.get("format", {}).get("duration", 0.0))
                if dur > 0:
                    return dur
        except Exception:
            pass
    try:
        mf = mutagen.File(str(audio_path))
        if mf is not None and getattr(mf, "info", None) is not None:
            return float(getattr(mf.info, "length", 0.0))
    except Exception:
        pass
    return 0.0


def _extract_embedded_tags_and_art(audio_path: Path) -> tuple[str, str, str, bytes | None]:
    title = ""
    artist = ""
    lyrics = ""
    art_bytes: bytes | None = None
    try:
        mf = mutagen.File(str(audio_path))
        if mf is None:
            return title, artist, lyrics, art_bytes

        if isinstance(mf.tags, ID3) or hasattr(mf, "tags") and mf.tags is not None and audio_path.suffix.lower() == ".mp3":
            tags = mf.tags
            if "TIT2" in tags:
                title = str(tags["TIT2"]).strip()
            if "TPE1" in tags:
                artist = str(tags["TPE1"]).strip()
            for key in tags.keys():
                if key.startswith("APIC") and art_bytes is None:
                    art_bytes = tags[key].data
                elif key.startswith("USLT") and not lyrics:
                    lyrics = str(tags[key].text).strip()
        elif isinstance(mf, MP4) and mf.tags:
            tags = mf.tags
            title = str((tags.get("\xa9nam") or [""])[0]).strip()
            artist = str((tags.get("\xa9ART") or [""])[0]).strip()
            lyrics = str((tags.get("\xa9lyr") or [""])[0]).strip()
            covr = tags.get("covr")
            if covr:
                art_bytes = bytes(covr[0])
        elif isinstance(mf, FLAC):
            title = str((mf.get("title") or [""])[0]).strip()
            artist = str((mf.get("artist") or [""])[0]).strip()
            lyrics = str((mf.get("lyrics") or [""])[0]).strip()
            if mf.pictures:
                art_bytes = mf.pictures[0].data
    except Exception:
        pass
    return title, artist, lyrics, art_bytes


def parse_lrc_text(lrc_content: str, *, title: str, artist: str, remix_tag: str, duration_sec: float) -> LyricsDocument | None:
    pattern = re.compile(r"\[(\d{1,2}):(\d{2})(?:[\.:](\d{1,3}))?\](.*)")
    raw_entries: list[tuple[float, str]] = []
    for raw_line in lrc_content.splitlines():
        m = pattern.match(raw_line.strip())
        if not m:
            continue
        mins = int(m.group(1))
        secs = int(m.group(2))
        frac_str = m.group(3) or "0"
        frac = int(frac_str) / (1000.0 if len(frac_str) == 3 else 100.0)
        ts = mins * 60.0 + secs + frac
        txt = m.group(4).strip()
        raw_entries.append((ts, txt))

    if not raw_entries:
        return None
    raw_entries.sort(key=lambda x: x[0])
    lines: list[LyricLine] = []
    for idx, (ts, txt) in enumerate(raw_entries):
        if not txt:
            continue
        next_ts = raw_entries[idx + 1][0] if idx + 1 < len(raw_entries) else (duration_sec or ts + 3.5)
        end_s = min(next_ts - 0.05, ts + max(1.2, min(6.0, len(txt) * 0.11)))
        end_s = max(ts + 0.4, end_s)
        words = synthesize_even_word_timings(txt.upper(), ts, end_s)
        lines.append(LyricLine(text=txt.upper(), start_sec=ts, end_sec=end_s, words=words))

    if not lines:
        return None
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


def parse_srt_text(srt_content: str, *, title: str, artist: str, remix_tag: str, duration_sec: float) -> LyricsDocument | None:
    ts_re = re.compile(
        r"(\d{2}):(\d{2}):(\d{2})[,\.](\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})[,\.](\d{3})"
    )
    chunks = re.split(r"\r?\n\r?\n", srt_content.strip())
    lines: list[LyricLine] = []
    for chunk in chunks:
        part_lines = [ln.strip() for ln in chunk.splitlines() if ln.strip()]
        if len(part_lines) < 2:
            continue
        m = None
        text_start_idx = 1
        for i, pl in enumerate(part_lines[:2]):
            m = ts_re.search(pl)
            if m:
                text_start_idx = i + 1
                break
        if not m or text_start_idx >= len(part_lines):
            continue
        s = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) + int(m.group(4)) / 1000.0
        e = int(m.group(5)) * 3600 + int(m.group(6)) * 60 + int(m.group(7)) + int(m.group(8)) / 1000.0
        txt = " ".join(part_lines[text_start_idx:]).strip().upper()
        if not txt:
            continue
        words = synthesize_even_word_timings(txt, s, max(s + 0.3, e))
        lines.append(LyricLine(text=txt, start_sec=s, end_sec=max(s + 0.3, e), words=words))

    if not lines:
        return None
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


def ingest_audio_track(
    audio_path: str | Path,
    *,
    custom_cover_path: str | Path | None = None,
    custom_title: str = "",
    custom_artist: str = "",
    custom_remix_tag: str = "",
    custom_lyrics_text: str = "",
    theme_artwork_name: str = "neon_wave.png",
) -> IngestedTrack:
    apath = Path(audio_path).resolve()
    if not apath.is_file():
        raise FileNotFoundError(f"Không tìm thấy file nhạc: {apath}")

    duration_sec = probe_audio_duration(apath)
    emb_title, emb_artist, emb_lyrics, emb_art_bytes = _extract_embedded_tags_and_art(apath)
    fn_title, fn_artist, fn_remix = parse_filename_metadata(apath.stem)

    title = (custom_title.strip() or emb_title.strip() or fn_title).upper()
    artist = (custom_artist.strip() or emb_artist.strip() or fn_artist).upper()
    remix_tag = (custom_remix_tag.strip() or fn_remix).upper()

    # Resolve Cover Art: Custom -> Sidecar -> Embedded -> Default Artwork
    cover_source = "generated"
    resolved_cover: Path | None = None

    if custom_cover_path and Path(custom_cover_path).is_file():
        resolved_cover = Path(custom_cover_path).resolve()
        cover_source = "custom"
    else:
        for ext in (".jpg", ".jpeg", ".png", ".webp"):
            for candidate in (apath.with_suffix(ext), apath.parent / f"cover{ext}"):
                if candidate.is_file():
                    resolved_cover = candidate
                    cover_source = "sidecar"
                    break
            if resolved_cover:
                break

    if resolved_cover is None and emb_art_bytes:
        try:
            img = Image.open(io.BytesIO(emb_art_bytes)).convert("RGB")
            out_cover = Path(temp_path(f"embedded_{apath.stem}.png"))
            img.save(out_cover, format="PNG")
            resolved_cover = out_cover
            cover_source = "embedded"
        except Exception:
            resolved_cover = None

    if resolved_cover is None:
        preset_art = Path(assets_path("default_artworks", theme_artwork_name))
        if not preset_art.is_file():
            _generate_procedural_artwork(preset_art, ((18, 26, 58), (112, 32, 96), (255, 138, 48)))
        resolved_cover = preset_art
        cover_source = "generated"

    # Resolve Lyrics: Custom pasted text -> Sidecar (.lyrics.json / .json / .lrc / .srt / .txt) -> Embedded
    pretimed_doc: LyricsDocument | None = None
    raw_lyrics = custom_lyrics_text.strip()

    if raw_lyrics:
        if re.search(r"\[\d{1,2}:\d{2}", raw_lyrics):
            pretimed_doc = parse_lrc_text(raw_lyrics, title=title, artist=artist, remix_tag=remix_tag, duration_sec=duration_sec)
        elif "-->" in raw_lyrics:
            pretimed_doc = parse_srt_text(raw_lyrics, title=title, artist=artist, remix_tag=remix_tag, duration_sec=duration_sec)
    else:
        for json_cand in (apath.with_suffix(".lyrics.json"), apath.with_suffix(".json")):
            if json_cand.is_file():
                try:
                    pretimed_doc = LyricsDocument.load(json_cand)
                    break
                except Exception:
                    pass
        if pretimed_doc is None and apath.with_suffix(".lrc").is_file():
            lrc_txt = apath.with_suffix(".lrc").read_text(encoding="utf-8-sig", errors="replace")
            pretimed_doc = parse_lrc_text(lrc_txt, title=title, artist=artist, remix_tag=remix_tag, duration_sec=duration_sec)
        if pretimed_doc is None and apath.with_suffix(".srt").is_file():
            srt_txt = apath.with_suffix(".srt").read_text(encoding="utf-8-sig", errors="replace")
            pretimed_doc = parse_srt_text(srt_txt, title=title, artist=artist, remix_tag=remix_tag, duration_sec=duration_sec)
        if pretimed_doc is None and apath.with_suffix(".txt").is_file():
            raw_lyrics = apath.with_suffix(".txt").read_text(encoding="utf-8-sig", errors="replace").strip()
        if pretimed_doc is None and not raw_lyrics and emb_lyrics:
            raw_lyrics = emb_lyrics

    return IngestedTrack(
        audio_path=apath,
        duration_sec=duration_sec,
        title=title,
        artist=artist,
        remix_tag=remix_tag,
        cover_image_path=resolved_cover,
        cover_source=cover_source,
        raw_lyrics_text=raw_lyrics,
        pretimed_lyrics=pretimed_doc,
    )
