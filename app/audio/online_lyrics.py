"""Zero-API-key online lyrics lookup via LRCLIB for accurate Vietnamese & international songs."""
from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
import re
import unicodedata

import requests

LRCLIB_SEARCH_URL = "https://lrclib.net/api/search"

_NOISE_TAGS_RE = re.compile(
    r"(\[.*?\]|\(.*?\)|\b(remix|vinahouse|edm|lofi|chill|cover|live|official|mv|video|audio|"
    r"lyrics?|karaoke|tiktok|speed\s*up|slowed|reverb|bass\s*boosted|full|hd|4k|prod\.?|"
    r"dj|feat\.?|ft\.?|trbm|vanxi|ver\.?\s*\d*)\b)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class OnlineLyricsMatch:
    track_name: str
    artist_name: str
    duration_sec: float
    plain_lyrics: str
    synced_lyrics: str


def _strip_accents(s: str) -> str:
    nfd = unicodedata.normalize("NFD", s.lower())
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")


def _clean_query_piece(text: str) -> str:
    cleaned = _NOISE_TAGS_RE.sub(" ", text or "")
    cleaned = re.sub(r"[_|~•·]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" -–—")
    return cleaned


def _build_candidate_queries(title: str, artist: str, stem: str) -> list[str]:
    candidates: list[str] = []

    def _add(q: str) -> None:
        q = _clean_query_piece(q)
        if len(q) >= 3 and q.lower() not in {c.lower() for c in candidates}:
            candidates.append(q)

    # Split stem by '-' to isolate actual song title from DJ/channel prefix or remix suffix
    parts = [_clean_query_piece(p) for p in re.split(r"\s*[-–—]\s*", stem or "") if _clean_query_piece(p)]
    if len(parts) >= 2:
        # Often "Channel/DJ - Song Title - Tag" or "Artist - Song Title"
        _add(parts[1])
        _add(f"{parts[1]} {parts[0]}")
        _add(parts[0])
    elif parts:
        _add(parts[0])

    c_title = _clean_query_piece(title)
    c_artist = _clean_query_piece(artist)
    if c_title and c_artist:
        _add(f"{c_title} {c_artist}")
    if c_title:
        _add(c_title)
    if c_artist:
        _add(c_artist)

    return candidates[:4]


def fetch_online_lyrics(
    *,
    title: str,
    artist: str = "",
    filename_stem: str = "",
    timeout_sec: float = 5.0,
) -> OnlineLyricsMatch | None:
    """Query LRCLIB for official plain/synced lyrics. Returns None silently if offline or not found."""
    queries = _build_candidate_queries(title, artist, filename_stem)
    if not queries:
        return None

    ref_norm = _strip_accents(_clean_query_piece(f"{title} {artist} {filename_stem}"))
    best_match: OnlineLyricsMatch | None = None
    best_score = 0.0

    for q in queries:
        try:
            resp = requests.get(
                LRCLIB_SEARCH_URL,
                params={"q": q},
                headers={"User-Agent": "MusicVisualizerStudio/1.0"},
                timeout=timeout_sec,
            )
            if not resp.ok:
                continue
            items = resp.json()
            if not isinstance(items, list):
                continue
        except Exception:
            return None

        for item in items[:8]:
            if not isinstance(item, dict):
                continue
            plain = str(item.get("plainLyrics") or "").strip()
            synced = str(item.get("syncedLyrics") or "").strip()
            if not plain and not synced:
                continue
            t_name = str(item.get("trackName") or "").strip()
            a_name = str(item.get("artistName") or "").strip()
            if "instrumental" in t_name.lower():
                continue

            t_norm = _strip_accents(t_name)
            q_norm = _strip_accents(q)
            sim_q = SequenceMatcher(None, t_norm, q_norm).ratio()
            contains_bonus = 0.35 if (t_norm and len(t_norm) >= 4 and t_norm in ref_norm) else 0.0
            n_lines = len([ln for ln in (plain or synced).splitlines() if ln.strip()])
            if n_lines < 3:
                continue
            score = sim_q + contains_bonus + (0.05 if synced else 0.0)
            if score > best_score:
                best_score = score
                best_match = OnlineLyricsMatch(
                    track_name=t_name,
                    artist_name=a_name,
                    duration_sec=float(item.get("duration") or 0.0),
                    plain_lyrics=plain,
                    synced_lyrics=synced,
                )
        if best_score >= 0.78:
            break

    if best_match is not None and best_score >= 0.52:
        return best_match
    return None
