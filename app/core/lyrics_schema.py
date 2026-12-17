"""Canonical lyrics.json schema for Music Visualizer Studio."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any


@dataclass
class WordTiming:
    text: str
    start: float
    end: float

    def to_dict(self) -> dict[str, Any]:
        return {"text": self.text, "start": round(self.start, 3), "end": round(self.end, 3)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WordTiming":
        return cls(
            text=str(data.get("text", "")).strip(),
            start=float(data.get("start", 0.0)),
            end=float(data.get("end", 0.0)),
        )


@dataclass
class LyricLine:
    text: str
    start_sec: float
    end_sec: float
    words: list[WordTiming] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "start_sec": round(self.start_sec, 3),
            "end_sec": round(self.end_sec, 3),
            "words": [w.to_dict() for w in self.words],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LyricLine":
        words = [WordTiming.from_dict(w) for w in data.get("words", []) if isinstance(w, dict)]
        text = str(data.get("text", "")).strip()
        start_sec = float(data.get("start_sec", words[0].start if words else 0.0))
        end_sec = float(data.get("end_sec", words[-1].end if words else start_sec + 2.0))
        if not words and text:
            words = synthesize_even_word_timings(text, start_sec, end_sec)
        return cls(text=text, start_sec=start_sec, end_sec=end_sec, words=words)


@dataclass
class LyricBlock:
    block_index: int
    start_sec: float
    end_sec: float
    lines: list[LyricLine] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "block_index": self.block_index,
            "start_sec": round(self.start_sec, 3),
            "end_sec": round(self.end_sec, 3),
            "lines": [line.to_dict() for line in self.lines],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], idx: int = 0) -> "LyricBlock":
        lines = [LyricLine.from_dict(item) for item in data.get("lines", []) if isinstance(item, dict)]
        start_sec = float(data.get("start_sec", lines[0].start_sec if lines else 0.0))
        end_sec = float(data.get("end_sec", lines[-1].end_sec if lines else start_sec + 4.0))
        return cls(
            block_index=int(data.get("block_index", idx)),
            start_sec=start_sec,
            end_sec=end_sec,
            lines=lines,
        )


@dataclass
class LyricsDocument:
    title: str
    artist: str = ""
    remix_tag: str = ""
    credit_tag: str = ""
    duration_sec: float = 0.0
    intro_end_sec: float = 0.0
    is_instrumental: bool = False
    blocks: list[LyricBlock] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "meta": {
                "title": self.title,
                "artist": self.artist,
                "remix_tag": self.remix_tag,
                "credit_tag": self.credit_tag,
                "duration_sec": round(self.duration_sec, 3),
                "intro_end_sec": round(self.intro_end_sec, 3),
                "is_instrumental": self.is_instrumental,
            },
            "blocks": [b.to_dict() for b in self.blocks],
        }

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(target)

    @classmethod
    def load(cls, path: str | Path) -> "LyricsDocument":
        payload = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        return cls.from_dict(payload)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "LyricsDocument":
        meta = payload.get("meta", {}) if isinstance(payload, dict) else {}
        blocks = [
            LyricBlock.from_dict(b, idx=i)
            for i, b in enumerate(payload.get("blocks", []))
            if isinstance(b, dict)
        ]
        is_inst = bool(meta.get("is_instrumental", len(blocks) == 0))
        first_word_sec = blocks[0].start_sec if blocks else 0.0
        intro_end = float(meta.get("intro_end_sec", max(0.0, first_word_sec - 0.35) if blocks else 0.0))
        return cls(
            title=str(meta.get("title", "UNKNOWN TRACK")),
            artist=str(meta.get("artist", "")),
            remix_tag=str(meta.get("remix_tag", "")),
            credit_tag=str(meta.get("credit_tag", "")),
            duration_sec=float(meta.get("duration_sec", 0.0)),
            intro_end_sec=intro_end,
            is_instrumental=is_inst,
            blocks=blocks,
        )

    def shift_all(self, offset_sec: float) -> None:
        for block in self.blocks:
            block.start_sec = max(0.0, block.start_sec + offset_sec)
            block.end_sec = max(block.start_sec + 0.1, block.end_sec + offset_sec)
            for line in block.lines:
                line.start_sec = max(0.0, line.start_sec + offset_sec)
                line.end_sec = max(line.start_sec + 0.05, line.end_sec + offset_sec)
                for word in line.words:
                    word.start = max(0.0, word.start + offset_sec)
                    word.end = max(word.start + 0.02, word.end + offset_sec)
        if self.blocks:
            self.intro_end_sec = max(0.0, self.blocks[0].start_sec - 0.35)


def synthesize_even_word_timings(text: str, start_sec: float, end_sec: float) -> list[WordTiming]:
    tokens = [tok for tok in text.strip().split() if tok]
    if not tokens:
        return []
    span = max(0.15, end_sec - start_sec)
    total_chars = sum(len(t) for t in tokens) or len(tokens)
    cursor = start_sec
    words: list[WordTiming] = []
    for tok in tokens:
        weight = len(tok) / total_chars
        dur = span * weight
        words.append(WordTiming(text=tok, start=cursor, end=cursor + dur))
        cursor += dur
    words[-1].end = max(words[-1].start + 0.02, end_sec)
    return words


def group_lines_into_blocks(
    lines: list[LyricLine],
    lines_per_block: int = 4,
    duration_sec: float = 0.0,
    break_gap_sec: float = 3.2,
) -> list[LyricBlock]:
    clean_lines = [ln for ln in lines if ln.text.strip()]
    if not clean_lines:
        return []

    # Split into chunks of up to lines_per_block, breaking early on instrumental gaps > break_gap_sec
    chunks: list[list[LyricLine]] = []
    cur: list[LyricLine] = []
    for ln in clean_lines:
        if cur and (len(cur) >= lines_per_block or (ln.start_sec - cur[-1].end_sec) > break_gap_sec):
            chunks.append(cur)
            cur = [ln]
        else:
            cur.append(ln)
    if cur:
        chunks.append(cur)

    blocks: list[LyricBlock] = []
    for idx, chunk in enumerate(chunks):
        start_s = chunk[0].start_sec
        if idx + 1 < len(chunks):
            next_start = chunks[idx + 1][0].start_sec
            # Hide cleanly during long instrumental breaks; transition smoothly on normal phrasing
            end_s = min(next_start - 0.08, chunk[-1].end_sec + 0.75)
        else:
            # Auto-hide 0.75s after the final sung word finishes (never linger through instrumental outro!)
            end_s = chunk[-1].end_sec + 0.75
            if duration_sec > 0:
                end_s = min(duration_sec, end_s)
        end_s = max(chunk[-1].end_sec + 0.15, end_s)
        blocks.append(
            LyricBlock(
                block_index=idx,
                start_sec=max(0.0, start_s - 0.18),
                end_sec=end_s,
                lines=chunk,
            )
        )
    return blocks
