"""Segment-to-paragraph plain-text formatting and vocabulary prompt loading."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

SENTENCE_ENDINGS = (".", "?", "!")


def _extract_segment(segment: Any) -> tuple[float, float, str]:
    """Extract (start, end, text) from a faster-whisper Segment or 3-tuple."""
    if hasattr(segment, "start") and hasattr(segment, "end") and hasattr(segment, "text"):
        return float(segment.start), float(segment.end), str(segment.text)
    start, end, text = segment
    return float(start), float(end), str(text)


class ParagraphFormatter:
    """Incrementally formats speech segments into readable paragraphs."""

    def __init__(self, pause_threshold: float = 1.5, max_chars: int = 600) -> None:
        self.pause_threshold = pause_threshold
        self.max_chars = max_chars
        self._parts: list[str] = []
        self._char_len: int = 0
        self._prev_end: float | None = None

    def _flush_current(self) -> str | None:
        if not self._parts:
            return None
        paragraph = " ".join(self._parts)
        self._parts.clear()
        self._char_len = 0
        return paragraph

    def feed(self, start: float, end: float, text: str) -> list[str]:
        """Feed one segment and return any completed paragraphs."""
        clean = text.strip()
        if not clean:
            return []

        emitted: list[str] = []
        if (
            self._parts
            and self._prev_end is not None
            and (start - self._prev_end) > self.pause_threshold
        ):
            done = self._flush_current()
            if done:
                emitted.append(done)

        self._char_len += len(clean) + (1 if self._parts else 0)
        self._parts.append(clean)
        self._prev_end = end

        if self._char_len >= self.max_chars and clean.endswith(SENTENCE_ENDINGS):
            done = self._flush_current()
            if done:
                emitted.append(done)

        return emitted

    def finish(self) -> str | None:
        """Flush and return any remaining paragraph text."""
        return self._flush_current()


def format_segments(
    segments: Iterable[Any],
    pause: float = 1.5,
    max_chars: int = 600,
) -> str:
    """Format an iterable of segments into paragraphed plain text."""
    formatter = ParagraphFormatter(pause_threshold=pause, max_chars=max_chars)
    paragraphs: list[str] = []
    for seg in segments:
        start, end, text = _extract_segment(seg)
        paragraphs.extend(formatter.feed(start, end, text))
    tail = formatter.finish()
    if tail:
        paragraphs.append(tail)
    if not paragraphs:
        return ""
    return "\n\n".join(paragraphs) + "\n"


def load_vocab(vocab_path: Path, max_chars: int = 800) -> str:
    """Read a vocabulary file, join entries with commas, and cap near max_chars."""
    raw = vocab_path.read_text(encoding="utf-8")
    entries: list[str] = []
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        entries.append(stripped)

    if not entries:
        return ""

    joined = ", ".join(entries)
    if len(joined) <= max_chars:
        return joined

    cutoff = joined.rfind(", ", 0, max_chars)
    if cutoff > 0:
        return joined[:cutoff]
    return joined[:max_chars].rstrip(", ")
