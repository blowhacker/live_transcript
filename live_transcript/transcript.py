"""Transcript accumulation and windowing."""

import time
from dataclasses import dataclass, field


@dataclass
class Segment:
    """A single transcript segment."""

    text: str
    speaker: int | None = None
    start_time: float = 0.0
    end_time: float = 0.0
    is_final: bool = True
    timestamp: float = field(default_factory=time.time)


class TranscriptAccumulator:
    """Buffers transcript segments and provides windowed access for LLM processing."""

    def __init__(self, window_seconds: float = 300.0):
        self._segments: list[Segment] = []
        self._window_seconds = window_seconds
        self._last_processed_index = 0

    def add_segment(self, segment: Segment) -> None:
        """Add a finalized transcript segment."""
        if segment.is_final and segment.text.strip():
            self._segments.append(segment)

    @property
    def segments(self) -> list[Segment]:
        return list(self._segments)

    @property
    def full_text(self) -> str:
        """Return the full transcript as formatted text with speaker labels."""
        return self._format_segments(self._segments)

    def get_window(self) -> str:
        """Return the transcript within the configured time window."""
        if not self._segments:
            return ""
        cutoff = time.time() - self._window_seconds
        windowed = [s for s in self._segments if s.timestamp >= cutoff]
        return self._format_segments(windowed)

    def get_new_segments(self) -> str:
        """Return transcript text added since the last call to this method."""
        new = self._segments[self._last_processed_index :]
        self._last_processed_index = len(self._segments)
        return self._format_segments(new)

    def has_new_content(self) -> bool:
        """Check if there are unprocessed segments."""
        return self._last_processed_index < len(self._segments)

    def _format_segments(self, segments: list[Segment]) -> str:
        """Format segments into readable text with speaker turns."""
        if not segments:
            return ""
        lines = []
        current_speaker = None
        for seg in segments:
            if seg.speaker is not None and seg.speaker != current_speaker:
                current_speaker = seg.speaker
                lines.append(f"\n[Speaker {current_speaker}]")
            lines.append(seg.text)
        return " ".join(lines).strip()

    def export(self) -> str:
        """Export the full transcript for saving to file."""
        lines = []
        current_speaker = None
        for seg in self._segments:
            if seg.speaker is not None and seg.speaker != current_speaker:
                current_speaker = seg.speaker
                lines.append(f"\n--- Speaker {current_speaker} ---")
            lines.append(seg.text)
        return "\n".join(lines).strip()
