import re
from dataclasses import dataclass
from collections import Counter
from typing import Callable


@dataclass(frozen=True)
class GuardConfig:
    min_thought_chars: int = 24
    repeat_threshold: int = 3
    window_chars: int = 120
    stall_seconds: float = 90.0
    attempt_max_seconds: float = 300.0
    max_attempts: int = 2


def normalize_thought(text: str) -> str:
    """Normalize text by collapsing whitespace, lowercasing, and trimming punctuation."""
    return re.sub(r"\s+", " ", text).strip().lower().rstrip(".!?,;:")


class LoopDetector:
    def __init__(self, config: GuardConfig):
        self.config = config
        self._buffer = ""
        self._thought_history = []
        self._all_thoughts = ""
        self._disarmed = False

    def feed_reasoning(self, text: str) -> bool:
        """
        Feed new reasoning text. Returns True if a loop is detected.
        Returns False immediately if disarmed.
        """
        if self._disarmed:
            return False

        # Append text to buffer
        self._buffer += text

        # Check buffer directly for unsegmented loops (where \n\n never appears)
        lookback = self.config.window_chars * self.config.repeat_threshold * 3
        recent_buf = self._buffer[-lookback:]
        if len(recent_buf) >= self.config.window_chars * self.config.repeat_threshold:
            norm_buf = normalize_thought(recent_buf)
            if len(norm_buf) >= self.config.window_chars * self.config.repeat_threshold:
                fw = norm_buf[-self.config.window_chars:]
                if norm_buf.count(fw) >= self.config.repeat_threshold:
                    return True

        # Split on double newlines; keep the last incomplete segment
        parts = self._buffer.split("\n\n")
        # All but the last are complete segments
        complete_segments = parts[:-1]
        # Last part is the open remainder
        self._buffer = parts[-1]

        # Process each complete segment
        for segment in complete_segments:
            normalized = normalize_thought(segment)
            # Skip short thoughts
            if len(normalized) < self.config.min_thought_chars:
                continue

            self._thought_history.append(normalized)

            # Check 1: Consecutive repeats in a row (A -> A -> A)
            if len(self._thought_history) >= self.config.repeat_threshold:
                last_n = self._thought_history[-self.config.repeat_threshold:]
                if all(t == last_n[0] for t in last_n):
                    return True

            # Check 2: Tight 2-step cycle (A -> B -> A -> B -> A -> B)
            cycle_len = self.config.repeat_threshold * 2
            if len(self._thought_history) >= cycle_len:
                last_cycle = self._thought_history[-cycle_len:]
                a, b = last_cycle[0], last_cycle[1]
                if a != b and all(last_cycle[i] == (a if i % 2 == 0 else b) for i in range(cycle_len)):
                    return True

            # Check 3: Sliding window of 6 thoughts (allows 1-2 filler thoughts between loop steps)
            if len(self._thought_history) >= 6:
                if self._thought_history[-6:].count(normalized) >= self.config.repeat_threshold:
                    return True

            # Add to all thoughts
            self._all_thoughts += normalized + " "

        return False

    def disarm(self) -> None:
        """Disarm the detector; feed_reasoning will always return False."""
        self._disarmed = True

    @property
    def disarmed(self) -> bool:
        """Check if detector is disarmed."""
        return self._disarmed


class StallClock:
    def __init__(self, config: GuardConfig, clock: Callable[[], float]):
        self.config = config
        self.clock = clock
        self._t0 = None
        self._last = None

    def start_attempt(self) -> None:
        """Mark the start of a new attempt."""
        now = self.clock()
        self._t0 = now
        self._last = now

    def mark(self) -> None:
        """Mark activity; resets the gap timer."""
        self._last = self.clock()

    def stalled(self) -> bool:
        """
        Check if stalled. Returns True if the gap since last mark exceeds
        stall_seconds, or the total attempt time exceeds attempt_max_seconds.
        """
        if self._t0 is None or self._last is None:
            return False

        now = self.clock()
        gap = now - self._last
        total = now - self._t0

        return gap > self.config.stall_seconds or total > self.config.attempt_max_seconds
