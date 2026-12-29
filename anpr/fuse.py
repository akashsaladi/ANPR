"""Combine the readings of one vehicle over many frames into one plate.

A vehicle is seen in many frames. Blur, glare and angle change from frame to
frame, so the readings make different mistakes. Adding their log probabilities
lets clear frames outvote bad ones, character by character.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .plates import ALPHABET, SLOTS, Candidate, decode

FLOOR = np.log(1e-4)


@dataclass
class Reading:
    frame: int
    log_probs: np.ndarray
    # 0..1, how good the crop looked (size and sharpness)
    quality: float = 1.0


@dataclass
class PlateVote:
    """Readings of one tracked vehicle."""

    max_readings: int = 15
    # Neighbouring frames repeat the same mistake, so they are not independent
    # evidence. The total weight is capped at this many "independent" views.
    effective_views: float = 4.0
    readings: list[Reading] = field(default_factory=list)
    _seen_frames: set[int] = field(default_factory=set, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if isinstance(self.max_readings, bool) or not isinstance(self.max_readings, (int, np.integer)) or self.max_readings <= 0:
            raise ValueError("max_readings must be a positive integer")
        self.max_readings = int(self.max_readings)
        if (
            isinstance(self.effective_views, bool)
            or not isinstance(self.effective_views, (int, float, np.integer, np.floating))
            or not np.isfinite(self.effective_views)
            or self.effective_views <= 0
        ):
            raise ValueError("effective_views must be finite and positive")
        self.effective_views = float(self.effective_views)
        seen: set[int] = set()
        for r in self.readings:
            if isinstance(r.frame, bool) or not isinstance(r.frame, (int, np.integer)) or r.frame < 0:
                raise ValueError("frame must be a non-negative integer")
            frame = int(r.frame)
            if frame in seen:
                raise ValueError(f"duplicate frame {frame}")
            seen.add(frame)
        self._seen_frames = seen

    def add(self, frame: int, log_probs: np.ndarray, quality: float = 1.0) -> None:
        if isinstance(frame, bool) or not isinstance(frame, (int, np.integer)) or frame < 0:
            raise ValueError("frame must be a non-negative integer")
        frame = int(frame)
        if frame in self._seen_frames or any(r.frame == frame for r in self.readings):
            raise ValueError(f"duplicate frame {frame}")
        lp = np.asarray(log_probs, dtype=float)
        if lp.shape != (SLOTS, len(ALPHABET)):
            raise ValueError(f"unexpected reading shape {lp.shape}")
        if np.isnan(lp).any() or np.isposinf(lp).any():
            raise ValueError("log_probs must not contain NaN or +inf")
        if (
            isinstance(quality, bool)
            or not isinstance(quality, (int, float, np.integer, np.floating))
            or not np.isfinite(quality)
            or quality < 0
        ):
            raise ValueError("quality must be finite and non-negative")
        # A floor keeps one confident mistake from vetoing the right character.
        reading = Reading(frame, np.maximum(lp, FLOOR), float(np.clip(quality, 0.05, 1.0)))
        self._seen_frames.add(frame)
        self.readings.append(reading)
        if len(self.readings) > self.max_readings:
            # Drop by index to avoid dataclass equality over numpy arrays.
            drop = min(range(len(self.readings)), key=lambda i: self.readings[i].quality)
            self.readings.pop(drop)

    def fused(self) -> np.ndarray | None:
        if not self.readings:
            return None
        w = np.array([r.quality for r in self.readings], dtype=float)
        w *= min(self.effective_views, len(w)) / w.sum()
        return np.tensordot(w, np.stack([r.log_probs for r in self.readings]), axes=1)

    def result(self, k: int = 5) -> list[Candidate]:
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k <= 0:
            raise ValueError("k must be a positive integer")
        f = self.fused()
        return [] if f is None else decode(f, int(k))

    def agreement(self, text: str) -> float:
        """Share of single frames whose own best answer is `text`."""
        if not self.readings:
            return 0.0
        matches = 0
        for r in self.readings:
            cands = decode(r.log_probs, 1)
            if cands and cands[0].text == text:
                matches += 1
        return matches / len(self.readings)
