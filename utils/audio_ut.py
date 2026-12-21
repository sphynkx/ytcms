"""
Small audio helpers (numpy only): reading pieces of the 16 kHz mono wav that the worker extracts,
and a simple energy-based speech/pause detector used to place text on the time axis.

The detector is deliberately simple (no models, no extra packages): it only has to tell "somebody is
speaking" from "pause" with ~0.1 s accuracy inside a window that is already known to contain speech.
"""
from __future__ import annotations

import wave
from typing import List, Tuple

import numpy as np

SR = 16000
_WIN = 480          # 30 ms
_HOP = 160          # 10 ms
FPS = SR / _HOP     # 100 frames per second

Interval = Tuple[float, float]


class WavFile:
    """Random access to a 16 kHz / mono / 16-bit wav without loading all of it."""

    def __init__(self, path: str) -> None:
        self._w = wave.open(path, "rb")
        if self._w.getframerate() != SR or self._w.getnchannels() != 1 or self._w.getsampwidth() != 2:
            self._w.close()
            raise ValueError("expected a 16 kHz / mono / 16-bit wav")
        self.duration = self._w.getnframes() / float(SR)

    def read(self, t0: float, t1: float) -> np.ndarray:
        t0 = max(0.0, t0)
        t1 = min(self.duration, t1)
        if t1 <= t0:
            return np.zeros(0, dtype=np.float32)
        self._w.setpos(int(t0 * SR))
        raw = self._w.readframes(int((t1 - t0) * SR))
        return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

    def close(self) -> None:
        try:
            self._w.close()
        except Exception:
            pass


def frame_db(x: np.ndarray) -> np.ndarray:
    """Energy of 30 ms frames (10 ms hop) in dB. Empty input -> empty array."""
    if x.size < _WIN:
        return np.zeros(0, dtype=np.float32)
    n = 1 + (x.size - _WIN) // _HOP
    # cumulative sum of squares -> frame energies without a Python loop
    c = np.concatenate(([0.0], np.cumsum(x.astype(np.float64) ** 2)))
    starts = np.arange(n) * _HOP
    e = (c[starts + _WIN] - c[starts]) / _WIN
    return (10.0 * np.log10(e + 1e-10)).astype(np.float32)


def _median_filter(a: np.ndarray, k: int) -> np.ndarray:
    if a.size == 0 or k <= 1:
        return a
    pad = k // 2
    p = np.pad(a, (pad, pad), mode="edge")
    w = np.lib.stride_tricks.sliding_window_view(p, k)
    return np.median(w, axis=1)


def speech_intervals(x: np.ndarray, t0: float, context: np.ndarray | None = None,
                     min_pause: float = 0.25, min_speech: float = 0.12) -> List[Interval]:
    """
    Speech intervals (absolute seconds, t0 = time of x[0]) found by adaptive energy thresholding.
    `context` (optional) is a longer piece of audio around x used only to estimate the noise floor.
    """
    db = frame_db(x)
    if db.size == 0:
        return []
    ref = frame_db(context) if context is not None and context.size >= _WIN * 10 else db
    floor = float(np.percentile(ref, 10))
    top = float(np.percentile(ref, 95))
    if top - floor < 6.0:                      # no dynamics: nothing to separate
        if top < -42.0:                        # ... and very quiet: digital silence / faint hiss
            return []
        return [(t0, t0 + x.size / SR)]
    thr = max(floor + 6.0, floor + 0.35 * (top - floor))
    voiced = _median_filter((db > thr).astype(np.float32), 5) > 0.5

    out: List[Interval] = []
    i, n = 0, voiced.size
    while i < n:
        if not voiced[i]:
            i += 1
            continue
        j = i
        while j < n and voiced[j]:
            j += 1
        out.append((t0 + i / FPS, t0 + j / FPS))
        i = j
    # close short pauses, drop blips
    merged: List[List[float]] = []
    for a, b in out:
        if merged and a - merged[-1][1] < min_pause:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged if b - a >= min_speech]
