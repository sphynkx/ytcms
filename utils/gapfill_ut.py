"""
Second pass over the gaps of generated captions (pure functions; the decoding itself is done by the provider).

Whisper silently skips stretches of poor audio. A long pause between two captions is therefore either a real
pause or a lost stretch of speech. This module finds the pauses, decides which of them are worth decoding again,
and filters what the second decoding returns: in a real pause Whisper happily invents text, so the new
segments have to pass strict checks (it is better to leave a gap than to put in a phantom line).
"""
from __future__ import annotations

import difflib
from typing import Any, Dict, List, Optional, Tuple


from utils.audio_ut import WavFile, speech_intervals
from utils.hallucination_ut import normalize_phrase

Seg = Dict[str, Any]


def find_gaps(segs: List[Seg], duration: float, min_sec: float) -> List[Tuple[float, float, int]]:
    """[(start, end, index_of_the_segment_before_or_-1)] for every gap of at least min_sec."""
    out: List[Tuple[float, float, int]] = []
    if min_sec <= 0:
        return out
    prev_end = 0.0
    prev_idx = -1
    for i, s in enumerate(segs):
        if float(s["start"]) - prev_end >= min_sec:
            out.append((prev_end, float(s["start"]), prev_idx))
        prev_end = max(prev_end, float(s["end"]))
        prev_idx = i
    if duration - prev_end >= min_sec:
        out.append((prev_end, duration, prev_idx))
    return out


def speech_seconds(wav: WavFile, t0: float, t1: float) -> float:
    """Seconds of speech-like sound in [t0, t1] (energy detector)."""
    try:
        x = wav.read(t0, t1)
        ctx = wav.read(t0 - 15.0, t1 + 15.0)
        return sum(b - a for a, b in speech_intervals(x, t0, ctx, min_pause=0.3))
    except Exception:
        return 0.0


def _similar(a: str, b: str) -> bool:
    na, nb = normalize_phrase(a), normalize_phrase(b)
    if not na or not nb:
        return False
    return na == nb or difflib.SequenceMatcher(None, na, nb).ratio() >= 0.85


def accept_segments(new: List[Seg], gap: Tuple[float, float], before: Optional[Seg], after: Optional[Seg],
                    max_nsp: float, min_logprob: float) -> List[Seg]:
    """
    Keep the segments of a re-decoded gap that look like real speech. Segments are clipped to the gap.
    A segment is dropped when: it lies outside the gap; Whisper itself thinks it is not speech (nsp);
    its confidence is very low; it has almost no letters; it repeats the neighbouring caption; the speech
    rate is impossible (a phantom over a few words of noise).
    """
    g0, g1 = gap
    kept: List[Seg] = []
    seen: List[str] = []
    for s in new:
        a, b = float(s["start"]), float(s["end"])
        mid = (a + b) / 2.0
        if not (g0 - 0.2 <= mid <= g1 + 0.2):
            continue
        text = (s.get("text") or "").strip()
        letters = sum(1 for c in text if c.isalnum())
        if letters < 3:
            continue
        nsp = s.get("nsp")
        if nsp is not None and float(nsp) > max_nsp:
            continue
        lp = s.get("lp")
        if lp is not None and float(lp) < min_logprob:
            continue
        cps = letters / max(b - a, 0.1)
        if cps > 30.0:
            continue
        if before is not None and _similar(text, before.get("text", "")):
            continue
        if after is not None and _similar(text, after.get("text", "")):
            continue
        if any(_similar(text, t) for t in seen):
            continue
        seen.append(text)
        s = dict(s)
        s["start"], s["end"] = max(a, g0), min(b, g1)
        if s["end"] - s["start"] < 0.2:
            continue
        kept.append(s)
    return kept
