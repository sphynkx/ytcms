"""
Speaker labelling of WebVTT captions (pure functions, no heavy dependencies).

Labels are written as WebVTT *class spans* wrapping the whole cue payload:

    00:00:01.000 --> 00:00:03.500
    <c.spk1>Hello there.</c>

    00:00:03.600 --> 00:00:05.000
    <c.spk2>Hi!</c>

Why class spans (and not <v Name>):
  - we only distinguish speakers, we do not name them;
  - the player maps classes spk1..spkN to a colour palette via CSS;
  - the same tags are valid WebVTT, so other players just ignore the colour.

Cue text is never modified, only wrapped. Everything else in the file
(header, NOTE/STYLE/REGION blocks, cue ids, cue settings, line breaks inside
cues) is preserved verbatim; only the amount of blank lines between blocks is
normalized to exactly one. That is what makes it safe to run over captions
that were edited by hand.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

# (start_sec, end_sec, speaker_id)
Turn = Tuple[float, float, int]

_TS = r"(?:\d+:)?\d{1,2}:\d{2}\.\d{3}"
_TIMING_RE = re.compile(rf"^\s*({_TS})\s*-->\s*({_TS})(.*)$")
_BLOCK_SPLIT_RE = re.compile(r"\n{2,}")
_RAW_PREFIXES = ("NOTE", "STYLE", "REGION")


def parse_ts(ts: str) -> float:
    parts = ts.strip().split(":")
    sec = float(parts[-1])
    mins = int(parts[-2]) if len(parts) >= 2 else 0
    hours = int(parts[-3]) if len(parts) >= 3 else 0
    return hours * 3600 + mins * 60 + sec


@dataclass
class Block:
    """One blank-line separated block of a VTT file."""
    raw: str                      # original text of the block (no trailing blank lines)
    is_cue: bool = False
    cue_id: Optional[str] = None  # optional identifier line
    timing: str = ""              # the complete "a --> b settings" line, as is
    start: float = 0.0
    end: float = 0.0
    payload: str = ""             # cue text (may contain several lines)


@dataclass
class VttDoc:
    header: str                   # first block, "WEBVTT ..." as is
    blocks: List[Block] = field(default_factory=list)

    def cues(self) -> List[Block]:
        return [b for b in self.blocks if b.is_cue]


def parse_vtt(text: str) -> VttDoc:
    t = (text or "").replace("\r\n", "\n").replace("\r", "\n").lstrip("﻿")
    chunks = [c for c in _BLOCK_SPLIT_RE.split(t.strip("\n")) if c.strip() != ""]
    if not chunks or not chunks[0].lstrip().startswith("WEBVTT"):
        raise ValueError("not a WebVTT file (missing WEBVTT header)")

    doc = VttDoc(header=chunks[0])
    for chunk in chunks[1:]:
        lines = chunk.split("\n")
        first = lines[0].lstrip()
        if first.startswith(_RAW_PREFIXES):
            doc.blocks.append(Block(raw=chunk))
            continue

        idx = None
        for i in (0, 1):
            if i < len(lines) and _TIMING_RE.match(lines[i]):
                idx = i
                break
        if idx is None:
            doc.blocks.append(Block(raw=chunk))
            continue

        m = _TIMING_RE.match(lines[idx])
        doc.blocks.append(
            Block(
                raw=chunk,
                is_cue=True,
                cue_id=lines[0] if idx == 1 else None,
                timing=lines[idx],
                start=parse_ts(m.group(1)),
                end=parse_ts(m.group(2)),
                payload="\n".join(lines[idx + 1:]),
            )
        )
    return doc


def render_vtt(doc: VttDoc) -> str:
    out: List[str] = [doc.header]
    for b in doc.blocks:
        if not b.is_cue:
            out.append(b.raw)
            continue
        lines: List[str] = []
        if b.cue_id is not None:
            lines.append(b.cue_id)
        lines.append(b.timing)
        if b.payload != "":
            lines.append(b.payload)
        out.append("\n".join(lines))
    return "\n\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# wrapping / unwrapping
# ---------------------------------------------------------------------------

def _wrap_re(prefix: str) -> "re.Pattern[str]":
    return re.compile(rf"^<c\.{re.escape(prefix)}\d+>(.*)</c>$", re.S)


def unwrap_speaker(payload: str, prefix: str = "spk") -> str:
    """Remove our wrapper (if present) so that a cue can be labelled again."""
    m = _wrap_re(prefix).match(payload)
    return m.group(1) if m else payload


def wrap_speaker(payload: str, speaker_no: int, prefix: str = "spk") -> str:
    return f"<c.{prefix}{speaker_no}>{payload}</c>"


def strip_speaker_tags(vtt_text: str, prefix: str = "spk") -> str:
    """Return the captions without our speaker wrappers (for plain consumers)."""
    doc = parse_vtt(vtt_text)
    for b in doc.cues():
        b.payload = unwrap_speaker(b.payload, prefix)
    return render_vtt(doc)


def has_speaker_tags(vtt_text: str, prefix: str = "spk") -> bool:
    return re.search(rf"<c\.{re.escape(prefix)}\d+>", vtt_text or "") is not None


# ---------------------------------------------------------------------------
# assignment
# ---------------------------------------------------------------------------

def assign_speakers(
    cues: Sequence[Tuple[float, float]],
    turns: Sequence[Turn],
    nearest_sec: float = 1.5,
) -> List[Optional[int]]:
    """
    For each cue pick the speaker whose turns overlap it the most.
    A cue without any overlap takes the nearest turn within `nearest_sec`,
    otherwise None (resolved later by normalize_speakers).
    """
    ts = sorted(turns, key=lambda t: (t[0], t[1]))
    out: List[Optional[int]] = []
    for (cs, ce) in cues:
        if ce < cs:
            ce = cs
        overlap: Dict[int, float] = {}
        best_gap = None
        best_spk: Optional[int] = None
        for (ts_, te_, spk) in ts:
            if ts_ >= ce and ts_ - ce > nearest_sec:
                break  # turns are sorted by start: nothing later can be near
            ov = min(ce, te_) - max(cs, ts_)
            if ov > 0:
                overlap[spk] = overlap.get(spk, 0.0) + ov
            else:
                gap = max(ts_ - ce, cs - te_)
                if gap <= nearest_sec and (best_gap is None or gap < best_gap):
                    best_gap, best_spk = gap, spk
        if overlap:
            out.append(max(overlap.items(), key=lambda kv: kv[1])[0])
        else:
            out.append(best_spk)
    return out


def normalize_speakers(
    assigned: Sequence[Optional[int]],
    durations: Sequence[float],
    min_speaker_sec: float = 3.0,
    max_speakers: int = 8,
    min_speaker_ratio: float = 0.0,
    exact_speakers: int = 0,
) -> List[Optional[int]]:
    """
    - drop speakers whose total speaking time (sum of their cue durations)
      is below `min_speaker_sec` or below `min_speaker_ratio` of all speech
      (usually clustering noise: one person split into several "speakers" by intonation).
      `min_speaker_sec` is capped at 15% of all speech, otherwise in a short clip
      a real speaker with one short phrase would always be thrown away.
      If the user gave the exact number of speakers (`exact_speakers` > 0), nobody is dropped:
      the number is a statement of fact, not a guess to be "corrected";
    - keep at most `max_speakers` of the most talkative ones;
    - cues left without a speaker inherit the previous cue's speaker
      (or the next one at the very beginning);
    - number speakers 1..N in order of first appearance;
    - if fewer than two speakers remain, return all None
      (a monologue needs no colouring).
    """
    total: Dict[int, float] = {}
    for spk, dur in zip(assigned, durations):
        if spk is not None:
            total[spk] = total.get(spk, 0.0) + max(0.0, dur)

    all_sec = sum(total.values())
    if int(exact_speakers) > 0:
        need = 0.0
        max_speakers = max(int(max_speakers), int(exact_speakers))
    else:
        need = max(min(float(min_speaker_sec), 0.15 * all_sec), float(min_speaker_ratio) * all_sec)
    keep = [s for s, t in total.items() if t >= need]
    keep.sort(key=lambda s: -total[s])
    keep = set(keep[: max(1, int(max_speakers))])

    cleaned: List[Optional[int]] = [s if (s is not None and s in keep) else None for s in assigned]

    prev: Optional[int] = None
    for i, s in enumerate(cleaned):
        if s is None:
            cleaned[i] = prev
        else:
            prev = s
    nxt: Optional[int] = None
    for i in range(len(cleaned) - 1, -1, -1):
        if cleaned[i] is None:
            cleaned[i] = nxt
        else:
            nxt = cleaned[i]

    if len({s for s in cleaned if s is not None}) < 2:
        return [None] * len(cleaned)

    order: Dict[int, int] = {}
    result: List[Optional[int]] = []
    for s in cleaned:
        if s is None:
            result.append(None)
            continue
        if s not in order:
            order[s] = len(order) + 1
        result.append(order[s])
    return result


# ---------------------------------------------------------------------------
# high level
# ---------------------------------------------------------------------------

def label_vtt_text(
    vtt_text: str,
    turns: Sequence[Turn],
    *,
    prefix: str = "spk",
    min_speaker_sec: float = 3.0,
    max_speakers: int = 8,
    nearest_sec: float = 1.5,
    min_speaker_ratio: float = 0.0,
    exact_speakers: int = 0,
) -> Tuple[str, Dict[str, object]]:
    """
    Label every cue of `vtt_text` with the speaker taken from `turns`.
    Returns (new_vtt_text, info). `info["speakers"]` is the number of distinct
    speakers that ended up in the file (0 if the file was left unlabelled).
    Idempotent: our own wrappers are removed first.
    """
    doc = parse_vtt(vtt_text)
    cues = doc.cues()
    for b in cues:
        b.payload = unwrap_speaker(b.payload, prefix)

    assigned = assign_speakers([(b.start, b.end) for b in cues], turns, nearest_sec)
    labels = normalize_speakers(
        assigned,
        [b.end - b.start for b in cues],
        min_speaker_sec=min_speaker_sec,
        max_speakers=max_speakers,
        min_speaker_ratio=min_speaker_ratio,
        exact_speakers=exact_speakers,
    )

    # speaking time per raw cluster BEFORE the clean-up (for calibration), longest first
    raw_sec: Dict[int, float] = {}
    for spk, b in zip(assigned, cues):
        if spk is not None:
            raw_sec[spk] = raw_sec.get(spk, 0.0) + max(0.0, b.end - b.start)

    n_spk = len({x for x in labels if x is not None})
    if n_spk >= 2:
        for b, lab in zip(cues, labels):
            if lab is not None and b.payload != "":
                b.payload = wrap_speaker(b.payload, lab, prefix)

    info: Dict[str, object] = {
        "speakers": n_spk,
        "cues": len(cues),
        "cues_labelled": sum(1 for x in labels if x is not None) if n_spk >= 2 else 0,
        "raw_clusters": len({s for s in assigned if s is not None}),
        "raw_speaker_sec": sorted((round(v, 1) for v in raw_sec.values()), reverse=True),
    }
    return render_vtt(doc), info
