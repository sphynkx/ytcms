"""
Normalization of hand-edited WebVTT captions: place text on the time axis and split it into short cues.

Editing syntax. A marker goes at the END OF THE TIMING LINE (after the times, where WebVTT allows cue
settings; players ignore an unknown setting, so a forgotten marker breaks nothing) or, alternatively, at the very
start of the cue text:

    <no marker>        a normal cue: its times are trusted (anchor), the text is kept;
    ... --> ... +      NEW text, no times needed (the times of the cue are ignored, only the ORDER in the file
                       counts): it fills the space between the neighbouring anchors;
    ... --> ... -      REPLACEMENT: the text of the cue is the correct one; the old range of the cue is only
                       a hint, the final times are found again;
    ... --> ... +2     like "+", the speaker is 2 (the cue gets the class spk2); same for "-2";
    ++ text, -- text,  the same markers at the start of the text (++[2] text, --[2] text with a speaker).

A single "-" or "+" at the start of the text is NOT a marker (it is a dialogue dash).

Besides, a plain cue whose text cannot be said in its range (more than `soft_cps` characters per
second) is treated as "-" automatically: that is what a long text pasted into a short cue looks like.

Consecutive "+"/"-" cues form a run. A run is placed between the end of the previous anchor and the start
of the next anchor. Inside this window the pauses are found in the audio (energy detector) and the text is
spread over the SPEECH time (not over the silence), the breaks between cues snapped to pauses.

Everything is pure Python + numpy. Inline tags (<b>, <font ...>, <a href>, sub/sup ...) are never cut:
when a cue is split in the middle of a tag pair, the tag is closed at the end of the first part and
reopened at the start of the next one. A speaker wrapper <c.spkN>...</c> is preserved and re-applied.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from utils.anchor_ut import match_anchors
from utils.audio_ut import Interval, WavFile, speech_intervals
from utils.diarize_ut import parse_vtt, render_vtt, Block

_TAG = re.compile(r"<[^<>]*>")
_TOKEN = re.compile(r"<[^<>]*>|\s+|[^\s<]+|<")
_OPEN = re.compile(r"^<([A-Za-z][A-Za-z0-9]*)(?:[\s.][^<>]*)?>$")
_CLOSE = re.compile(r"^</([A-Za-z][A-Za-z0-9]*)\s*>$")
_MARK = re.compile(r"^\s*(\+\+|--)(?:\[(\d{1,2})\])?(?:\s+|(?=<)|$)")
_TIMING_MARK = re.compile(r"^([+\-])(\d{1,2})?$")
_TIMING_LINE = re.compile(r"-->\s*\S+(.*)$")
_WRAP = re.compile(r"^<c\.([A-Za-z]+)(\d+)>(.*)</c>$", re.S)
_TS_TAG = re.compile(r"^<\d+:\d{2}[:.]")
# words that should not end a cue (prepositions, conjunctions, particles), Russian and English
_NO_END = {
    "в", "во", "на", "с", "со", "к", "ко", "по", "за", "из", "от", "до", "о", "об", "у", "и", "а", "но", "да",
    "не", "ни", "что", "как", "то", "же", "бы", "ли", "для", "при", "про", "над", "под", "без", "или",
    "the", "a", "an", "of", "to", "in", "on", "and", "or", "but", "is", "at", "by", "for", "with",
}


@dataclass
class Params:
    max_chars: int = 84            # visible characters per cue (about two lines)
    max_sec: float = 6.0           # target maximum duration of a cue
    min_sec: float = 1.0           # shorter cues are extended when there is room
    soft_cps: float = 28.0         # more characters per second than this -> the cue range is only a hint
    merge_chars: int = 14          # a cue shorter than this (and short in time) is merged into a neighbour
    assumed_cps: float = 14.0      # speech rate used when a place for text has no audio information
    prefix: str = "spk"            # speaker class prefix


@dataclass
class Item:
    """One cue of the input."""
    block: Block
    kind: str                      # plain | plus | minus | soft
    text: str                      # visible text with inline tags, no wrapper, no marker, one line
    speaker: Optional[int]
    start: float
    end: float
    explicit_speaker: bool = False


@dataclass
class Report:
    cues_in: int = 0
    cues_out: int = 0
    plus: int = 0
    minus: int = 0
    soft: int = 0
    split: int = 0
    merged: int = 0
    anchors: int = 0
    anchored_runs: int = 0
    warnings: List[Dict[str, Any]] = field(default_factory=list)

    def warn(self, t: float, msg: str) -> None:
        self.warnings.append({"t": round(float(t), 2), "msg": msg})

    def as_dict(self) -> Dict[str, Any]:
        d = dict(self.__dict__)
        d["warnings"] = self.warnings[:50]
        d["warnings_total"] = len(self.warnings)
        return d


# ---------------------------------------------------------------------------
# text helpers
# ---------------------------------------------------------------------------

def visible_len(s: str) -> int:
    return len(_TAG.sub("", s))


def _split_marker(payload: str, prefix: str) -> Tuple[Optional[int], str, str, Optional[int], bool]:
    """-> (wrapper_speaker, marker ('' | '+' | '-'), text, marker_speaker, had_wrapper)"""
    s = payload.strip()
    spk: Optional[int] = None
    wrapped = False
    m = _WRAP.match(s)
    if m and m.group(1) == prefix:
        spk = int(m.group(2))
        s = m.group(3)
        wrapped = True
    mk = _MARK.match(s)
    marker, mspk = "", None
    if mk:
        marker = "+" if mk.group(1) == "++" else "-"
        mspk = int(mk.group(2)) if mk.group(2) else None
        s = s[mk.end():]
    return spk, marker, s, mspk, wrapped


def _timing_marker(timing: str) -> Tuple[str, Optional[int]]:
    """Marker among the cue settings at the end of the timing line: ('+' | '-' | '', speaker)."""
    m = _TIMING_LINE.search(timing or "")
    if not m:
        return "", None
    for tok in m.group(1).split():
        t = _TIMING_MARK.match(tok)
        if t:
            return t.group(1), (int(t.group(2)) if t.group(2) else None)
    return "", None


def _one_line(s: str) -> str:
    return " ".join(s.replace("\n", " ").split())


def tokenize_words(text: str) -> List[List[str]]:
    """Words as lists of tokens; a tag is glued to the neighbouring word and is never split."""
    words: List[List[str]] = []
    cur: List[str] = []
    for tok in _TOKEN.findall(text):
        if tok.isspace():
            if cur:
                words.append(cur)
                cur = []
        else:
            cur.append(tok)
    if cur:
        words.append(cur)
    return words


def _word_text(w: List[str]) -> str:
    return "".join(w)


def _word_visible(w: List[str]) -> str:
    return "".join(t for t in w if not _TAG.fullmatch(t))


def _punct_strength(vis: str) -> int:
    v = vis.rstrip("»\"')]”")
    if v.endswith(("...", "…")):
        return 3
    if v.endswith((".", "!", "?")):
        return 3
    if v.endswith((";", ":")):
        return 2
    if v.endswith((",", "—", "–", "-")):
        return 1
    return 0


def split_text(text: str, max_chars: int, target_pieces: Optional[int] = None) -> List[str]:
    """
    Split `text` (inline tags allowed) into pieces of at most ~max_chars visible characters, preferring
    sentence ends, then clause punctuation, avoiding a cue that ends with a preposition/conjunction.
    Open inline tags are closed at the end of a piece and reopened at the start of the next one.
    """
    words = tokenize_words(text)
    n = len(words)
    if n == 0:
        return []
    vis = [_word_visible(w) for w in words]
    lens = [len(v) for v in vis]
    total = sum(lens) + max(0, n - 1)
    if total <= max_chars and not target_pieces or n == 1:
        return [_render_piece(words)]

    k = max(1, target_pieces or -(-total // max_chars))
    ideal = total / k

    # prefix sums of piece lengths
    pre = [0]
    for l in lens:
        pre.append(pre[-1] + l + 1)

    def plen(i: int, j: int) -> int:        # words i..j-1
        return pre[j] - pre[i] - 1

    INF = float("inf")
    # best[j] = (cost, previous index) for a split ending after word j-1
    best: List[Tuple[float, int]] = [(INF, -1)] * (n + 1)
    best[0] = (0.0, -1)
    for j in range(1, n + 1):
        for i in range(j - 1, -1, -1):
            L = plen(i, j)
            if L > max_chars and j - i > 1:
                break
            if best[i][0] == INF:
                continue
            cost = ((L - ideal) / max(ideal, 1.0)) ** 2 * 3.0 + 1.0       # +1: every piece costs a bit
            if j < n:
                s = _punct_strength(vis[j - 1])
                cost -= (0.0, 0.5, 1.0, 1.8)[s]
                if re.sub(r"\W+", "", vis[j - 1]).casefold() in _NO_END and s == 0:
                    cost += 2.0
            if L < 12 and j < n:
                cost += 1.0
            c = best[i][0] + cost
            if c < best[j][0]:
                best[j] = (c, i)
    cuts: List[Tuple[int, int]] = []
    j = n
    while j > 0:
        i = best[j][1]
        if i < 0:
            return [_render_piece(words)]
        cuts.append((i, j))
        j = i
    cuts.reverse()
    return [_render_piece(words[i:j], words[:i]) for i, j in cuts]


def _open_stack(words: Sequence[List[str]]) -> List[str]:
    """Opening tags (as text) still open after the given words."""
    stack: List[Tuple[str, str]] = []
    for w in words:
        for t in w:
            m = _CLOSE.match(t)
            if m:
                for idx in range(len(stack) - 1, -1, -1):
                    if stack[idx][0].lower() == m.group(1).lower():
                        del stack[idx:]
                        break
                continue
            m = _OPEN.match(t)
            if m and not t.endswith("/>") and not _TS_TAG.match(t):
                stack.append((m.group(1), t))
    return stack and [t for _n, t in stack] or []


def _render_piece(words: Sequence[List[str]], before: Sequence[List[str]] = ()) -> str:
    reopen = _open_stack(before) if before else []
    body = " ".join(_word_text(w) for w in words)
    full_stack = _open_stack(list(before) + list(words))
    closers = []
    for t in reversed(full_stack):
        m = _OPEN.match(t)
        if m:
            closers.append(f"</{m.group(1)}>")
    return "".join(reopen) + body + "".join(closers)


# ---------------------------------------------------------------------------
# placing text on the time axis
# ---------------------------------------------------------------------------

def _gaps(speech: List[Interval], lo: float, hi: float) -> List[Interval]:
    out: List[Interval] = []
    prev = lo
    for a, b in speech:
        if a - prev > 0.05:
            out.append((prev, a))
        prev = max(prev, b)
    if hi - prev > 0.05:
        out.append((prev, hi))
    return out


def place_units(weights: Sequence[float], lo: float, hi: float, speech: List[Interval],
                anchors: Optional[Sequence[Tuple[float, float]]] = None) -> List[Tuple[float, float]]:
    """
    Times for consecutive text units with the given weights (characters) inside the window [lo, hi].
    The units are spread over the speech time of the window; every boundary between units is moved to the
    nearest pause when there is one close by.
    """
    n = len(weights)
    if n == 0:
        return []
    sp = [(max(a, lo), min(b, hi)) for a, b in speech if min(b, hi) - max(a, lo) > 0.02]
    if not sp:
        sp = [(lo, hi)]
    total_speech = sum(b - a for a, b in sp)
    wsum = float(sum(weights)) or 1.0

    def time_at(offset: float) -> float:
        """Absolute time of the point `offset` seconds into the speech time."""
        acc = 0.0
        for a, b in sp:
            if offset <= acc + (b - a) + 1e-9:
                return a + (offset - acc)
            acc += b - a
        return sp[-1][1]

    def offset_of(t: float) -> float:
        """Speech time elapsed up to the absolute time t."""
        acc = 0.0
        for a, b in sp:
            if t >= b:
                acc += b - a
            elif t > a:
                acc += t - a
                break
            else:
                break
        return acc

    # positions of the unit boundaries in characters (units are joined by one space)
    bpos: List[float] = []
    pos = 0.0
    for w in weights[:-1]:
        pos += w
        bpos.append(pos + 0.5)
        pos += 1.0
    total_len = pos + weights[-1]

    pts: List[Tuple[float, float]] = [(0.0, sp[0][0])]
    for ap, at in (anchors or []):
        at = min(max(at, lo), hi)
        if ap > pts[-1][0] and at >= pts[-1][1] and ap < total_len:
            pts.append((float(ap), at))
    end_t = sp[-1][1] if sp[-1][1] >= pts[-1][1] else pts[-1][1]
    if len(pts) > 1:
        # the typed text may end (or start) before the window does: beyond the outer anchors go at the speaking
        # rate measured between the anchors instead of stretching the rest over the whole window
        inner = pts[1:]
        if len(inner) >= 2 and inner[-1][1] - inner[0][1] > 1.0 and inner[-1][0] > inner[0][0]:
            cps = (inner[-1][0] - inner[0][0]) / (inner[-1][1] - inner[0][1])
        else:
            cps = 14.0
        cps = min(30.0, max(6.0, cps))
        tail_t = inner[-1][1] + (total_len - inner[-1][0]) / cps * 1.15
        if tail_t < end_t:
            end_t = tail_t
        head_t = inner[0][1] - inner[0][0] / cps * 1.15
        if head_t > pts[0][1]:
            pts[0] = (0.0, head_t)
    pts.append((total_len, end_t))

    def char_time(c: float) -> float:
        for k in range(len(pts) - 1):
            c0, t0 = pts[k]
            c1, t1 = pts[k + 1]
            if c <= c1 or k == len(pts) - 2:
                f = 0.0 if c1 <= c0 else min(1.0, max(0.0, (c - c0) / (c1 - c0)))
                o0, o1 = offset_of(t0), offset_of(t1)
                if o1 - o0 < 0.05:                       # no speech between the points: plain linear time
                    return t0 + f * (t1 - t0)
                return time_at(o0 + f * (o1 - o0))
        return pts[-1][1]

    bounds: List[float] = [char_time(bp) for bp in bpos]
    gaps = _gaps(sp, lo, hi)
    snapped: List[Tuple[float, float]] = []           # (end of unit i, start of unit i+1)
    for idx, tb in enumerate(bounds):
        unit_sec = total_speech * weights[idx] / wsum
        tol = max(0.3, min(1.2, 0.5 * unit_sec))
        best = None
        for ga, gb in gaps:
            d = 0.0 if ga <= tb <= gb else min(abs(tb - ga), abs(tb - gb))
            if d <= tol and (best is None or d < best[0]):
                best = (d, ga, gb)
        if best:
            _d, ga, gb = best
            pad = min(0.12, (gb - ga) / 2.0)
            snapped.append((ga + pad, gb - pad))
        else:
            snapped.append((tb, tb))
    first = sp[0][0]
    last = sp[-1][1]
    if len(pts) > 2:                                   # anchored: the edges may be inside the window
        first = max(first, min(pts[0][1], pts[1][1]))
        last = min(last, max(pts[-1][1], pts[-2][1] + 0.5))
    out: List[Tuple[float, float]] = []
    start = first
    for i in range(n):
        end = snapped[i][0] if i < n - 1 else last
        end = max(end, start + 0.2)
        out.append((start, end))
        if i < n - 1:
            start = max(snapped[i][1], end)
    return out


# ---------------------------------------------------------------------------
# main entry
# ---------------------------------------------------------------------------

def _classify(doc_cues: List[Block], p: Params, rep: Report) -> List[Item]:
    items: List[Item] = []
    for b in doc_cues:
        wspk, marker, text, mspk, _wrapped = _split_marker(b.payload, p.prefix)
        tmark, tspk = _timing_marker(b.timing)
        if tmark:                       # the marker next to the times wins over one in the text
            marker, mspk = tmark, (tspk if tspk is not None else mspk)
        text = _one_line(text)
        spk = mspk if mspk is not None else wspk
        kind = "plain"
        if marker == "+":
            kind = "plus"
            rep.plus += 1
        elif marker == "-":
            kind = "minus"
            rep.minus += 1
        else:
            dur = max(0.0, b.end - b.start)
            vis = visible_len(text)
            if vis >= 40 and vis / max(dur, 0.05) > p.soft_cps:
                kind = "soft"
                rep.soft += 1
        items.append(Item(block=b, kind=kind, text=text, speaker=spk, start=b.start, end=b.end,
                          explicit_speaker=mspk is not None))
    return items


def _fmt(t: float) -> str:
    t = max(0.0, t)
    ms = int(round(t * 1000))
    h, r = divmod(ms, 3600000)
    m, r = divmod(r, 60000)
    s, ms = divmod(r, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def _make_cue(start: float, end: float, text: str, speaker: Optional[int], p: Params) -> Block:
    payload = f"<c.{p.prefix}{speaker}>{text}</c>" if speaker is not None else text
    timing = f"{_fmt(start)} --> {_fmt(end)}"
    return Block(raw="", is_cue=True, timing=timing, start=start, end=end, payload=payload)


def normalize_vtt(vtt_text: str, wav: Optional[WavFile], params: Optional[Params] = None,
                  asr_words=None) -> Tuple[str, Report]:
    """
    Returns (new vtt text, report). `wav` may be None: then the text is spread over the window evenly
    (no pause detection); everything else works the same.
    `asr_words(lo, hi, text)` (optional) returns [(word, start, end)] recognized in the window [lo, hi]; the words
    that are also in the typed text become anchors of the placement (see utils/anchor_ut.py).
    """
    p = params or Params()
    rep = Report()
    doc = parse_vtt(vtt_text)
    cues = doc.cues()
    rep.cues_in = len(cues)
    items = _classify(cues, p, rep)
    duration = wav.duration if wav else (max((c.end for c in cues), default=0.0) + 5.0)

    def audio_speech(lo: float, hi: float) -> List[Interval]:
        if wav is None or hi - lo < 0.2:
            return []
        try:
            x = wav.read(lo, hi)
            ctx = wav.read(lo - 8.0, hi + 8.0)
            return speech_intervals(x, lo, ctx, min_pause=0.6)
        except Exception:
            return []

    out: List[Tuple[float, float, str, Optional[int]]] = []     # (start, end, text, speaker)
    n = len(items)
    i = 0
    last_plain_speaker: Optional[int] = None
    while i < n:
        it = items[i]
        if it.kind == "plain":
            pieces = _render_plain(it, p, audio_speech, rep)
            out.extend(pieces)
            if it.speaker is not None:
                last_plain_speaker = it.speaker
            i += 1
            continue
        # a run of non-plain cues
        j = i
        while j < n and items[j].kind != "plain":
            j += 1
        run = items[i:j]
        prev_end = items[i - 1].end if i > 0 else 0.0
        next_start = items[j].start if j < n else duration
        # speaker of the cues that have none: the previous anchor's, else the next anchor's
        fallback = last_plain_speaker if last_plain_speaker is not None else (items[j].speaker if j < n else None)
        out.extend(_place_run(run, prev_end, next_start, duration, fallback, p, audio_speech, rep, asr_words))
        i = j

    out = _postprocess(out, p, rep, duration)
    # leading NOTE/STYLE blocks stay first, other non-cue blocks go to the end
    lead: List[Block] = []
    for b in doc.blocks:
        if b.is_cue:
            break
        lead.append(b)
    tail = [b for b in doc.blocks[len(lead):] if not b.is_cue]
    result_blocks: List[Block] = list(lead)
    for s_, e_, t_, spk_ in out:
        result_blocks.append(_make_cue(s_, e_, t_, spk_, p))
    result_blocks.extend(tail)
    doc.blocks = result_blocks
    rep.cues_out = len(out)
    return render_vtt(doc), rep


def _render_plain(it: Item, p: Params, speech_fn, rep: Report) -> List[Tuple[float, float, str, Optional[int]]]:
    vis = visible_len(it.text)
    if vis <= p.max_chars and (it.end - it.start) <= p.max_sec * 1.6:
        # untouched: keep the original payload line breaks
        wspk, _m, text, _ms, _w = _split_marker(it.block.payload, p.prefix)
        return [(it.start, it.end, text.strip(), it.speaker)]
    dur = max(0.2, it.end - it.start)
    speech = speech_fn(it.start, it.end)
    cps = vis / max(dur, 0.1)
    eff = min(p.max_chars, max(30, int(p.max_sec * cps))) if cps > 0 else p.max_chars
    pieces = split_text(it.text, eff)
    if len(pieces) <= 1:
        return [(it.start, it.end, it.text, it.speaker)]
    rep.split += 1
    times = place_units([visible_len(x) for x in pieces], it.start, it.end, speech)
    return [(a, b, t, it.speaker) for (a, b), t in zip(times, pieces)]


def _place_run(run: List[Item], lo: float, hi: float, duration: float, fallback: Optional[int], p: Params,
               speech_fn, rep: Report, asr_words=None) -> List[Tuple[float, float, str, Optional[int]]]:
    own_lo = min((r.start for r in run if r.kind in ("minus", "soft")), default=None)
    own_hi = max((r.end for r in run if r.kind in ("minus", "soft")), default=None)
    chars = sum(visible_len(r.text) for r in run)
    if hi - lo < 0.6:
        # the neighbours leave no room: use the own range of the soft cues, or make room after the anchor
        if own_lo is not None and own_hi is not None and own_hi - own_lo >= 0.6:
            lo, hi = own_lo, own_hi
            rep.warn(lo, "no gap between the neighbouring cues: the old range of the replaced cue was used")
        else:
            need = max(1.0, chars / p.assumed_cps)
            hi = min(duration, lo + need) if lo + need <= duration else lo + need
            rep.warn(lo, "no room for the new text between the neighbouring cues: placed right after the previous one")
    speech = speech_fn(lo, hi)
    # units: each cue is split on its own, so a speaker never leaks into the neighbour cue
    units: List[Tuple[str, Optional[int]]] = []
    total_vis = max(1, chars)
    window = max(0.5, hi - lo)
    speech_sec = sum(max(0.0, min(b, hi) - max(a, lo)) for a, b in speech) or window
    cps = total_vis / speech_sec
    eff = min(p.max_chars, max(30, int(p.max_sec * cps)))
    for r in run:
        spk = r.speaker if r.speaker is not None else fallback
        if not r.text.strip():
            continue
        for piece in split_text(r.text, eff):
            units.append((piece, spk))
        if r.speaker is not None:
            fallback = r.speaker
    if not units:
        return []
    if cps > 25.0:
        rep.warn(lo, f"the text is too long for the free place ({cps:.0f} chars/s)")
    anchors = None
    if asr_words is not None and hi - lo >= 2.0:
        try:
            vis_texts = [_TAG.sub("", t) for t, _s in units]
            joined = " ".join(vis_texts)
            heard = asr_words(lo, hi, joined)
            anchors = match_anchors(joined, heard) if heard else None
            if anchors is not None:
                rep.anchors += len(anchors)
                rep.anchored_runs += 1 if anchors else 0
                if not anchors:
                    rep.warn(lo, "nothing recognized in this place to hold on to: the text is spread evenly over the speech")
        except Exception as e:   # the anchors only improve the placement
            rep.warn(lo, f"recognition of this place failed ({type(e).__name__}), the text is spread evenly")
            anchors = None
    times = place_units([visible_len(t) for t, _s in units], lo, hi, speech, anchors)
    if len(run) > 0 or len(units) > 1:
        rep.split += max(0, len(units) - len(run))
    return [(a, b, t, s) for (a, b), (t, s) in zip(times, units)]


def _postprocess(cues: List[Tuple[float, float, str, Optional[int]]], p: Params, rep: Report,
                 duration: float) -> List[Tuple[float, float, str, Optional[int]]]:
    cues = [c for c in cues if c[2].strip()]
    # 1) merge tiny fragments into the previous cue of the same speaker
    merged: List[List[Any]] = []
    for s, e, t, spk in cues:
        if merged:
            ps, pe, pt, pspk = merged[-1]
            small = visible_len(t) < p.merge_chars and (e - s) < p.min_sec
            fits = visible_len(pt) + 1 + visible_len(t) <= p.max_chars and (e - ps) <= p.max_sec * 1.2
            if small and fits and pspk == spk and s - pe < 0.4 and "<" not in t and "<" not in pt:
                merged[-1][1] = e
                merged[-1][2] = pt + " " + t
                rep.merged += 1
                continue
        merged.append([s, e, t, spk])
    cues = [tuple(m) for m in merged]  # type: ignore[misc]
    # 2) overlaps and minimal duration, order is the order of the file
    res: List[List[Any]] = [list(c) for c in cues]
    for k in range(len(res)):
        s, e = res[k][0], res[k][1]
        if k > 0 and s < res[k - 1][1]:
            prev_s = res[k - 1][0]
            if s - prev_s >= 0.3:
                res[k - 1][1] = s
            else:
                s = res[k - 1][1]
                res[k][0] = s
        if e - s < 0.2:
            res[k][1] = s + 0.2
    for k in range(len(res)):
        s, e = res[k][0], res[k][1]
        nxt = res[k + 1][0] if k + 1 < len(res) else duration
        if e - s < p.min_sec:
            res[k][1] = max(e, min(s + p.min_sec, nxt - 0.02))
    return [(r[0], r[1], r[2], r[3]) for r in res]
