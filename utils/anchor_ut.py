"""
Anchors for placing typed text on the time axis: words that a recognizer (Whisper with word timestamps) found in
the audio and that are also in the typed text.

Even a poor recognition of a bad recording gets some words right. Matching them against the typed text (fuzzy:
the first letters of the words, so that endings and small errors do not matter; order is respected) gives points
where the true time is known; between the points the text is spread over the speech time, as before. Without
anchors the text is spread over the whole window, and when part of the speech has not been typed the error grows
towards the end of the window.
"""
from __future__ import annotations

import difflib
import re
from typing import List, Sequence, Tuple

Word = Tuple[str, float, float]            # (word, start, end)
Anchor = Tuple[int, float]                 # (character position in the typed text, time)

_NON = re.compile(r"[^0-9a-zа-я]+")


def stem(word: str) -> str:
    w = _NON.sub("", word.lower().replace("ё", "е"))
    return w[:5] if len(w) > 5 else w


def split_words(text: str) -> List[Tuple[str, int]]:
    """[(word, character offset)] of a text; tags are expected to be removed already."""
    return [(m.group(0), m.start()) for m in re.finditer(r"\S+", text)]


def match_anchors(text: str, asr: Sequence[Word], min_run: int = 2, min_single_len: int = 6) -> List[Anchor]:
    """
    Anchors (char position, time) between `text` and the recognized words. A match counts when it is a run of
    at least `min_run` consecutive words, or a single word of at least `min_single_len` letters.
    Times are monotonic.
    """
    tw = split_words(text)
    ts = [stem(w) for w, _o in tw]
    asr_s = [stem(w[0]) for w in asr]
    if not tw or not asr:
        return []
    sm = difflib.SequenceMatcher(None, ts, asr_s, autojunk=False)
    anchors: List[Anchor] = []
    for a, b, size in sm.get_matching_blocks():
        if size == 0:
            continue
        words = [ts[a + k] for k in range(size)]
        if size < min_run and (len(words[0]) < min_single_len - 1 or not words[0]):
            continue
        for k in range(size):
            if len(ts[a + k]) < 3:
                continue
            anchors.append((tw[a + k][1], float(asr[b + k][1])))
    # keep monotonic in both axes
    out: List[Anchor] = []
    for pos, t in anchors:
        if out and (pos <= out[-1][0] or t < out[-1][1]):
            continue
        out.append((pos, t))
    return _drop_outliers(out)


def _drop_outliers(an: List[Anchor], max_jump_sec: float = 25.0) -> List[Anchor]:
    """A lone anchor far in time from both neighbours is a false match."""
    if len(an) < 3:
        return an
    keep = [an[0]]
    for i in range(1, len(an) - 1):
        _p, t = an[i]
        if t - keep[-1][1] > max_jump_sec and an[i + 1][1] - t > max_jump_sec:
            continue
        keep.append(an[i])
    keep.append(an[-1])
    return keep
