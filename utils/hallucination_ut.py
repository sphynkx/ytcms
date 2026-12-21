"""
Removal of known Whisper hallucinations from the generated segments.

Whisper was trained on a lot of video subtitles that contain credits and sign-offs. Over silence, music
or noise it happily "transcribes" them: "Субтитры сделал DimaTorzok", "Subtitles by the Amara.org community",
"Thanks for watching", "ترجمة نانسي قنقر" ... The phrases are kept in an editable text file
(config/hallucinations.txt), see the header of that file for the format.

Three independent checks (all can be switched off with YTCMS_HALLUCINATION_FILTER=false):
  1. [credits]  - distinctive credit phrases: the sentence with a match is removed everywhere;
  2. [weak]     - ordinary phrases ("thank you"): removed only for segments that Whisper itself marks as
                  probably not speech (no_speech_prob); a segment without that information is kept;
  3. loops      - the same segment repeated many times in a row (a decoder loop) is collapsed.

Segments are dicts {"start", "end", "text"} and optionally "nsp" (no_speech_prob). Other keys are kept.
"""
import logging
import re
import unicodedata
from typing import Any, Dict, List, Optional, Pattern, Tuple

logger = logging.getLogger("hallucination")

# A sentence longer than this is never removed as a credit: it is real speech that merely mentions a phrase.
_MAX_CREDIT_SENTENCE = 160
# How many repeats of a looping segment are kept
_KEEP_REPEATS = 2

_SENT_SPLIT = re.compile(r"(?<=[.!?…])\s+")
_TRIM = " \t\r\n-–—.,;:!?…«»\"'()[]♪"

# Used when the phrase file is missing: the most notorious ones only.
_BUILTIN_CREDITS = [
    r"dimatorzok",
    r"субтитры\s+(сделал|создавал|делал|подогнал|добавил)\w*",
    r"редактор\s+субтитров",
    r"amara\.org",
    r"(subtitles?|subtitled|captions?|captioned|subs)\s+(by|made\s+by|created\s+by)\b",
    r"electric\s+unicorn",
]
# Always added to the lists of the phrase file (the file may be an old copy): variants that were seen to slip through
# ("Дима Торжок" instead of DimaTorzok, a different verb or word order, a credits line with a name only).
_ALWAYS_CREDITS = [
    r"дима\s*тор[жз]ок",
    r"субтитр\w*\s+(?:\S+\s+){0,3}?(?:сделан|создан|подготовлен|добавлен|переведен|переведён|подогнан|выполнен)\w*",
    r"субтитр\w*\s+(?:сделал|создавал|делал|подогнал|добавил|предоставил|подготовил|перевёл|перевел|редактировал|выполнил)\w*",
    r"^\W*субтитр\w*[\s:]+\S+(?:\s+\S+){0,3}\W*$",
    r"^\W*(?:редактор|корректор)\W+\S+(?:\s+\S+){0,3}\W*$",
    r"(?:transcribed|translated|synced|subtitled)\s+by\b",
    r"перевод\s+и\s+субтитры",
]
_ALWAYS_WEAK = [
    "спасибо за внимание", "до новых встреч", "всем пока", "до свидания", "спасибо", "благодарю за внимание",
    "подписывайтесь на канал", "подписывайтесь на наш канал", "ставьте лайки", "не забудьте подписаться",
    "продолжение следует", "thank you", "thanks for watching", "bye",
]
_BUILTIN_WEAK = [
    "thanks for watching", "thank you for watching", "спасибо за просмотр", "продолжение следует",
]


def normalize_phrase(text: str) -> str:
    """Lower-case, punctuation/symbols -> spaces, single spaces."""
    out = []
    for ch in (text or "").casefold():
        cat = unicodedata.category(ch)
        out.append(" " if cat and cat[0] in ("P", "S", "C", "Z") else ch)
    return " ".join("".join(out).split())


def load_phrase_file(path: str) -> Tuple[List[str], List[str], Optional[str]]:
    """Return (credits, weak, error). On any problem the built-in lists are returned with an error text."""
    credits: List[str] = []
    weak: List[str] = []
    section = None
    try:
        with open(path, "r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                low = line.lower()
                if low == "[credits]":
                    section = "credits"
                    continue
                if low == "[weak]":
                    section = "weak"
                    continue
                if section == "credits":
                    credits.append(line)
                elif section == "weak":
                    weak.append(line)
    except Exception as e:
        return list(_BUILTIN_CREDITS), list(_BUILTIN_WEAK), f"{path}: {e}"
    return credits, weak, None


def _compile(patterns: List[str], flags: int, what: str) -> List[Pattern]:
    out: List[Pattern] = []
    for p in patterns:
        try:
            out.append(re.compile(p, flags))
        except re.error as e:
            logger.warning(f"hallucination {what} pattern skipped ({p!r}): {e}")
    return out


class HallucinationFilter:
    def __init__(self, credits: List[str], weak: List[str], weak_nsp: float = 0.35, max_repeat: int = 6) -> None:
        self.credits = _compile(credits, re.IGNORECASE | re.UNICODE, "credits")
        # weak phrases are matched against normalised text, so normalise the patterns' literal parts too
        self.weak = _compile([f"(?:{p})" for p in weak], re.UNICODE, "weak")
        self.weak_nsp = float(weak_nsp)
        self.max_repeat = int(max_repeat)

    @classmethod
    def from_settings(cls, settings) -> Optional["HallucinationFilter"]:
        if not bool(getattr(settings, "hallucination_filter", True)):
            return None
        credits, weak, err = load_phrase_file(getattr(settings, "hallucination_file", "") or "")
        credits = list(credits) + [c for c in _ALWAYS_CREDITS if c not in credits]
        weak = list(weak) + [w for w in _ALWAYS_WEAK if w not in weak]
        if err:
            logger.warning(f"hallucination phrase file not used, built-in list instead ({err})")
        return cls(
            credits, weak,
            weak_nsp=float(getattr(settings, "hallucination_weak_nsp", 0.35)),
            max_repeat=int(getattr(settings, "hallucination_max_repeat", 6)),
        )

    # -- credits ---------------------------------------------------------
    def _strip_credits(self, text: str) -> Tuple[str, bool]:
        """Remove the sentences that contain a credit phrase. Returns (text, something_was_removed)."""
        if not self.credits or not text:
            return text, False
        kept = []
        changed = False
        for sent in _SENT_SPLIT.split(text.strip()):
            if len(sent) <= _MAX_CREDIT_SENTENCE and any(rx.search(sent) for rx in self.credits):
                changed = True
                continue
            kept.append(sent)
        return (" ".join(kept) if changed else text), changed

    # -- weak phrases ----------------------------------------------------
    def _is_weak_phantom(self, seg: Dict[str, Any]) -> bool:
        nsp = seg.get("nsp")
        if nsp is None or float(nsp) < self.weak_nsp:
            return False
        norm = normalize_phrase(seg.get("text", ""))
        if not norm:
            return False
        return any(rx.fullmatch(norm) for rx in self.weak)

    # -- loops -----------------------------------------------------------
    def _collapse_loops(self, segs: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
        if self.max_repeat <= 0 or len(segs) <= self.max_repeat:
            return segs, 0
        out: List[Dict[str, Any]] = []
        removed = 0
        i = 0
        n = len(segs)
        while i < n:
            key = normalize_phrase(segs[i].get("text", ""))
            j = i + 1
            while j < n and key and normalize_phrase(segs[j].get("text", "")) == key:
                j += 1
            run = j - i
            if key and run > self.max_repeat:
                out.extend(segs[i:i + _KEEP_REPEATS])
                removed += run - _KEEP_REPEATS
            else:
                out.extend(segs[i:j])
            i = j
        return out, removed

    # -- public ----------------------------------------------------------
    def apply(self, segs: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
        """Return (clean segments, number of removed/cut items)."""
        removed = 0
        out: List[Dict[str, Any]] = []
        for s in segs:
            text = (s.get("text") or "")
            clean, changed = self._strip_credits(text)
            if changed:
                removed += 1
                if sum(1 for c in clean if c.isalnum()) < 3:
                    logger.info(f"hallucination (credit) removed: {s.get('start', 0):.1f}s {text[:60]!r}")
                    continue
                logger.info(f"hallucination (credit) cut: {s.get('start', 0):.1f}s {text[:60]!r}")
                s = dict(s)
                s["text"] = clean.strip(" \t")
            # the weak check goes last: it also catches what is left after cutting a credit
            if self._is_weak_phantom(s):
                if not changed:
                    removed += 1
                logger.info(f"hallucination (weak) removed: {s.get('start', 0):.1f}s {s.get('text', '')[:60]!r} nsp={s.get('nsp')}")
                continue
            out.append(s)
        out, loops = self._collapse_loops(out)
        if loops:
            logger.info(f"hallucination: collapsed {loops} looped segments")
        return out, removed + loops
