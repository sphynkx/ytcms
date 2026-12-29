"""
Is a heard word a real Russian word? Optional: needs `pip install pymorphy3 pymorphy3-dicts-ru` (pure Python, ~15 MB, no
torch). Without it every function answers None ("do not know") and nothing changes.

Why: a misheard TERM is usually not a word at all ("ивклидово", "азотропном", "пунктары"), while a RIGHT word that only sounds
like a term is a word ("стоит", "кстати", "подробнее"). Replacing a non-word is safe.
"""
import functools
import re
from typing import Optional

_MORPH = None
_TRIED = False
_CYR = re.compile(r"^[а-яё]{4,}$")


def available() -> bool:
    return _morph() is not None


def _morph():
    global _MORPH, _TRIED
    if not _TRIED:
        _TRIED = True
        try:
            import pymorphy3
            _MORPH = pymorphy3.MorphAnalyzer()
        except Exception:
            _MORPH = None
    return _MORPH


@functools.lru_cache(maxsize=50000)
def is_known(word: str) -> Optional[bool]:
    """True / False for a Russian word (4+ letters); None when it cannot be told (other alphabet, no dictionary)."""
    w = word.lower()
    if not _CYR.match(w):
        return None
    m = _morph()
    if m is None:
        return None
    try:
        return bool(m.word_is_known(w))
    except Exception:
        return None
