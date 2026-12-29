"""
Punctuation repair of the captions: where the recognizer lost the punctuation (many cues in a row without a single
comma, point or question mark) a local model puts the marks, and the result is accepted only if the words are exactly
the same as before. The timing, the cue structure and the words never change: only , . ! ? : ; … are inserted.

The model is the same llama.cpp `llama-server` (OpenAI-compatible API) that the glossary check uses.
"""
import json
import logging
import re
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger("ytcms.punct")

_WORD = re.compile(r"[^\W_]+")
_MARKS = re.compile(r"[.,!?…;:]")
_ALLOWED = {",", ".", "?", "!", "…", ":", ";", "!?", "?!"}


def _norm(w: str) -> str:
    return w.lower().replace("ё", "е")


def punct_llm_factory(url: str, model: str = "", timeout: float = 90.0, first_timeout: float = 180.0,
                      max_failures: int = 2) -> Callable[[str], Optional[str]]:
    """A function text -> text with punctuation (None = no answer). After `max_failures` failures in a row it stays off."""
    endpoint = url.rstrip("/") + "/v1/chat/completions"
    state = {"fails": 0, "off": False, "warm": False}

    def run(text: str) -> Optional[str]:
        if state["off"]:
            return None
        n = len(text.split())
        prompt = (
            "Ты расставляешь знаки препинания в расшифровке русской речи, в которой они потеряны. Ставь запятые, точки, "
            "вопросительные и восклицательные знаки, двоеточия там, где они нужны по смыслу и интонации. Строго: не меняй, "
            "не добавляй и не удаляй слова, не меняй их порядок и форму. Можно писать заглавные буквы в начале предложений. "
            "Верни только текст.\n\n"
            "Пример.\nТекст: итак что же такое анизотропия это свойство среды при котором скорость света зависит от "
            "направления вы можете спросить почему так\n"
            "Ответ: Итак, что же такое анизотропия? Это свойство среды, при котором скорость света зависит от направления. "
            "Вы можете спросить: почему так?\n\n"
            f"Текст: {text}\nОтвет:")
        body = {"messages": [{"role": "user", "content": prompt}], "temperature": 0,
                "max_tokens": int(n * 2.5) + 60, "stream": False}
        if model:
            body["model"] = model
        req = urllib.request.Request(endpoint, data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=(first_timeout if not state["warm"] else timeout)) as r:
                data = json.loads(r.read().decode("utf-8", "replace"))
            out = (data["choices"][0]["message"]["content"] or "").strip()
            state["warm"] = True
            state["fails"] = 0
            return out
        except Exception as e:
            state["fails"] += 1
            logger.warning(f"punctuation: model unavailable ({state['fails']}/{max_failures}): {e}")
            if state["fails"] >= max_failures:
                state["off"] = True
                logger.warning("punctuation: switched off for this job")
            return None

    return run


def _marks_after_words(original: Sequence[str], answer: str) -> Optional[List[str]]:
    """The marks that the model put after every word, or None when its words are not the same as the original ones."""
    toks = list(_WORD.finditer(answer))
    if [_norm(m.group(0)) for m in toks] != [_norm(w) for w in original]:
        return None
    marks: List[str] = []
    for i, m in enumerate(toks):
        end = toks[i + 1].start() if i + 1 < len(toks) else len(answer)
        gap = answer[m.end():end]
        if "-" in gap and not _MARKS.search(gap):
            marks.append("")                      # a hyphen inside a word: "какой-то"
            continue
        found = "".join(_MARKS.findall(gap))
        if found in ("...", "…" * 2) or found.startswith("..."):
            found = "…"
        marks.append(found if found in _ALLOWED else (found[:1] if found[:1] in ",.?!…:;" else ""))
    return marks


_END = re.compile(r"[.!?…]")


def _dry(texts: Sequence[str], pattern, min_chars: int) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    i = 0
    n = len(texts)
    while i < n:
        if pattern.search(texts[i]) or not _WORD.search(texts[i]):
            i += 1
            continue
        j = i
        chars = 0
        while j < n and not pattern.search(texts[j]):
            chars += len(texts[j])
            j += 1
        if chars >= min_chars:
            out.append((i, j))
        i = max(j, i + 1)
    return out


def find_runs(texts: Sequence[str], min_chars: int, max_sentence: int = 350) -> List[Tuple[int, int]]:
    """[(first, last+1)] of cue-line runs that look like a lost punctuation: no mark at all in `min_chars` characters,
    or no end of a sentence (. ! ? …) in `max_sentence` characters (commas may be there)."""
    spans = sorted(_dry(texts, _MARKS, min_chars) + _dry(texts, _END, max_sentence))
    merged: List[Tuple[int, int]] = []
    for a, b in spans:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def punct_fix(texts: List[str], times: Sequence[float], llm: Callable[[str], Optional[str]],
              min_chars: int = 150, chunk_words: int = 60, max_calls: int = 400,
              rep: Optional[Dict[str, Any]] = None, max_sentence: int = 350) -> List[str]:
    """Puts the marks into the runs found by `find_runs`. Returns the new texts."""
    info = {"runs": 0, "chunks": 0, "rejected": 0, "marks": 0, "skipped_limit": 0}
    if rep is not None:
        rep["punct"] = info
    res = list(texts)
    calls = 0
    for a, b in find_runs(texts, min_chars, max_sentence):
        info["runs"] += 1
        words: List[Tuple[int, int, int, int, str]] = []        # (line, start, end, next start or -1, word)
        for li in range(a, b):
            ms = list(_WORD.finditer(texts[li]))
            for k, m in enumerate(ms):
                nxt = ms[k + 1].start() if k + 1 < len(ms) else -1
                words.append((li, m.start(), m.end(), nxt, m.group(0)))
        chunks = [words[i:i + chunk_words] for i in range(0, len(words), chunk_words)]
        if len(chunks) > 1 and len(chunks[-1]) < 15:
            chunks[-2] += chunks.pop()
        inserts: Dict[int, List[Tuple[int, str]]] = {}
        for ch in chunks:
            if calls >= max_calls:
                info["skipped_limit"] += 1
                continue
            calls += 1
            info["chunks"] += 1
            ans = llm(" ".join(w[4] for w in ch))
            marks = _marks_after_words([w[4] for w in ch], ans) if ans else None
            if marks is None:
                info["rejected"] += 1
                continue
            if sum(1 for m in marks if m) > 0.5 * len(ch):
                info["rejected"] += 1                  # noise, not punctuation
                continue
            for w, m in zip(ch, marks):
                if not m:
                    continue
                li, _s, e, nxt, _w = w
                if nxt != -1 and texts[li][e:nxt].strip():
                    continue                           # something between the words (a hyphen): not here
                inserts.setdefault(li, []).append((e, m))
                info["marks"] += 1
        for li, ins in inserts.items():
            t = res[li]
            for pos, m in sorted(ins, reverse=True):
                t = t[:pos] + m + t[pos:]
            res[li] = t
    return res
