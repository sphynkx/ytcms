"""
Glossary correction of captions: terms that a recognizer replaced by similar-sounding common words
("ассирбанипала" -> "Ашшурбанипала").

The glossary is a directory of text files (`ytglossary/<topic>.txt`), one term per line:

    Ашшурбанипал
    Гёбекли-Тепе!            <- "!" at the end: the term does not decline, it is written exactly as is
    клинописная табличка     <- several words are fine
    Афина  # богиня          <- a note after " #" is ignored
    # comment

Terms are written in the base form (nominative, singular). No morphology engine is needed: endings are cut off by a
short list of Russian endings, the stems are compared "by ear" (voiced/unvoiced consonants, unstressed vowels and
so on are made equal) and the ending that was HEARD is put back on the stem of the term.

Which topics are in use is found from the text itself: exact hits of the terms of a file in the text (and in the title
of the video) mean that the topic is the right one; the terms of such files are matched with a softer threshold.

An optional check by a local language model (llama.cpp `llama-server`, OpenAI-compatible endpoint) can veto the
doubtful replacements. Without it (or when it is unreachable) the replacements are decided by the score alone.

Pure text work: no audio, no network (except the optional model check), milliseconds for thousands of terms.
"""
from __future__ import annotations

import difflib
import json
import logging
import os
import math
import re
import urllib.request
from collections import Counter, defaultdict
from utils.dict_ut import is_known
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger("ytcms.glossary")

_WORD = re.compile(r"[^\W_]+")
_GAP_OK = re.compile(r"^[\s\-\u2010-\u2015]+$")
_TAG = re.compile(r"(<[^>]*>)")
_TIMING = re.compile(r"(\d+:)?(\d+):(\d+)[.,](\d+)\s*-->")

# endings of Russian nouns/adjectives, longest first
_ENDINGS = sorted("""ами ями ого его ому ему ыми ими ием иями иям иях ией ах ях ов ев ей ом ем ою ею ам ям ую юю ая яя ое ее ые ие ий ый ой ых их ым им ия ии ию
у ю а я ы и е о ь й""".split(), key=len, reverse=True)

_PHON = str.maketrans({
    "б": "п", "в": "ф", "г": "к", "д": "т", "ж": "ш", "з": "с", "щ": "ш",
    "о": "а", "я": "а", "ы": "и", "э": "е", "ю": "у", "й": "и", "ь": "", "ъ": "", "ё": "е",
})


def _norm(w: str) -> str:
    return w.lower().replace("ё", "е")


def split_ending(word: str) -> Tuple[str, str]:
    """(stem, ending) of a word by the list of endings; Latin words and short stems are left whole."""
    w = word
    lw = _norm(w)
    if not re.search(r"[а-я]", lw):
        return w, ""
    for e in _ENDINGS:
        if lw.endswith(e) and len(lw) - len(e) >= 3:
            return w[: len(w) - len(e)], w[len(w) - len(e):]
    return w, ""


def stem_of(word: str) -> str:
    return _norm(split_ending(word)[0])


def phon(s: str) -> str:
    """The stem "as heard": equal sounds get equal letters, doubled letters are collapsed."""
    t = _norm(s).translate(_PHON)
    return re.sub(r"(.)\1+", r"\1", t)


def same_word(heard: str, term_token: str) -> bool:
    """The heard word is just another form (or a derivative) of the term word: leave it as it is."""
    a, b = stem_of(heard), stem_of(term_token)          # spelling, not sound: "Кёбекли" is NOT the word "Гёбекли"
    if min(len(a), len(b)) < 5:
        if a == b:
            return True
        lo, hi = (a, b) if len(a) <= len(b) else (b, a)
        # a short stem and the same stem with one or two letters more: "стад" - "стади", "крит" - "крити"
        return len(lo) >= 4 and hi.startswith(lo) and len(hi) - len(lo) <= 2
    short, long_ = (a, b) if len(a) <= len(b) else (b, a)
    forms = [long_]
    if len(long_) > 3 and long_[-2] in "еоё":
        forms.append(long_[:-2] + long_[-1])              # a fleeting vowel: "табличек" -> "табличк"
    # only an ending (maybe an irregular one) differs, not a letter inside the word
    return any(f.startswith(short) and len(f) - len(short) <= 3 for f in forms)


def _grams(s: str) -> set:
    return {s[i:i + 2] for i in range(len(s) - 1)} or {s}


# ----------------------------------------------------------------------------------------------------------------------
# glossary
# ----------------------------------------------------------------------------------------------------------------------
class Term:
    __slots__ = ("text", "tokens", "seps", "stems", "key", "fixed", "topic", "n", "keep", "aliases")

    def __init__(self, text: str, topic: str, fixed: bool, keep: bool = False, aliases: Optional[List[str]] = None):
        self.text = text
        self.topic = topic
        self.fixed = fixed
        self.keep = keep                          # "word ~": only protected (never put in place of another word)
        self.aliases = [a for a in (aliases or []) if a]   # "Term = heard as, heard as": mishearings known for sure
        toks = list(_WORD.finditer(text))
        self.tokens = [m.group(0) for m in toks]
        self.seps = [text[toks[i].end():toks[i + 1].start()] for i in range(len(toks) - 1)]
        self.stems = [stem_of(t) for t in self.tokens]
        self.key = "".join(phon(s) for s in self.stems)
        self.n = len(self.tokens)


class Glossary:
    def __init__(self, terms: List[Term], topics: List[str]):
        self.terms = terms
        self.topics = topics
        self.exact: Dict[Tuple[str, ...], List[Term]] = defaultdict(list)
        self.by_n: Dict[int, Dict[str, List[int]]] = defaultdict(lambda: defaultdict(list))
        self.alias: Dict[Tuple[str, ...], List[Term]] = defaultdict(list)
        self.subst: List[Tuple[str, str]] = []            # "_replace.map": (part of a word, its replacement)
        self.topic_subst: Dict[str, List[Tuple[str, str]]] = {}   # "a => b" lines of a topic file: used while the topic leads
        for i, t in enumerate(terms):
            self.exact[tuple(t.stems)].append(t)
            for a in t.aliases:
                st = tuple(stem_of(w) for w in _WORD.findall(a))
                if st and len("".join(phon(x) for x in st)) >= 4:
                    self.alias[st].append(t)
            if t.keep:
                continue                          # protected only: it does not attract other words
            for g in _grams(t.key):
                self.by_n[t.n][g].append(i)

    def candidates(self, n: int, key: str) -> List[Term]:
        idx = self.by_n.get(n)
        if not idx or len(key) < 4:
            return []
        grams = _grams(key)
        hits: Counter = Counter()
        for g in grams:
            for i in idx.get(g, ()):
                hits[i] += 1
        need = max(2, int(0.4 * len(grams)))
        out = []
        for i, c in hits.items():
            if c >= need and abs(len(self.terms[i].key) - len(key)) <= max(2, int(0.25 * len(key))):
                out.append(self.terms[i])
        return out


_CACHE: Dict[str, Tuple[Tuple, Glossary]] = {}


def _term_key(line: str) -> str:
    term = re.split(r"\s#", line.strip(), maxsplit=1)[0]
    term = re.split(r"\s*=\s*", term, maxsplit=1)[0].rstrip("!~ ").strip()
    return _norm(term)


def tidy_text(text: str) -> Tuple[str, List[str]]:
    """
    A glossary file in the order it is stored in: comment lines ("# ...") and empty lines first (in their order), then
    the terms sorted alphabetically; duplicates (the same term in any letter case) are removed, the first one is kept.
    Returns (new text, removed duplicates).
    """
    head: List[str] = []
    terms: List[str] = []
    seen = set()
    dups: List[str] = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            head.append(line.rstrip())
            continue
        k = _term_key(s)
        if k in seen:
            dups.append(s)
            continue
        seen.add(k)
        terms.append(s)
    terms.sort(key=_term_key)
    while head and not head[-1]:
        head.pop()
    out = head + ([""] if head and terms else []) + terms
    return "\n".join(out) + "\n", dups


def tidy_dir(path: str, settle_sec: float = 10.0) -> List[str]:
    """
    Puts the files of the directory in order (see tidy_text). A file that was changed less than `settle_sec` ago
    is left for the next time (somebody may be editing it). Returns the names of the rewritten files. Never raises.
    """
    import time
    done: List[str] = []
    try:
        names = sorted(n for n in os.listdir(path) if n.lower().endswith(".txt") and not n.startswith("."))
    except OSError:
        return done
    for n in names:
        fn = os.path.join(path, n)
        try:
            if time.time() - os.path.getmtime(fn) < settle_sec:
                continue
            with open(fn, "r", encoding="utf-8-sig", errors="replace") as f:
                old = f.read()
            new, _dups = tidy_text(old)
            if new == old:
                continue
            tmp = fn + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(new)
            os.replace(tmp, fn)
            done.append(n)
        except OSError as e:
            logger.warning(f"glossary: {n} not sorted: {e}")
    return done


SUBST_FILE = "_replace.map"


def parse_rule(a: str, b: str) -> Optional[Tuple[str, str]]:
    """
    A rule "a => b": a part of a word ("евклид => эвклид") or a phrase of several words / with a hyphen
    ("с кастилии => скастили", "ангуры-ватт => ангкор-ватх"). At least 3 letters on the left. None = not a rule.
    """
    a = re.sub(r"\s+", " ", a.strip())
    b = re.sub(r"\s+", " ", b.strip())
    whole = a.endswith("$")                    # "кабреро$": the whole word only, not the beginning of "Кабрерой"
    if whole:
        a = a[:-1].rstrip()
    ok = lambda x: all(_WORD.fullmatch(w) for w in re.split(r"[ \-]+", x) if w)
    if len(_WORD.findall(a)) == 0 or len("".join(_WORD.findall(a))) < 3 or a.lower() == b.lower():
        return None
    if not ok(a) or (b and not ok(b)) or a[:1] in " -" or a[-1:] in " -":
        return None
    return a.lower() + ("$" if whole else ""), b      # the right part as it is written: "камни Ики"


def load_subst(path: str) -> List[Tuple[str, str]]:
    """Rules of "_replace.map": a line "евклид => эвклид" (a part of a word, in any letter case), "#" starts a comment."""
    rules: List[Tuple[str, str]] = []
    try:
        with open(os.path.join(path, SUBST_FILE), "r", encoding="utf-8-sig", errors="replace") as f:
            lines = f.read().splitlines()
    except OSError:
        return rules
    for line in lines:
        line = re.split(r"\s#", line.strip(), maxsplit=1)[0].strip()
        if not line or line.startswith("#") or "=>" not in line:
            continue
        a, b = line.split("=>", 1)
        r = parse_rule(a, b)
        if r:
            rules.append(r)
    return rules


def _case_like(x: str, b: str) -> str:
    if len(x) > 1 and x.isupper():
        return b.upper()
    return b[:1].upper() + b[1:] if x[:1].isupper() else b


def apply_subst(text: str, rules: Sequence[Tuple[str, str]]) -> Tuple[str, List[Tuple[str, str]]]:
    """
    The parts of words (and the phrases) replaced by the rules, the letter case is kept ("Евклида" -> "Эвклида").
    A phrase is looked for from the beginning of a word, whatever the spaces between the words are.
    """
    if not rules:
        return text, []
    done: List[Tuple[str, str]] = []
    single = [r for r in rules if " " not in r[0] and "-" not in r[0]]
    phrases = [r for r in rules if r not in single]

    def one(m):
        w = m.group(0)
        new = w
        for a, b in single:
            pat = r"\A" + re.escape(a[:-1]) + r"\Z" if a.endswith("$") else re.escape(a)   # "$": the whole word
            new = re.sub(pat, lambda mm, b=b: _case_like(mm.group(0), b), new, flags=re.IGNORECASE)
        if new != w:
            done.append((w, new))
        return new

    if single:
        text = _WORD.sub(one, text)
    for a, b in phrases:
        end = a.endswith("$")
        a = a[:-1] if end else a
        pat = r"(?<![^\W_])" + r"[\s]+".join(r"\s*-\s*".join(re.escape(x) for x in part.split("-")) for part in a.split(" "))
        if end:
            pat += r"(?![^\W_])"

        def rep(mm, b=b):
            new = _case_like(mm.group(0), b)
            done.append((mm.group(0), new))
            return new
        text = re.sub(pat, rep, text, flags=re.IGNORECASE)
    return text, done


def load_glossary(path: str, autosort: bool = False) -> Glossary:
    """
    All `*.txt` files of the directory (hidden files are skipped). Cached until a file changes.
    autosort: when a file has changed, the files are put in order first (sorted, without duplicates, see tidy_text).
    """
    names: List[str] = []
    try:
        names = sorted(n for n in os.listdir(path) if n.lower().endswith(".txt") and not n.startswith("."))
    except OSError:
        return Glossary([], [])
    def _sig():
        sg = [(n, os.path.getmtime(os.path.join(path, n)), os.path.getsize(os.path.join(path, n))) for n in names]
        try:
            sg.append((SUBST_FILE, os.path.getmtime(os.path.join(path, SUBST_FILE)), os.path.getsize(os.path.join(path, SUBST_FILE))))
        except OSError:
            pass
        return tuple(sg)
    sig = _sig()
    hit = _CACHE.get(path)
    if hit and hit[0] == sig:
        return hit[1]
    if autosort and tidy_dir(path):
        sig = _sig()
    terms: List[Term] = []
    topics: List[str] = []
    topic_subst: Dict[str, List[Tuple[str, str]]] = {}
    for n in names:
        topic = n[:-4]
        topics.append(topic)
        try:
            with open(os.path.join(path, n), "r", encoding="utf-8-sig", errors="replace") as f:
                lines = f.read().splitlines()
        except OSError:
            continue
        seen = set()
        for line in lines:
            s = re.split(r"\s#", line.strip(), maxsplit=1)[0].strip()     # "Афина  # богиня": a note after " #"
            if not s or s.startswith("#"):
                continue
            if "=>" in s:                           # "пасхе => пасхи": a replacement used while this topic leads
                a_, b_ = s.split("=>", 1)
                r_ = parse_rule(a_, b_)
                if r_:
                    topic_subst.setdefault(topic, []).append(r_)
                continue
            aliases: List[str] = []
            m = re.match(r"^(.*?)\s*=\s*(.*)$", s)
            if m:                                   # "Финслер  = Финцлер, Финстер": mishearings of this term
                s = m.group(1).strip()
                aliases = [a.strip() for a in m.group(2).split(",")]
            fixed = keep = False
            while s and s[-1] in "!~":
                fixed = fixed or s[-1] == "!"
                keep = keep or s[-1] == "~"
                s = s[:-1].rstrip()
            if not s:
                continue
            t = Term(s, topic, fixed, keep, aliases)
            if not t.tokens or len(t.key) < 4 or s.lower() in seen:
                continue                      # too short to be told from ordinary words
            seen.add(s.lower())
            terms.append(t)
    g = Glossary(terms, topics)
    g.subst = load_subst(path)
    g.topic_subst = topic_subst
    _CACHE[path] = (sig, g)
    return g


# ----------------------------------------------------------------------------------------------------------------------
# matching
# ----------------------------------------------------------------------------------------------------------------------
def _scored(g: Glossary, n: int, key: str, memo: Dict[Tuple[int, str], List[Tuple[float, Term]]]) -> List[Tuple[float, Term]]:
    """(score, term) of the terms that sound like `key`; the same heard word is computed once per text."""
    hit = memo.get((n, key))
    if hit is not None:
        return hit
    res: List[Tuple[float, Term]] = []
    for term in g.candidates(n, key):
        sm = difflib.SequenceMatcher(None, key, term.key)
        if sm.real_quick_ratio() < 0.7 or sm.quick_ratio() < 0.7:
            continue
        sc = sm.ratio()
        if sc >= 0.7:
            res.append((sc, term))
    memo[(n, key)] = res
    return res


def _tokens(seg: str) -> List[Tuple[int, int, str]]:
    return [(m.start(), m.end(), m.group(0)) for m in _WORD.finditer(seg)]


def _windows(seg: str, toks: List[Tuple[int, int, str]], max_k: int = 3):
    """(first token index, k) of windows of adjacent words (only spaces / hyphens between them)."""
    for i in range(len(toks)):
        yield i, 1
        for k in range(2, max_k + 1):
            if i + k > len(toks):
                break
            if not all(_GAP_OK.match(seg[toks[j][1]:toks[j + 1][0]]) for j in range(i, i + k - 1)):
                break
            yield i, k


def _heard_key(words: Sequence[str], whole: bool) -> str:
    """Key of the heard words. `whole`: every word is cut to its stem (n words against n words); otherwise only the
    last word (several heard words against one term: the recognizer split a word)."""
    parts = []
    for j, w in enumerate(words):
        if whole or j == len(words) - 1:
            parts.append(phon(stem_of(w)))
        else:
            parts.append(phon(w))
    return "".join(parts)


_NOUN_M = {"", "а", "у", "ом", "е", "ем", "ы", "ов", "ам", "ами", "ах", "ев", "ём"}
_NOUN_A = {"", "ы", "и", "е", "у", "ой", "ою", "ам", "ами", "ах"}
_NOUN_YA = {"", "и", "е", "ю", "ей", "ёй", "ям", "ями", "ях", "я"}
_NOUN_SOFT = {"", "и", "ью", "ей", "ям", "ями", "ях", "я", "ю", "е", "ем", "ём", "ев"}
_NOUN_Y = {"", "я", "ю", "ем", "и", "е", "ев", "ям", "ями", "ях", "ей", "й"}
_POSSESSIVE = {"ов", "ев", "ова", "ева", "ово", "ево", "ову", "еву", "овой", "евой", "овом", "евом",
               "овы", "евы", "овых", "евых", "овым", "евым", "овыми", "евыми"}
_NOUN_IE = {"ие", "ия", "ию", "ии", "ием", "иям", "иями", "иях", "ий", "ией"}
_NOUN_YA = _NOUN_YA | {"ия", "ии", "ию", "ием", "ией", "иям", "иями", "иях"}
# adjectives: a hard stem ("-ый", "-ой") takes only hard endings, "-ий" any
_ADJ_HARD = {"ый", "ой", "ого", "ому", "ым", "ом", "ая", "ую", "ою", "ое", "ые", "ых", "ыми"}
_ADJ = {"ий", "ый", "ой", "ого", "его", "ому", "ему", "им", "ым", "ом", "ем", "ая", "яя", "ей", "ую", "юю",
        "ое", "ее", "ие", "ые", "их", "ых", "ими", "ыми"}


def ending_ok(base: str, heard_ending: str) -> bool:
    """May the heard ending stand after the stem of this term word? ("Платон" + "и" is not a Russian word,
    "вырожденный" + "ие" neither.) Unknown kinds of words (Latin, indeclinable-looking) are not restricted."""
    b = _norm(base)
    e = _norm(heard_ending)
    if not re.search(r"[а-я]", b):
        return True
    if b.endswith(("ый", "ой")):
        return e in _ADJ_HARD
    if b.endswith("ий"):
        return e in _ADJ or e in _NOUN_Y
    if b.endswith("ие"):
        return e in _ADJ or e in _NOUN_IE or e == ""
    if b.endswith(("ая", "яя", "ое", "ее", "ые")):
        return e in _ADJ or e == ""
    if b.endswith("а"):
        return e in _NOUN_A
    if b.endswith("я"):
        return e in _NOUN_YA
    if b.endswith("ь"):
        return e in _NOUN_SOFT
    if b.endswith("й"):
        return e in _NOUN_Y
    if b[-1] in "оеиыуюэ":
        return True
    if e == "и" and b[-1] in "гкхжшчщц":
        return True                                   # "пеласг" -> "пеласги", "грек" -> "греки"
    return e in _NOUN_M


def _rebuild(words: Sequence[str], term: Term) -> Optional[str]:
    """The term written with the endings that were heard; None when a heard ending does not suit the term word."""
    if term.fixed:
        new = term.text
    elif len(words) == term.n:
        pieces = []
        for h, t in zip(words, term.tokens):
            if same_word(h, t):
                pieces.append(h)                 # this word is right already (maybe another form)
                continue
            _hs, he = split_ending(h)
            if not ending_ok(t, he):
                return None
            ts = split_ending(t)[0]
            pieces.append(ts + he)
        new = pieces[0]
        for sep, p in zip(term.seps, pieces[1:]):
            new += sep + p
    else:                                     # several heard words -> one term word
        _hs, he = split_ending(words[-1])
        if not ending_ok(term.tokens[0], he):
            return None
        new = split_ending(term.tokens[0])[0] + he
    first = words[0]
    if first[:1].isupper() and new[:1].islower():
        new = new[:1].upper() + new[1:]
    if len(first) > 1 and first.isupper():
        new = new.upper()
    return new


class Params:
    def __init__(self, score_active: float = 0.80, score_other: float = 0.95, llm_sure: float = 0.93,
                 llm_max_calls: int = 300, max_report: int = 300, fix_case: bool = True, fix_spaces: bool = True,
                 fix_sentences: bool = True, fix_ellipsis: bool = True,
                 topic_min_hits: int = 3, topic_rel: float = 0.4, punct_llm: Optional[Callable[[str], Optional[str]]] = None,
                 punct_min_chars: int = 150, punct_chunk_words: int = 60, punct_max_calls: int = 400,
                 punct_max_sentence: int = 350, use_dict: bool = False, dict_score: float = 0.84,
                 real_score: float = 0.95, lead_ratio: float = 2.0):
        self.lead_ratio = lead_ratio              # the leading topic: at least so many times more hits than any other topic in use (0 = no leader)
        self.real_score = real_score              # a heard word that is a real Russian word: replaced only above this score and with the model
        self.punct_max_sentence = punct_max_sentence
        self.use_dict = use_dict                  # a heard word that is no Russian word is replaced without the model
        self.dict_score = dict_score
        self.punct_llm = punct_llm                # puts the lost punctuation (utils/punct_ut.py), None = off
        self.punct_min_chars = punct_min_chars
        self.punct_chunk_words = punct_chunk_words
        self.punct_max_calls = punct_max_calls
        self.topic_min_hits = topic_min_hits      # a topic is in use with at least so many distinct terms found in the text
        self.topic_rel = topic_rel                # ... and not less than this share of the hits of the leading topic
        self.fix_sentences = fix_sentences        # a capital letter after . ! ? (and ...)
        self.fix_ellipsis = fix_ellipsis          # an ellipsis counts as the end of a sentence too
        self.fix_case = fix_case                  # a term written in lower case is capitalized as in the glossary
        self.fix_spaces = fix_spaces              # "какой -то" -> "какой-то"
        self.score_active = score_active
        self.score_other = score_other
        self.llm_sure = llm_sure
        self.llm_max_calls = llm_max_calls
        self.max_report = max_report


def llm_check_factory(url: str, model: str = "", timeout: float = 20.0, first_timeout: float = 120.0,
                      max_failures: int = 2) -> Callable[[str, str, str], Optional[bool]]:
    """
    Check by a local model (llama.cpp `llama-server`: POST <url>/v1/chat/completions). Returns a function
    (before, after, term) -> True / False / None (None = no answer, the score decides).

    A llama-server started with --sleep-idle-seconds has unloaded the model: the first request loads it (tens of
    seconds), so the first request gets `first_timeout`. After `max_failures` failures in a row the check is switched
    off for the rest of the job (the model is not there: do not wait for a timeout at every replacement).
    """
    endpoint = url.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint += "/v1/chat/completions"
    state = {"fails": 0, "warm": False, "off": False}

    def check(before: str, after: str, term: str) -> Optional[bool]:
        if state["off"]:
            return None
        prompt = (
            "Ты проверяешь автоматическую расшифровку речи. Программа распознавания иногда пишет вместо редкого слова "
            "(имя, термин, название) похожее по звучанию обычное слово. Тебе дана фраза ДО исправления и ПОСЛЕ: в ней "
            "слово заменено на термин из словаря. Ответь одним словом: «да», если термин здесь по смыслу уместен "
            "(вероятно, говорящий имел в виду именно его), или «нет», если исходное слово было верным и замена "
            "портит фразу.\n\n"
            "Пример 1.\nДО: Царь ассирбанипала собрал библиотеку.\nПОСЛЕ: Царь Ашшурбанипала собрал библиотеку.\n"
            "Термин: Ашшурбанипал\nОтвет: да\n\n"
            "Пример 2.\nДО: Мы купили хлеб на рынке в субботу.\nПОСЛЕ: Мы купили хлеб на хронометре в субботу.\n"
            "Термин: хронометр\nОтвет: нет\n\n"
            "Пример 3.\nДО: В музее хранится антикитерский механизм.\nПОСЛЕ: В музее хранится Антикитерский механизм.\n"
            "Термин: Антикитерский механизм\nОтвет: да\n\n"
            f"Теперь твоя очередь.\nДО: {before}\nПОСЛЕ: {after}\nТермин: {term}\nОтвет:")
        body = {"messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": 6, "stream": False}
        if model:
            body["model"] = model
        req = urllib.request.Request(endpoint, data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=(first_timeout if (not state["warm"] and state["fails"] == 0) else timeout)) as r:
                data = json.loads(r.read().decode("utf-8", "replace"))
            ans = (data["choices"][0]["message"]["content"] or "").strip().lower().lstrip("«\"' ")
            state["warm"] = True
            state["fails"] = 0
        except Exception as e:
            state["fails"] += 1
            logger.warning(f"glossary: model check unavailable ({state['fails']}/{max_failures}): {e}")
            if state["fails"] >= max_failures:
                state["off"] = True
                logger.warning("glossary: model check switched off for this job, the score decides")
            return None
        if ans.startswith(("да", "yes")):
            return True
        if ans.startswith(("нет", "no")):
            return False
        return None

    return check


def _topic_hits(g: Glossary, text: str) -> Counter:
    """Exact hits (by stems) of the terms of every topic in a text: distinct terms per topic."""
    found: Dict[str, set] = defaultdict(set)
    toks = [stem_of(w) for _a, _b, w in _tokens(text)]
    maxn = max((t.n for t in g.terms), default=1)
    for i in range(len(toks)):
        for n in range(1, min(maxn, 4) + 1):
            if i + n > len(toks):
                break
            for t in g.exact.get(tuple(toks[i:i + n]), ()):
                if len(t.key) >= 5 and not t.keep:
                    found[t.topic].add(t.text.lower())
    return Counter({k: len(v) for k, v in found.items()})


_ALNUM = "0-9A-Za-zА-Яа-яЁё"
_SPACE_HYPHEN = re.compile(r"(\S*[" + _ALNUM + r"]) -([" + _ALNUM + r"]\S*)")


def fix_hyphen_spaces(text: str) -> Tuple[str, List[Tuple[str, str]]]:
    """The recognizer often writes "какой -то", "более -менее", "10 -20%": the space before the hyphen is removed.
    A dash of a dialogue ("- Да") and a spaced dash between words are not touched."""
    done: List[Tuple[str, str]] = []
    for _ in range(3):
        def sub(m):
            new = m.group(1) + "-" + m.group(2)
            done.append((m.group(0), new))
            return new
        new_text = _SPACE_HYPHEN.sub(sub, text)
        if new_text == text:
            break
        text = new_text
    return text, done


_FLEET = "еоё"


def _exact_terms(g: "Glossary", words: Sequence[str]) -> List["Term"]:
    """Terms the words are exactly (by stems); a single word may also be the term with a fleeting vowel."""
    stems = tuple(stem_of(w) for w in words)
    found = list(g.exact.get(stems, ()))
    if not found and len(words) == 1 and len(stems[0]) >= 4:
        st = stems[0]
        for v in _FLEET:
            found += [t for t in g.exact.get((st[:-1] + v + st[-1],), ()) if t.n == 1]
    return found


def _alias_text(words: Sequence[str], term: "Term") -> Optional[str]:
    """The term written for a mishearing that the glossary names: the heard ending is kept when the words match one to one."""
    if term.fixed:
        new = term.text
    elif len(words) > term.n:                      # "ромба декайдера" for "ромбододекаэдр": the last heard ending is kept
        he = split_ending(words[-1])[1]
        last = term.tokens[-1]
        new = term.text
        if he and ending_ok(last, he):
            new = term.text[:len(term.text) - len(last)] + split_ending(last)[0] + he
    elif len(words) != term.n:
        new = term.text
    else:
        pieces = []
        for h, t in zip(words, term.tokens):
            _hs, he = split_ending(h)
            pieces.append(split_ending(t)[0] + he if (he and ending_ok(t, he)) else t)   # no suitable ending: as written
        new = pieces[0]
        for sep, piece in zip(term.seps, pieces[1:]):
            new += sep + piece
    first = words[0]
    if first[:1].isupper() and new[:1].islower():
        new = new[:1].upper() + new[1:]
    return new


def _case_fix(words: Sequence[str], term: "Term") -> Optional[str]:
    """The words of a term written in lower case where the glossary writes a capital: "в атлантиде" -> "в Атлантиде"."""
    if term.n != len(words):
        return None
    out = []
    changed = False
    for h, t in zip(words, term.tokens):
        if t[:1].isupper() and h[:1].islower():
            h = h[:1].upper() + h[1:]
            changed = True
        out.append(h)
    if not changed:
        return None
    new = out[0]
    for sep, piece in zip(term.seps, out[1:]):
        new += sep + piece
    return new


_ABBR = {"т", "д", "п", "е", "г", "гг", "в", "вв", "др", "пр", "руб", "тыс", "млн", "млрд", "см", "стр", "рис", "напр",
         "им", "ул", "оз", "св", "проф", "акад", "доц", "ср", "см", "ок", "коп", "мин", "сек", "ч", "кв", "куб", "пос",
         "обл", "р", "нач", "гл", "табл", "прим", "англ", "лат", "греч", "букв", "т.е", "т.д", "т.п", "и.о", "н.э"}
_Q_CLOSE = "\"'»”)\\]"
_Q_OPEN = "\"'«“("
_SENT_INNER = re.compile(r"(\S*?)([.!?…]+)([" + _Q_CLOSE + r"]*)(\s+)([" + _Q_OPEN + r"\-–—]*)([а-яё])")
_SENT_END = re.compile(r"(\S*?)([.!?…]+)[" + _Q_CLOSE + r"]*\s*$")
_SENT_START = re.compile(r"^([\s" + _Q_OPEN + r"\-–—]*)([а-яё])")


def _ends_sentence(before: str, mark: str, ellipsis_ok: bool) -> bool:
    """Is this really the end of a sentence (not an abbreviation, an initial or a pause "...")?"""
    if "!" in mark or "?" in mark:
        return True                                   # ! ? !? are clear
    if "…" in mark:
        return False                                  # the single character U+2026: a pause inside a sentence
    if len(mark) > 1:
        return ellipsis_ok                            # ".." and "...": the end of a sentence
    w = before.lower().strip("«“(\"'")
    if "." in w or len(w) <= 1 or w in _ABBR:
        return False                                  # "т.д.", "г.", "А. С. Пушкин"
    return True


def fix_sentence_case(text: str, prev_ended: bool, ellipsis_ok: bool = True) -> Tuple[str, int, bool]:
    """A word after the end of a sentence starts with a capital letter. `prev_ended`: the text before this one
    (the previous cue) ended a sentence. Returns (text, number of fixes, does this text end a sentence)."""
    n = 0
    if prev_ended:
        m = _SENT_START.match(text)
        if m:
            text = text[:m.start(2)] + m.group(2).upper() + text[m.end(2):]
            n += 1

    def sub(m):
        nonlocal n
        if not _ends_sentence(m.group(1), m.group(2), ellipsis_ok):
            return m.group(0)
        n += 1
        return m.group(0)[:-1] + m.group(6).upper()

    text = _SENT_INNER.sub(sub, text)
    m = _SENT_END.search(text.rstrip())
    ended = bool(m) and _ends_sentence(m.group(1), m.group(2), ellipsis_ok)
    return text, n, ended


def _finish(texts: List[str], segs: Sequence[Tuple[str, float]], rep: Dict[str, Any], p: "Params") -> List[str]:
    """Lost punctuation, spaces before a hyphen and capitals after the end of a sentence, after the replacements."""
    if p.punct_llm is not None:
        try:
            from utils.punct_ut import punct_fix
            texts = punct_fix(list(texts), [t for _s, t in segs], p.punct_llm, p.punct_min_chars, p.punct_chunk_words,
                              p.punct_max_calls, rep, p.punct_max_sentence)
        except Exception as e:                    # the punctuation must never cost the correction
            logger.warning(f"glossary: punctuation repair failed: {e}")
    res = []
    prev_ended = False
    for text, (_s, t0) in zip(texts, segs):
        if p.fix_spaces:
            text, done = fix_hyphen_spaces(text)
            for old, new in done:
                rep["space_fixes"] += 1
                if len(rep["changes"]) < p.max_report:
                    rep["changes"].append({"t": round(float(t0), 2), "from": old, "to": new, "term": "", "topic": "",
                                           "score": 1.0, "kind": "space", "model": None})
        if p.fix_sentences:
            text, n, prev_ended = fix_sentence_case(text, prev_ended, p.fix_ellipsis)
            rep["sentence_fixes"] += n
        res.append(text)
    return res


def correct_text_segments(segs: Sequence[Tuple[str, float]], g: Glossary, title: str = "",
                          params: Optional[Params] = None,
                          llm: Optional[Callable[[str, str, str], Optional[bool]]] = None
                          ) -> Tuple[List[str], Dict[str, Any]]:
    """
    segs: [(text of one cue line without tags, start time)]. Returns the corrected texts and the report.
    """
    p = params or Params()
    rep: Dict[str, Any] = {"terms": len(g.terms), "topics": list(g.topics), "active_topics": [],
                           "changes_total": 0, "rejected_by_model": 0, "model_used": bool(llm), "changes": [], "rejected": [],
                           "case_fixes": 0, "space_fixes": 0, "sentence_fixes": 0}
    rep["subst_fixes"] = 0
    if getattr(g, "subst", None):                      # "_replace.map": parts of words replaced everywhere, first
        segs2 = []
        for s_, t_ in segs:
            ns, done = apply_subst(s_, g.subst)
            for o_, n_ in done:
                rep["subst_fixes"] += 1
                if len(rep["changes"]) < p.max_report:
                    rep["changes"].append({"t": round(float(t_), 2), "from": o_, "to": n_, "term": "_replace.map",
                                           "topic": "_replace", "score": 1.0, "kind": "subst", "model": None})
            segs2.append((ns, t_))
        segs = segs2
    texts = [s for s, _t in segs]
    if not g.terms:
        return _finish(list(texts), segs, rep, p), rep

    # which topics are in use: exact hits in the text and in the title
    hits = _topic_hits(g, "\n".join(texts))
    title_hits = _topic_hits(g, title) if title else Counter()
    best = max(hits.values(), default=0)
    need = max(p.topic_min_hits, int(math.ceil(p.topic_rel * best)))
    active = {t for t, c in hits.items() if c >= need} | {t for t, c in title_hits.items() if c >= 1}
    rep["topic_hits"] = {t: c for t, c in hits.most_common(12)}
    active |= {t for t in g.topics if t.startswith("_")}          # the inbox of the service: always in use
    rep["active_topics"] = sorted(active)

    # the leading topic: far ahead of the others. Its entries win a conflict with the other topics, and its own
    # "a => b" lines (replacements of this topic only) are applied
    lead: Optional[str] = None
    if p.lead_ratio and p.lead_ratio > 0:
        score = sorted(((hits.get(t, 0) + title_hits.get(t, 0), t) for t in active if not t.startswith("_")), reverse=True)
        if score and score[0][0] >= p.topic_min_hits and (len(score) == 1 or score[0][0] >= p.lead_ratio * score[1][0]):
            lead = score[0][1]
    rep["lead_topic"] = lead
    rep["lead_subst_fixes"] = 0
    if lead and getattr(g, "topic_subst", None) and g.topic_subst.get(lead):
        segs2 = []
        for s_, t_ in segs:
            ns, done = apply_subst(s_, g.topic_subst[lead])
            for o_, n_ in done:
                rep["lead_subst_fixes"] += 1
                if len(rep["changes"]) < p.max_report:
                    rep["changes"].append({"t": round(float(t_), 2), "from": o_, "to": n_, "term": lead + ".txt",
                                           "topic": lead, "score": 1.0, "kind": "subst", "model": None})
            segs2.append((ns, t_))
        segs = segs2

    def lead_first(ts):
        return sorted(ts, key=lambda t: t.topic != lead) if lead else list(ts)

    llm_calls = 0
    memo: Dict[Tuple[int, str], List[Tuple[float, Term]]] = {}
    out: List[str] = []
    for text, t0 in segs:
        toks = _tokens(text)
        cands: List[Tuple[float, int, int, Term]] = []     # score, first token, k, term
        exact_cover = set()
        wins = list(_windows(text, toks))
        for i, k in wins:
            words = [toks[j][2] for j in range(i, i + k)]
            if g.exact.get(tuple(stem_of(w) for w in words)):
                exact_cover.update(range(i, i + k))        # a correct term (or another term): leave it
        cover_active = set()                                # covered by the terms of the topics in use only
        for i, k in wins:
            words = [toks[j][2] for j in range(i, i + k)]
            if any(t.topic in active for t in g.exact.get(tuple(stem_of(w) for w in words), ())):
                cover_active.update(range(i, i + k))
        case_picks: List[Tuple[int, int, str, Term, float]] = []
        if p.fix_case:
            used: set = set()
            for i, k in sorted(wins, key=lambda w: -w[1]):
                if any(j in used for j in range(i, i + k)):
                    continue
                words = [toks[j][2] for j in range(i, i + k)]
                terms = lead_first([t for t in _exact_terms(g, words) if t.topic in active and t.n == k])
                if not terms:
                    continue
                used.update(range(i, i + k))
                if any(t.text == text[toks[i][0]:toks[i + k - 1][1]] for t in terms):
                    continue                          # the glossary itself has the word written exactly so
                if k == 1 and split_ending(words[0])[1].lower() in _POSSESSIVE \
                        and split_ending(words[0])[1].lower() != split_ending(terms[0].tokens[0])[1].lower():
                    continue                          # "эвклидов" (an adjective) is not the name "Эвклид"
                new = _case_fix(words, terms[0])
                if new and new != text[toks[i][0]:toks[i + k - 1][1]]:
                    case_picks.append((toks[i][0], toks[i + k - 1][1], new, terms[0], 2.0))
            for a, b, _n, _t, _s in case_picks:
                exact_cover.update(j for j, tk in enumerate(toks) if tk[0] >= a and tk[1] <= b)
        alias_picks: List[Tuple[int, int, str, Term, float]] = []
        if g.alias:
            used_a: set = set()
            for i, k in sorted(wins, key=lambda w: -w[1]):
                if any(j in used_a for j in range(i, i + k)):
                    continue
                if (k == 1 or all(j in cover_active for j in range(i, i + k))) and any(j in cover_active for j in range(i, i + k)):
                    continue          # a longer named mishearing may contain a right word ("ромбо-додекаэдр")
                words = [toks[j][2] for j in range(i, i + k)]
                terms = lead_first([t for t in g.alias.get(tuple(stem_of(w) for w in words), ()) if t.topic in active])
                if not terms:
                    continue
                if p.use_dict and all(is_known(w) is True for w in words):
                    # real words ("стадии") are taken only in the form the alias is written in ("стадя" is not "стадии")
                    wl = [w.lower() for w in words]
                    terms = [t for t in terms if any([x.lower() for x in _WORD.findall(al)] == wl for al in t.aliases)]
                    if not terms:
                        continue
                new = _alias_text(words, terms[0])
                used_a.update(range(i, i + k))
                if new and new != text[toks[i][0]:toks[i + k - 1][1]]:
                    alias_picks.append((toks[i][0], toks[i + k - 1][1], new, terms[0], 3.0))
            for a, b, _n, _t, _s in alias_picks:
                exact_cover.update(j for j, tk in enumerate(toks) if tk[0] >= a and tk[1] <= b)
        for i, k in _windows(text, toks):
            if any(j in exact_cover for j in range(i, i + k)):
                continue
            words = [toks[j][2] for j in range(i, i + k)]
            if k == 1 and len(stem_of(words[0])) < 4:
                continue
            for n_term in ({k} | ({1} if k > 1 else set())):
                key = _heard_key(words, whole=(n_term == k and k > 1) or k == 1)
                if n_term != k and (any(len(w) < 3 for w in words)):
                    continue                          # "в", "и", "на" are not pieces of a split word
                for sc, term in _scored(g, n_term, key, memo):
                    if n_term == k and all(same_word(w, t) for w, t in zip(words, term.tokens)):
                        continue                      # the words are right (other forms)
                    if n_term != k:
                        sc -= 0.07                    # a join of words needs more evidence
                    if n_term == k and k > 1:
                        # every word has to be alike, not only the whole
                        if min(difflib.SequenceMatcher(None, phon(stem_of(w)), phon(ts)).ratio()
                               for w, ts in zip(words, term.stems)) < 0.6:
                            continue
                        # a short word ("по", "на") is not a heard form of a long word of the term ("Больш", "Унас")
                        if any(len(w) <= 3 and len(ts) - len(w) > 1 and not same_word(w, tk)
                               for w, ts, tk in zip(words, term.stems, term.tokens)):
                            continue
                    cands.append((sc, i, k, term))
        cands.sort(key=lambda c: (-(c[0] + (0.02 if c[3].topic in active else 0.0) + (0.03 if lead and c[3].topic == lead else 0.0)), c[1]))   # a topic in use wins a tie, the leading one wins more
        taken = set()
        unknown: set = set()
        picks: List[Tuple[int, int, str, Term, float]] = []
        for sc, i, k, term in cands:
            # with a leading topic the other topics in use need as much evidence as topics that are not in use
            thr = p.score_active if (term.topic in active and (not lead or term.topic == lead or term.topic.startswith("_"))) else p.score_other
            if len(term.key) < 8:
                thr += 0.05
            if sc < thr or any(j in taken for j in range(i, i + k)):
                continue
            words = [toks[j][2] for j in range(i, i + k)]
            new = _rebuild(words, term)
            if new is None:
                continue
            if new == text[toks[i][0]:toks[i + k - 1][1]]:
                continue
            if p.use_dict and sc >= p.dict_score and all(is_known(w) is False for w in words):
                unknown.add((toks[i][0], toks[i + k - 1][1]))     # the heard words are no words: nothing right is lost
            taken.update(range(i, i + k))
            picks.append((toks[i][0], toks[i + k - 1][1], new, term, sc))

        picks += case_picks + alias_picks
        picks.sort(key=lambda x: x[0])
        res = text
        for a, b, new, term, sc in reversed(picks):
            old = text[a:b]
            verdict: Optional[bool] = None
            if sc >= 3.0:                              # a mishearing named in the glossary: no score, no model
                res = res[:a] + new + res[b:]
                rep["changes_total"] += 1
                if len(rep["changes"]) < p.max_report:
                    rep["changes"].append({"t": round(float(t0), 2), "from": old, "to": new, "term": term.text,
                                           "topic": term.topic, "score": 1.0, "kind": "alias", "model": None})
                continue
            if sc >= 2.0:                              # only the letter case
                res = res[:a] + new + res[b:]
                rep["case_fixes"] += 1
                if len(rep["changes"]) < p.max_report:
                    rep["changes"].append({"t": round(float(t0), 2), "from": old, "to": new, "term": term.text,
                                           "topic": term.topic, "score": 1.0, "kind": "case", "model": None})
                continue
            # a heard word that IS a Russian word ("стоят") is replaced only when the model agrees: the sound alone
            # is no proof. (Only with the dictionary; without the package nothing changes.)
            real = p.use_dict and (a, b) not in unknown and all(is_known(w) is True for w in _WORD.findall(old))
            if real and (sc < p.real_score or not llm or llm_calls >= p.llm_max_calls):
                continue
            if llm and (sc < p.llm_sure or real) and llm_calls < p.llm_max_calls and (a, b) not in unknown:
                llm_calls += 1
                after = text[:a] + new + text[b:]
                verdict = llm(text, after, term.text)
                if verdict is False:
                    rep["rejected_by_model"] += 1
                    if len(rep["rejected"]) < p.max_report:
                        rep["rejected"].append({"t": round(float(t0), 2), "from": old, "to": new, "term": term.text,
                                                "topic": term.topic, "score": round(sc, 2)})
                    continue
            res = res[:a] + new + res[b:]
            rep["changes_total"] += 1
            if len(rep["changes"]) < p.max_report:
                rep["changes"].append({"t": round(float(t0), 2), "from": old, "to": new, "term": term.text,
                                       "topic": term.topic, "score": round(sc, 2), "kind": "term", "dict": (a, b) in unknown,
                                       "model": None if verdict is None else bool(verdict)})
        out.append(res)
    out = _finish(out, segs, rep, p)
    rep["changes"].sort(key=lambda c: c["t"])
    rep["rejected"].sort(key=lambda c: c["t"])
    return out, rep


# ----------------------------------------------------------------------------------------------------------------------
# VTT
# ----------------------------------------------------------------------------------------------------------------------
def _start_sec(timing: str) -> float:
    m = _TIMING.match(timing.strip())
    if not m:
        return 0.0
    h = int(m.group(1)[:-1]) if m.group(1) else 0
    return h * 3600 + int(m.group(2)) * 60 + int(m.group(3)) + float("0." + m.group(4))


def correct_vtt(vtt_text: str, g: Glossary, title: str = "", params: Optional[Params] = None,
                llm: Optional[Callable[[str, str, str], Optional[bool]]] = None) -> Tuple[str, Dict[str, Any]]:
    """
    Corrects the text of the cues of a WebVTT. Timing, cue ids, NOTE blocks and tags (<v ..>, <c.x>) are not touched;
    a term is looked for inside one line of a cue, between the tags.
    """
    lines = vtt_text.split("\n")
    in_cue = False
    t_cur = 0.0
    items: List[Tuple[int, int, str, float]] = []           # (line index, part index, text, time)
    parts_of: Dict[int, List[str]] = {}
    for li, line in enumerate(lines):
        raw = line.rstrip("\r")
        if "-->" in raw and not in_cue:
            in_cue = True
            t_cur = _start_sec(raw)
            continue
        if in_cue:
            if not raw.strip():
                in_cue = False
                continue
            parts = _TAG.split(raw)
            parts_of[li] = parts
            for pi, part in enumerate(parts):
                if pi % 2 == 0 and part.strip():
                    items.append((li, pi, part, t_cur))
    new_texts, rep = correct_text_segments([(s, t) for _l, _p, s, t in items], g, title, params, llm)
    for (li, pi, _s, _t), nt in zip(items, new_texts):
        parts_of[li][pi] = nt
    for li, parts in parts_of.items():
        cr = "\r" if lines[li].endswith("\r") else ""
        lines[li] = "".join(parts) + cr
    return "\n".join(lines), rep
