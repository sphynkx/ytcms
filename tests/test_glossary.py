"""Glossary correction: matching, forms, topics, the job modes, the optional model check."""
import asyncio
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jobs.queue_job as q
from utils import glossary_ut as G

ARCHEO = """# археология
Ашшурбанипал
Гёбекли-Тепе!
клинописная табличка
астролябия
Месопотамия
шумерский
Антикитерский механизм
"""
OTHER = "Хронометр\nКеплер\nЛомоносов\n"

VTT = """WEBVTT

00:00:01.000 --> 00:00:04.000
Царь ассирбанипала собрал библиотеку клинописных табличек.

00:00:05.000 --> 00:00:08.000
<v Спикер 1>Раскопки в гобекли тепе показали, что храм древнее.

00:00:09.000 --> 00:00:12.000
Астро лябия и антикитерский механизм в месопотамии.

00:00:13.000 --> 00:00:15.000
Я пошёл домой, там была вавилонская башня и мама.
"""


@pytest.fixture()
def gdir(tmp_path):
    d = tmp_path / "ytglossary"
    d.mkdir()
    (d / "archeo.txt").write_text(ARCHEO, encoding="utf-8")
    (d / "other.txt").write_text(OTHER, encoding="utf-8")
    (d / ".gitempty").write_text("")
    return d


def changes(rep):
    return {(c["from"], c["to"]) for c in rep["changes"]}


def test_load_and_endings(gdir):
    g = G.load_glossary(str(gdir))
    assert sorted(g.topics) == ["archeo", "other"] and len(g.terms) == 10
    assert G.split_ending("Ашшурбанипала") == ("Ашшурбанипал", "а")
    assert G.stem_of("табличек") != G.stem_of("табличка")          # irregular forms are not guessed
    assert G.load_glossary(str(gdir)) is G.load_glossary(str(gdir))   # cached
    (gdir / "archeo.txt").write_text(ARCHEO + "Вавилон\n", encoding="utf-8")
    assert len(G.load_glossary(str(gdir)).terms) == 11                 # re-read after a change


def test_correction_keeps_endings_tags_and_right_words(gdir):
    g = G.load_glossary(str(gdir))
    out, rep = G.correct_vtt(VTT, g, title="Ашшурбанипал и Месопотамия")
    assert "Ашшурбанипала собрал" in out                      # the heard ending is kept
    assert "<v Спикер 1>Раскопки в Гёбекли-Тепе показали" in out    # tag kept, two words -> a fixed term
    assert "астролябия" in out.lower()                         # a word split by the recognizer is joined
    assert "клинописных табличек" in out                       # a right word in an irregular form is left alone
    assert "вавилонская башня" in out                          # no term, nothing happens
    assert "00:00:05.000 --> 00:00:08.000" in out and out.startswith("WEBVTT")
    assert rep["changes_total"] + rep["case_fixes"] + rep["space_fixes"] == len(rep["changes"])
    assert rep["changes_total"] >= 3


def test_no_false_replacements_in_ordinary_text(gdir):
    g = G.load_glossary(str(gdir))
    text = "Я пошёл домой, потом мы долго обсуждали погоду и разные мелочи в большом городе у реки."
    out, rep = G.correct_text_segments([(text, 0)], g)
    assert out == [text] and rep["changes_total"] == 0


def test_topic_choice_by_hits_and_title(gdir):
    g = G.load_glossary(str(gdir))
    # a borderline mishearing of a term of another topic: strict threshold without hits of its topic
    t = "кепелер смотрел на звёзды"
    plain, rep0 = G.correct_text_segments([(t, 0)], g)
    assert "archeo" not in rep0["active_topics"]
    # the topic is in use when its terms are met in the text (three distinct) or in the title
    t2 = "месопотамия и шумерский город, астролябия, шумерский"
    _o, rep2 = G.correct_text_segments([(t2, 0)], g)
    assert "archeo" in rep2["active_topics"]
    _o, rep3 = G.correct_text_segments([("что-то", 0)], g, title="Астролябия")
    assert "archeo" in rep3["active_topics"]


def test_empty_glossary(tmp_path):
    g = G.load_glossary(str(tmp_path / "nope"))
    assert not g.terms
    out, rep = G.correct_vtt(VTT, g)
    assert out == VTT and rep["changes_total"] == 0


def test_model_check_veto_and_fallback(gdir):
    g = G.load_glossary(str(gdir))
    calls = []

    def no(before, after, term):
        calls.append(term)
        return False

    out, rep = G.correct_vtt(VTT, g, params=G.Params(llm_sure=1.01, fix_case=False, topic_min_hits=2), llm=no)      # every change is checked
    assert calls and rep["rejected_by_model"] == len(calls) and rep["changes_total"] == 0
    assert out == VTT

    out, rep = G.correct_vtt(VTT, g, params=G.Params(llm_sure=1.01, topic_min_hits=2), llm=lambda b, a, t: None)   # no answer: the score decides
    assert rep["changes_total"] >= 3


class _Llama(BaseHTTPRequestHandler):
    answer = "Да."
    seen = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Llama.seen.append(body["messages"][0]["content"])
        data = json.dumps({"choices": [{"message": {"content": _Llama.answer}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


def test_llama_server_check():
    srv = HTTPServer(("127.0.0.1", 0), _Llama)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        chk = G.llm_check_factory(f"http://127.0.0.1:{srv.server_port}", "qwen")
        _Llama.answer = "Да."
        assert chk("до", "после", "термин") is True
        _Llama.answer = "нет"
        assert chk("до", "после", "термин") is False
        _Llama.answer = "не знаю"
        assert chk("до", "после", "термин") is None
        assert "термин" in _Llama.seen[-1]
    finally:
        srv.shutdown()
    assert G.llm_check_factory("http://127.0.0.1:1", timeout=1)("a", "b", "c") is None     # unreachable: no veto


# ----------------------------------------------------------------------------------------------------------------------
# the job
# ----------------------------------------------------------------------------------------------------------------------
class FakeStorage:
    def __init__(self, info):
        self.info = info
        self.log = []

    def get_job_info(self, j):
        return self.info

    def update_status(self, job_id, **k):
        self.log.append(k)

    def is_cancel_requested(self, job_id):
        return False


@pytest.fixture()
def env(monkeypatch, gdir):
    up = {}
    downloads = []

    def dl(address, tls, token, rel_path, dst_abs):
        downloads.append(rel_path)
        if rel_path.endswith("captions.vtt"):
            Path(dst_abs).write_text(VTT, encoding="utf-8")
        else:
            raise FileNotFoundError(rel_path)

    def upl(address, tls, token, rel_path, payload, overwrite=True):
        up[rel_path] = payload

    monkeypatch.setattr(q, "download_to_file", dl)
    monkeypatch.setattr(q, "upload_bytes", upl)
    monkeypatch.setattr(q, "mkdirs", lambda **k: None)
    monkeypatch.setattr(q.settings, "glossary_dir", str(gdir), raising=False)
    monkeypatch.setattr(q.settings, "glossary_llm_url", "", raising=False)
    monkeypatch.setattr(q.settings, "claim_guard", False, raising=False)
    info = {"video_id": "v1", "lang": "auto", "task": "transcribe", "status": "QUEUED", "created_at": str(time.time()),
            "src_address": "x", "src_tls": "0", "src_token": "", "src_rel_path": "a/original.webm",
            "out_address": "x", "out_tls": "0", "out_token": "", "out_base_rel_dir": "a/captions",
            "vtt_rel_path": "a/captions/captions.vtt", "meta_rel_path": "a/captions/captions.glossary.json",
            "options": json.dumps({"diarize_mode": "glossary", "label_vtt_rel_path": "a/captions/captions.vtt",
                                   "label_out_rel_path": "a/captions/captions.vtt", "allow_overwrite": True,
                                   "backup_rel_path": "a/captions/captions.preglos.vtt",
                                   "glossary_title": "Месопотамия"})}
    fs = FakeStorage(info)
    monkeypatch.setattr(q, "storage", fs)
    return fs, up, downloads, info


def test_glossary_job_is_text_only(env):
    fs, up, downloads, _info = env
    asyncio.run(q.JobQueue()._process_job("j1", None))
    assert [l["status"] for l in fs.log if l.get("status")][-1] == "DONE"
    assert not any(d.endswith("original.webm") for d in downloads)          # the video is not touched
    assert up["a/captions/captions.preglos.vtt"].decode() == VTT              # the text before is kept
    new = up["a/captions/captions.vtt"].decode()
    assert "Ашшурбанипала собрал" in new and "Гёбекли-Тепе" in new
    meta = json.loads(up["a/captions/captions.glossary.json"])
    assert meta["mode"] == "glossary" and meta["glossary"]["changes_total"] >= 3 and meta["model"] is None


def test_glossary_job_with_a_model_that_says_no(env, monkeypatch):
    fs, up, _d, _i = env
    srv = HTTPServer(("127.0.0.1", 0), _Llama)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        _Llama.answer = "нет"
        monkeypatch.setattr(q.settings, "glossary_llm_url", f"http://127.0.0.1:{srv.server_port}", raising=False)
        monkeypatch.setattr(q.settings, "glossary_llm_model", "", raising=False)
        monkeypatch.setattr(q.settings, "glossary_llm_timeout", 5.0, raising=False)
        asyncio.run(q.JobQueue()._process_job("j1", None))
    finally:
        srv.shutdown()
    meta = json.loads(up["a/captions/captions.glossary.json"])
    assert meta["glossary"]["model_used"] is True and meta["glossary"]["rejected_by_model"] >= 1
    assert "ассирбанипала" in up["a/captions/captions.vtt"].decode()      # vetoed: the word stays


def test_generation_applies_glossary_and_survives_its_failure(env, monkeypatch):
    fs, up, _d, info = env
    info["vtt_rel_path"] = "a/captions/captions.vtt"
    info["meta_rel_path"] = "a/captions/captions.meta.json"
    info["options"] = json.dumps({"glossary": True, "glossary_title": "Месопотамия"})
    monkeypatch.setattr(q, "download_to_file", lambda **k: None)
    monkeypatch.setattr(q, "_ffmpeg_extract_audio", lambda *a, **k: None)

    class Prov:
        async def transcribe(self, **k):
            return ([{"start": 0.0, "end": 3.0, "text": "Царь ассирбанипала собрал библиотеку."},
                     {"start": 3.0, "end": 6.0, "text": "Месопотамия и шумерский город."}],
                    {"lang": "ru", "model": "m", "device": "cpu", "compute_type": "int8", "duration_sec": 6.0})

    asyncio.run(q.JobQueue()._process_job("j2", Prov()))
    new = up["a/captions/captions.vtt"].decode()
    assert "Ашшурбанипала" in new
    assert json.loads(up["a/captions/captions.meta.json"])["glossary"]["changes_total"] >= 1

    # the glossary breaks: the recognition result is still written
    def boom(*a, **k):
        raise RuntimeError("broken glossary")

    monkeypatch.setattr(q, "correct_vtt", boom)
    up.clear()
    asyncio.run(q.JobQueue()._process_job("j3", Prov()))
    assert "ассирбанипала" in up["a/captions/captions.vtt"].decode()
    assert "error" in json.loads(up["a/captions/captions.meta.json"])["glossary"]


def test_notes_homonyms_and_case(tmp_path):
    d = tmp_path / "g"
    d.mkdir()
    (d / "t.txt").write_text("Афина  # богиня\nАфины  # город\nастролябия\nАфина # дубль\nГёбекли-Тепе!\n", encoding="utf-8")
    g = G.load_glossary(str(d))
    assert sorted(t.text for t in g.terms) == ["Афина", "Афины", "Гёбекли-Тепе", "астролябия"]   # notes are no part of a term
    # one stem for both homonyms: right words are not touched in any form
    text = "Афина и Афины, в Афинах и про Афину."
    assert G.correct_text_segments([(text, 0)], g)[0] == [text]
    # spelling variants that sound alike are corrected; a name keeps its capital letter, a common word its lowercase
    out, _ = G.correct_text_segments([("Астралябия лежала рядом, астролябиями мерили, кёбекли тепе рядом.", 0)], g)
    assert out[0].startswith("Астролябия лежала")            # sentence start: capital
    assert "астролябиями мерили" in out[0]                    # right already
    assert "Гёбекли-Тепе рядом" in out[0]                     # the name is capitalized although it was heard in lowercase


def test_autosort_and_phrases(tmp_path):
    import os
    d = tmp_path / "g"
    d.mkdir()
    f = d / "geo.txt"
    f.write_text("# география\nЯблоко\nГибралтар\nАтлантический океан\nатлантическое море\nГибралтарский пролив\nгибралтар\n", encoding="utf-8")
    os.utime(f, (time.time() - 100, time.time() - 100))
    g = G.load_glossary(str(d), autosort=True)
    lines = f.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "# география" and lines[1] == ""
    assert lines[2:] == ["Атлантический океан", "атлантическое море", "Гибралтар", "Гибралтарский пролив", "Яблоко"]
    assert len(g.terms) == 5
    # a file edited a moment ago is not touched
    h = d / "new.txt"
    h.write_text("Яблоко2\nАбрикос2\n", encoding="utf-8")
    G.load_glossary(str(d), autosort=True)
    assert h.read_text(encoding="utf-8") == "Яблоко2\nАбрикос2\n"
    h.unlink()

    # terms that share a word
    g2 = G.load_glossary(str(d))
    ok = "Гибралтарском проливе и в Атлантическом океане, у Гибралтара, Атлантическое море."
    assert G.correct_text_segments([(ok, 0)], g2)[0] == [ok]
    bad = "Мы прошли гибралтарский пролиф и вышли в атлантический оксан, потом гибралтор."
    out, rep = G.correct_text_segments([(bad, 0)], g2, params=G.Params(topic_min_hits=2, score_other=0.90))
    assert "Гибралтарский пролив" in out[0] or "гибралтарский пролив" in out[0]
    assert "оксан" not in out[0] and "океан" in out[0] and "море" not in out[0]


def test_model_check_switches_off_after_failures():
    chk = G.llm_check_factory("http://127.0.0.1:1", timeout=0.5, first_timeout=0.5, max_failures=2)
    t0 = time.time()
    for _ in range(6):
        assert chk("a", "b", "c") is None
    assert time.time() - t0 < 5                      # after two failures the rest is instant


def test_ending_must_suit_the_term():
    from utils.glossary_ut import ending_ok
    assert not ending_ok("Платон", "и")          # "Платони" is not a word
    assert not ending_ok("Посейдон", "ых")
    assert ending_ok("Платон", "а") and ending_ok("Платон", "ом") and ending_ok("Платон", "")
    assert ending_ok("Атлантида", "ы") and ending_ok("Атлантида", "е") and not ending_ok("Атлантида", "ом")
    assert ending_ok("Критий", "я") and ending_ok("Антикитерский", "ого") and ending_ok("Антикитерский", "ий")
    assert ending_ok("Афина", "ой") and ending_ok("Фивы", "ах") and ending_ok("Gobekli", "и")


def test_wrong_ending_gives_no_replacement(gdir):
    (gdir / "plato.txt").write_text("Платон\nПосейдон\n", encoding="utf-8")
    g = G.load_glossary(str(gdir))
    vtt = "WEBVTT\n\n00:00:01.000 --> 00:00:04.000\nМы видели ладони и посезонных работ у платона.\n"
    out, _rep = G.correct_vtt(vtt, g, title="Платон")
    assert "Платони" not in out and "Посейдоных" not in out


def test_short_stem_forms_are_left_alone():
    assert G.same_word("стадия", "стадий") and G.same_word("стадиях", "стадий") and G.same_word("Критии", "Критий")
    assert not G.same_word("кстати", "стадий") and not G.same_word("слоны", "Солон")


def test_letter_case_and_hyphen_spaces(tmp_path):
    d = tmp_path / "gl"
    d.mkdir()
    (d / "atl.txt").write_text("Атлантида\nЕгипет\nПлатон\nСолон\n", encoding="utf-8")
    g = G.load_glossary(str(d))
    vtt = ("WEBVTT\n\n00:00:01.000 --> 00:00:04.000\nПлатон писал, что и в атлантиде поддерживали крышу.\n\n"
           "00:00:05.000 --> 00:00:08.000\nЭто было в египте, какой -то более -менее, 10 -20% и - Да.\n")
    out, rep = G.correct_vtt(vtt, g, title="Платон Атлантида Солон")
    assert "в Атлантиде" in out and "в Египте" in out
    assert "какой-то более-менее, 10-20%" in out and "и - Да" in out
    assert rep["case_fixes"] == 2 and rep["space_fixes"] == 3
    out2, rep2 = G.correct_vtt(vtt, g, "Платон Атлантида Солон", G.Params(fix_case=False, fix_spaces=False))
    assert out2 == vtt and rep2["case_fixes"] == 0
    # a topic that is not in use does not change the case of ordinary words
    (d / "other.txt").write_text("Мир\nЗемля\n", encoding="utf-8")
    g2 = G.load_glossary(str(d))
    out3, _ = G.correct_vtt("WEBVTT\n\n00:00:01.000 --> 00:00:04.000\nМы живём в мире и на земле.\n", g2, title="")
    assert "в мире и на земле" in out3


def test_sentence_starts():
    f = G.fix_sentence_case
    assert f("Это так. а вот т.д. и т.п. потом г. москва! ну да... и что? «ага» тоже.", False)[0] == \
        "Это так. А вот т.д. и т.п. потом г. москва! Ну да... И что? «Ага» тоже."
    assert f("и вот так", True)[0] == "И вот так" and f("и вот так", False)[0] == "и вот так"
    assert f("ну да... и что", False, ellipsis_ok=False)[0] == "ну да... и что"
    assert f("Пушкин А. С. и другие.", False)[2] is True and f("так, т.д.", False)[2] is False
    assert f("ну да… и что.. и всё", False)[0] == "ну да… и что.. И всё"        # U+2026 is a pause, ".." the end
    assert f("iPhone это. iPad тоже", False)[0] == "iPhone это. iPad тоже"           # Latin words are left alone


def test_sentence_starts_across_cues(tmp_path):
    d = tmp_path / "gl"
    d.mkdir()
    (d / "a.txt").write_text("Платон\n", encoding="utf-8")
    g = G.load_glossary(str(d))
    vtt = ("WEBVTT\n\n00:00:01.000 --> 00:00:03.000\nПлатон писал об этом.\n\n"
           "00:00:03.000 --> 00:00:05.000\nа потом, как всегда,\nвсё забыл.\n\n"
           "00:00:05.000 --> 00:00:07.000\nи ушёл\n")
    out, rep = G.correct_vtt(vtt, g)
    assert "\nА потом, как всегда,\nвсё забыл.\n" in out and "\nИ ушёл" in out
    assert rep["sentence_fixes"] == 2
    out2, _ = G.correct_vtt(vtt, g, params=G.Params(fix_sentences=False))
    assert out2 == vtt


def test_plural_forms_of_a_term(tmp_path):
    d = tmp_path / "gl"
    d.mkdir()
    (d / "a.txt").write_text("Пеласг\nПлатон\n", encoding="utf-8")
    g = G.load_glossary(str(d))
    vtt = "WEBVTT\n\n00:00:01.000 --> 00:00:03.000\nПлатон писал о пеласгах и пеласги жили там, где пелазги.\n"
    out, _ = G.correct_vtt(vtt, g, title="Платон Пеласг")
    assert "о Пеласгах и Пеласги жили" in out and "где Пеласги." in out


def test_foreign_topic_does_not_correct(tmp_path):
    """A physics video: two incidental hits of another topic must not turn it on, near-words are left alone."""
    d = tmp_path / "gl"
    d.mkdir()
    (d / "atlantis.txt").write_text("Атлантида\nПлатон\nСолнце\nЕгипет\nстадий\nмастаба\n", encoding="utf-8")
    (d / "physics.txt").write_text("энтропия\nтермодинамика\nквантовый\nэлектрон\nнуклон\nфотон\n", encoding="utf-8")
    g = G.load_glossary(str(d))
    text = ("Энтропия и термодинамика, квантовый электрон, фотон и нуклон. Солнце и Египет упомянуты один раз. "
            "В разных масштабах и стали видны стадии, масштаба явления.")
    out, rep = G.correct_text_segments([(text, 0)], g)
    assert rep["active_topics"] == ["physics"] and rep["topic_hits"]["atlantis"] == 2
    assert out[0] == text
    # the same words with the title of the topic in use are corrected
    t2 = "Платон писал о мастабе и о стадий на Атлантида Египет Солнце. Мастаба рядом, масштаба нет."
    out2, rep2 = G.correct_text_segments([(t2, 0)], g, title="Атлантида")
    assert "atlantis" in rep2["active_topics"]


def test_aliases_and_keep_words(tmp_path):
    d = tmp_path / "gl"
    d.mkdir()
    (d / "geo.txt").write_text(
        "Финслер  = Финцлер, финстр  # геометрия\nэлектродинамика\nгеометродинамика\nизотропный\n"
        "подробнее ~\nнеэвклидова геометрия  = псевдоевклидова геометрия\n", encoding="utf-8")
    g = G.load_glossary(str(d))
    assert len(g.terms) == 6 and sum(t.keep for t in g.terms) == 1
    text = ("Геометрия Финцлера и финстровая ... электродинамика и геометродинамика, изотропный и ещё раз, "
            "псевдоевклидовая геометрия. Подробнее об этом, подробнее потом, изотропный.")
    out, rep = G.correct_text_segments([(text, 0)], g, title="геометрия изотропный электродинамика")
    assert "Финслера" in out[0] and "подробнее потом" in out[0] and "Подробнее об этом" in out[0]
    assert "неэвклидова геометрия" in out[0].lower() and "псевдо" not in out[0].lower()
    assert any(c["kind"] == "alias" for c in rep["changes"])
    # a keep word is not put in place of a similar one
    out2, _ = G.correct_text_segments([("Мы рассмотрим подробнее и подробно, но подробней нет.", 0)], g,
                                      params=G.Params(topic_min_hits=1), title="изотропный")
    assert "подробнее" in out2[0] and out2[0].count("подробнее") == 1
    # autosort keeps the lines with = and ~
    s, dups = G.tidy_text("б ~\nа = в, г\n")
    assert s.splitlines() == ["а = в, г", "б ~"] and not dups


def test_lost_punctuation_is_put_without_changing_words(tmp_path):
    d = tmp_path / "gl"
    d.mkdir()
    (d / "a.txt").write_text("Платон\n", encoding="utf-8")
    g = G.load_glossary(str(d))
    lines = ["итак что же такое анизотропия это свойство среды при котором", "скорость света зависит от направления вы",
             "можете спросить почему так и это очень интересно для нас сегодня"]
    vtt = "WEBVTT\n\n" + "".join(f"00:00:0{i}.000 --> 00:00:0{i + 1}.000\n{t}\n\n" for i, t in enumerate(lines))
    good = ("Итак, что же такое анизотропия? Это свойство среды, при котором скорость света зависит от направления. "
            "Вы можете спросить: почему так? И это очень интересно для нас сегодня.")
    # only the words that the model returns in the same order are accepted

    def llm_good(text):
        return good if text.startswith("итак что") else text

    out, rep = G.correct_vtt(vtt, g, params=G.Params(punct_llm=llm_good, punct_min_chars=80, punct_chunk_words=200))
    assert rep["punct"]["marks"] >= 4 and rep["punct"]["rejected"] == 0
    flat = " ".join(l for l in out.splitlines() if l and "-->" not in l and l != "WEBVTT")
    assert "анизотропия?" in flat and "среды," in flat and "направления." in flat and "Вы можете" in flat
    assert "00:00:01.000 --> 00:00:02.000" in out

    # the model changed a word: nothing is accepted
    out2, rep2 = G.correct_vtt(vtt, g, params=G.Params(punct_llm=lambda t: good.replace("анизотропия", "анизотропия2"),
                                                       punct_min_chars=80, punct_chunk_words=200, fix_sentences=False))
    assert rep2["punct"]["rejected"] >= 1 and rep2["punct"]["marks"] == 0
    assert "итак что же такое анизотропия это" in out2
    # no answer / an exception of the model: the correction goes on
    out3, _ = G.correct_vtt(vtt, g, params=G.Params(punct_llm=lambda t: None, punct_min_chars=80, fix_sentences=False))
    assert "анизотропия это" in out3
    # text that has punctuation already is not sent to the model
    calls = []
    G.correct_vtt("WEBVTT\n\n00:00:01.000 --> 00:00:02.000\nУже, есть. Знаки тут и там, и ещё слова чтобы было длинно много много слов.\n",
                  g, params=G.Params(punct_llm=lambda t: calls.append(t), punct_min_chars=40))
    assert not calls


def test_alias_wins_over_a_term_of_a_foreign_topic(tmp_path):
    d = tmp_path / "gl"
    d.mkdir()
    (d / "atlantis.txt").write_text("Атлантида\nПлатон\nстадий\n", encoding="utf-8")        # "стаде" is a form of "стадий"
    (d / "physics.txt").write_text("энтропия\nтермодинамика\nквантовый\nфотон\nнуклон\nстатье = стаде\nстатья = стадя\nстатьи = стади\n",
                                   encoding="utf-8")
    g = G.load_glossary(str(d))
    text = "Энтропия, термодинамика, квантовый фотон и нуклон. Об этом в стаде написано, это стадя, а это стади."
    out, rep = G.correct_text_segments([(text, 0)], g)
    assert "в статье написано" in out[0] and "это статья" in out[0] and "а это статьи" in out[0]
    assert rep["active_topics"] == ["physics"]


def test_punct_runs_dry_and_long_sentences():
    from utils.punct_ut import find_runs
    dry = ["слово " * 10] * 4
    assert find_runs(dry, 150, 350) == [(0, 4)]
    # commas are there, but no end of a sentence for a long time
    commas = ["слова, слова, слова " * 4] * 6
    assert find_runs(commas, 150, 350) == [(0, 6)]
    assert find_runs(["Всё. Хорошо, да."] * 10, 150, 350) == []


def test_unknown_heard_word_skips_the_model(tmp_path):
    from utils import dict_ut
    if not dict_ut.available():
        pytest.skip("pymorphy3 is not installed")
    d = tmp_path / "gl"
    d.mkdir()
    (d / "geo.txt").write_text("евклидово\nанизотропный\nэнтропия\nтермодинамика\nквантовый\nфотон\nнуклон\n", encoding="utf-8")
    g = G.load_glossary(str(d))
    asked = []

    def no(before, after, term):
        asked.append(term)
        return False

    text = "Энтропия, термодинамика, квантовый фотон и нуклон. Это ивклидово и азотропном, и ещё анизотропнее."
    out, rep = G.correct_text_segments([(text, 0)], g, params=G.Params(llm_sure=1.01, use_dict=True), llm=no)
    assert "евклидово" in out[0] and any(c.get("dict") for c in rep["changes"])
    out2, _ = G.correct_text_segments([(text, 0)], g, params=G.Params(llm_sure=1.01, use_dict=False), llm=no)
    assert "ивклидово" in out2[0]                       # the model refused it before


# ---- endings of adjectives, real words, the substitution file ----------------------------------------------------
def _gl(tmp_path, text, subst=None):
    (tmp_path / "physics.txt").write_text(text, encoding="utf-8")
    if subst is not None:
        (tmp_path / "_replace.map").write_text(subst, encoding="utf-8")
    return G.load_glossary(str(tmp_path))


def test_hard_adjective_takes_no_soft_ending():
    assert not G.ending_ok("вырожденный", "ие")
    assert not G.ending_ok("дифференциальный", "я")
    assert G.ending_ok("вырожденный", "ые")
    assert G.ending_ok("дифференцирование", "ия")


def test_noun_in_ie_is_exact_in_all_forms(tmp_path):
    g = _gl(tmp_path, "дифференцирование\nдифференциальный\nметрика\nвращение\nпространство-время\n")
    segs = [("метрика вращение метрика вращение пространство-время", 0.0), ("формула дифференцирования функции", 1.0)]
    out, _rep = G.correct_text_segments(segs, g, "", G.Params())
    assert out[1] == "формула дифференцирования функции"


def test_substitution_file_keeps_case_and_is_global(tmp_path):
    g = _gl(tmp_path, "Эвклид\n", "# comment\nевклид => эвклид\n")
    segs = [("Геометрия Евклида и неевклидова, евклидов подход, ЕВКЛИД", 0.0)]
    out, rep = G.correct_text_segments(segs, g, "", G.Params())
    assert out[0] == "Геометрия Эвклида и неэвклидова, эвклидов подход, ЭВКЛИД"
    assert rep["subst_fixes"] == 4
    


def test_loose_equals_sign_is_an_alias_line(tmp_path):
    g = _gl(tmp_path, "эвклидовом= Евклидовом\nЭвклид\n")
    assert [t.text for t in g.terms if t.topic == "physics"][0] == "эвклидовом"


def test_real_word_needs_the_model(tmp_path):
    pytest.importorskip("pymorphy3")
    g = _gl(tmp_path, "статья ~ = стадя\nметрика\nвращение\nпространство-время\nвырожденный\n")
    segs = [("метрика вращение метрика вращение пространство-время", 0.0), ("точки стоят далеко, статья стадя", 1.0)]
    out, _ = G.correct_text_segments(segs, g, "", G.Params(use_dict=True), None)
    assert "стоят" in out[1]                           # no model: a real word stays
    out, _ = G.correct_text_segments(segs, g, "", G.Params(use_dict=True), lambda b, a, t: False)
    assert "стоят" in out[1]
    assert "статья статья" in out[1]                    # the alias works at once


def test_alias_may_contain_a_right_word_and_keeps_the_ending(tmp_path):
    g = _gl(tmp_path, "додекаэдр\nромбододекаэдр = ромбо-додекаэдр, ромба декайдер\nметрика\nвращение\nпространство-время\n")
    segs = [("метрика вращение метрика вращение пространство-время", 0.0),
            ("это ромбо-додекаэдр и у ромба декайдера грани, простой додекаэдр", 1.0)]
    out, _ = G.correct_text_segments(segs, g, "", G.Params())
    assert out[1] == "это ромбододекаэдр и у ромбододекаэдра грани, простой додекаэдр"


def test_delivery_waits_for_the_storage(monkeypatch):
    grpc = pytest.importorskip("grpc")
    from jobs import queue_job as Q

    class Down(grpc.RpcError):
        def code(self):
            return grpc.StatusCode.UNAVAILABLE

    w = Q.JobQueue.__new__(Q.JobQueue)
    monkeypatch.setattr(w, "_check_cancel", lambda job_id: None, raising=False)
    monkeypatch.setattr(Q.time, "sleep", lambda s: None)
    t = [0.0]
    monkeypatch.setattr(Q.time, "time", lambda: (t.__setitem__(0, t[0] + 10.0), t[0])[1])
    monkeypatch.setattr(Q.settings, "deliver_retry_sec", 3600, raising=False)
    calls = []

    def fn():
        calls.append(1)
        if len(calls) < 4:
            raise Down()
        return "ok"

    assert w._retry_storage("j", "x", fn) == "ok" and len(calls) == 4
    monkeypatch.setattr(Q.settings, "deliver_retry_sec", 0, raising=False)
    calls.clear()
    with pytest.raises(Down):
        w._retry_storage("j", "x", fn)
    def bad():
        raise ValueError("x")
    monkeypatch.setattr(Q.settings, "deliver_retry_sec", 3600, raising=False)
    with pytest.raises(ValueError):
        w._retry_storage("j", "x", bad)


# ---- the leading topic, replacements of one topic, phrases in the replacements ----------------------------------------
def _two(tmp_path, lead_text, other_text):
    (tmp_path / "lecturer.txt").write_text(lead_text, encoding="utf-8")
    (tmp_path / "other.txt").write_text(other_text, encoding="utf-8")
    return G.load_glossary(str(tmp_path))


LEAD_WORDS = "Атлантида\nАкрополь\nБаальбек\nСаккара\nДашур\nКарнак\n"


def test_phrase_rule_with_a_hyphen_and_spaces(tmp_path):
    g = _gl(tmp_path, "Ангкор-Ватх!\n", "с кастилии => скастили\nангуры-ватт => ангкор-ватх\n")
    out, _ = G.correct_text_segments([("так 6000 лет С  Кастилии и Ангуры - Ватт", 0.0)], g, "", G.Params())
    assert out[0].startswith("так 6000 лет Скастили и Ангкор-ватх") or "Скастили" in out[0]
    assert "Ангкор-" in out[0]


def test_topic_rule_is_used_only_while_the_topic_leads(tmp_path):
    g = _two(tmp_path, LEAD_WORDS + "пасхе => пасхи\n", "Меркурий\nВенера\nЮпитер\nСатурн\nУран\nНептун\nПлутон\nЦерера\n")
    text = "Атлантида Акрополь Баальбек Саккара Дашур Карнак на пасхе"
    out, rep = G.correct_text_segments([(text, 0.0)], g, "", G.Params())
    assert rep["lead_topic"] == "lecturer" and out[0].endswith("на пасхи")
    # another topic is far ahead: the rule is not used
    text2 = "Меркурий Венера Юпитер Сатурн Нептун Плутон Церера Атлантида Акрополь Баальбек на пасхе"
    out2, rep2 = G.correct_text_segments([(text2, 0.0)], g, "", G.Params())
    assert rep2["lead_topic"] != "lecturer" and out2[0].endswith("на пасхе")
    # switched off
    out3, rep3 = G.correct_text_segments([(text, 0.0)], g, "", G.Params(lead_ratio=0))
    assert rep3["lead_topic"] is None and out3[0].endswith("на пасхе")


def test_rule_lines_are_no_terms_and_survive_sorting(tmp_path):
    g = _two(tmp_path, "Атлантида\nпасхе => пасхи\n", "Венера\n")
    assert [t.text for t in g.terms if t.topic == "lecturer"] == ["Атлантида"]
    assert g.topic_subst["lecturer"] == [("пасхе", "пасхи")]
    new, _d = G.tidy_text("Б\nпасхе => пасхи\nА\n")
    assert "пасхе => пасхи" in new


def test_the_leading_topic_wins_an_alias_conflict(tmp_path):
    g = _two(tmp_path, LEAD_WORDS + "Хеопс = хиапс\n", "Хефрен = хиапс\nМеркурий\nВенера\nМарс\n")
    text = "Атлантида Акрополь Баальбек Саккара Дашур Карнак Меркурий Венера Марс там хиапс"
    out, rep = G.correct_text_segments([(text, 0.0)], g, "", G.Params())
    assert rep["lead_topic"] == "lecturer" and out[0].endswith("там Хеопс")


def test_other_topic_needs_more_evidence_next_to_a_leader(tmp_path):
    g = _two(tmp_path, LEAD_WORDS, "Пирамида Унаса\nМеркурий\nВенера\nЮпитер\n")
    seg = "Атлантида Акрополь Баальбек Саккара Дашур Карнак пирамиды на Гизе"
    out, rep = G.correct_text_segments([(seg, 0.0)], g, "", G.Params(), lambda b, a, t: True)
    assert rep["lead_topic"] == "lecturer" and "Унас" not in out[0]


def test_alias_does_not_touch_a_real_word_in_another_form(tmp_path):
    pytest.importorskip("pymorphy3")
    g = _gl(tmp_path, "статья ~ = стадя, стадии рядом\nметрика\nвращение\nпространство-время\n")
    segs = [("метрика вращение метрика вращение пространство-время", 0.0), ("на стадии работы, стадя и стадии рядом", 1.0)]
    out, _ = G.correct_text_segments(segs, g, "", G.Params(use_dict=True))
    assert out[1] == "на стадии работы, статья и статья"


def test_short_word_is_not_a_heard_form_of_a_long_word(tmp_path):
    g = _gl(tmp_path, "Большая Пирамида\nПирамида Унаса\nМетрика\nВращение\nПоляризация\n")
    segs = [("Метрика вращение поляризация", 0.0), ("Мы ходим по пирамидам и смотрим пирамиды на Гизе", 1.0)]
    out, rep = G.correct_text_segments(segs, g, "", G.Params(), lambda b, a, t: True)
    assert out[1] == "Мы ходим по пирамидам и смотрим пирамиды на Гизе" and rep["changes_total"] == 0


def test_rule_with_a_capital_and_the_whole_word_mark(tmp_path):
    g = _gl(tmp_path, "Кабрера\n", "камни иги => камни Ики\nкабреро$ => кабрера\nэль-тора$ => Эль-Торо\n")
    out, _ = G.correct_text_segments([("камни Иги, Кабреро и Кабрерой, в Эль-Тора", 0.0)], g, "", G.Params())
    assert out[0] == "камни Ики, Кабрера и Кабрерой, в Эль-Торо"


def test_whole_word_mark_does_not_touch_the_end_of_a_longer_word(tmp_path):
    g = _gl(tmp_path, "Кабрера\n", "веха$ => веха-яхве\nантамба$ => Ольянтайтамбо\n")
    out, _ = G.correct_text_segments([("веха, Антамба и Тантамба", 0.0)], g, "", G.Params())
    assert out[0] == "веха-яхве, Ольянтайтамбо и Тантамба"
