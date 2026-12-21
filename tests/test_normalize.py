import os
import sys
import types
import wave

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from utils.audio_ut import WavFile, speech_intervals          # noqa: E402
from utils.diarize_ut import parse_vtt                          # noqa: E402
from utils.normalize_ut import Params, normalize_vtt, split_text, visible_len   # noqa: E402


def _wav(path, bursts, total=60.0, seed=0):
    """Quiet noise with loud 'speech' bursts [(start, end), ...]."""
    rng = np.random.default_rng(seed)
    x = rng.normal(scale=0.003, size=int(total * 16000))
    for a, b in bursts:
        x[int(a * 16000):int(b * 16000)] += rng.normal(scale=0.15, size=int((b - a) * 16000))
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(pcm.tobytes())


def test_vad_finds_bursts(tmp_path):
    p = tmp_path / "a.wav"
    _wav(p, [(5, 9), (12, 20)])
    w = WavFile(str(p))
    iv = speech_intervals(w.read(0, 30), 0.0, w.read(0, 60))
    assert len(iv) == 2
    assert abs(iv[0][0] - 5) < 0.2 and abs(iv[0][1] - 9) < 0.2
    assert abs(iv[1][0] - 12) < 0.2 and abs(iv[1][1] - 20) < 0.2


def test_split_keeps_tags_balanced():
    t = "Первое предложение довольно длинное. <b>Второе, жирное, тоже совсем не короткое предложение</b> и хвост."
    parts = split_text(t, 40)
    assert len(parts) >= 3
    assert all(visible_len(x) <= 46 for x in parts)
    for x in parts:
        assert x.count("<b>") == x.count("</b>")
    assert "".join(p.replace("<b>", "").replace("</b>", "") for p in parts).replace(" ", "") == \
        t.replace("<b>", "").replace("</b>", "").replace(" ", "")


def test_plus_cue_is_placed_in_the_gap_on_speech(tmp_path):
    p = tmp_path / "a.wav"
    _wav(p, [(1, 4), (14, 17), (20, 23)], total=30)      # speech 1-4, missing speech 14-17, speech 20-23
    vtt = (
        "WEBVTT\n\n"
        "00:00:01.000 --> 00:00:04.000\nПервая реплика.\n\n"
        "00:00:00.000 --> 00:00:00.500 +\nПропущенная фраза которую вписали руками.\n\n"
        "00:00:20.000 --> 00:00:23.000\nТретья реплика.\n"
    )
    out, rep = normalize_vtt(vtt, WavFile(str(p)), Params())
    cues = parse_vtt(out).cues()
    assert [c.payload for c in cues][0] == "Первая реплика."
    mid = cues[1]
    assert 13.5 < mid.start < 14.6 and 16.4 < mid.end < 17.6      # on the burst, not spread over 4-20
    assert cues[2].start == 20.0
    assert rep.plus == 1 and rep.cues_out == 3


def test_minus_replaces_and_keeps_speaker_and_splits(tmp_path):
    p = tmp_path / "a.wav"
    _wav(p, [(1, 4), (6, 18), (20, 23)], total=30)
    long_text = ("Это правильный текст, который заменил искажённый. " * 4).strip()
    vtt = (
        "WEBVTT\n\n"
        "00:00:01.000 --> 00:00:04.000\n<c.spk1>Первая реплика.</c>\n\n"
        f"00:00:06.000 --> 00:00:09.000 -2\n<c.spk2>{long_text}</c>\n\n"
        "00:00:20.000 --> 00:00:23.000\n<c.spk1>Третья реплика.</c>\n"
    )
    out, rep = normalize_vtt(vtt, WavFile(str(p)), Params(max_chars=60))
    cues = parse_vtt(out).cues()
    mids = cues[1:-1]
    assert len(mids) >= 3
    assert all(c.payload.startswith("<c.spk2>") and c.payload.endswith("</c>") for c in mids)
    assert all("-" != c.payload[8] for c in mids)
    assert mids[0].start >= 4.0 and mids[-1].end <= 20.0
    assert all(a.end <= b.start + 1e-6 for a, b in zip(cues, cues[1:]))
    assert rep.minus == 1


def test_overpacked_cue_is_soft(tmp_path):
    """A long text pasted into a 2 second cue is spread over the free space after it."""
    p = tmp_path / "a.wav"
    _wav(p, [(3, 40), (42, 45)], total=50)
    text = " ".join(["слово"] * 80) + "."
    vtt = (
        "WEBVTT\n\n"
        f"00:00:03.000 --> 00:00:05.000\n{text}\n\n"
        "00:00:42.000 --> 00:00:45.000\nХвост.\n"
    )
    out, rep = normalize_vtt(vtt, WavFile(str(p)), Params())
    cues = parse_vtt(out).cues()
    assert rep.soft == 1
    assert cues[-2].end > 30            # the text now reaches far beyond the old 5 s
    assert cues[-1].start == 42.0


def test_plain_cues_untouched():
    vtt = "WEBVTT\n\n00:00:01.000 --> 00:00:03.000\nПривет.\nВторая строка.\n\n00:00:04.000 --> 00:00:06.000\nПока.\n"
    out, rep = normalize_vtt(vtt, None, Params())
    assert parse_vtt(out).cues()[0].payload == "Привет.\nВторая строка."
    assert rep.cues_out == 2


def test_plus_without_audio_and_with_inline_tags():
    vtt = (
        "WEBVTT\n\n00:00:01.000 --> 00:00:03.000\nA.\n\n"
        "00:00:00.000 --> 00:00:01.000\n++[2] <i>Вставка с курсивом, которая не должна потерять теги при переносе, правда же?</i>\n\n"
        "00:00:20.000 --> 00:00:22.000\nB.\n"
    )
    out, rep = normalize_vtt(vtt, None, Params(max_chars=40))
    cues = parse_vtt(out).cues()
    ins = cues[1:-1]
    assert len(ins) >= 2
    for c in ins:
        assert c.payload.startswith("<c.spk2>") and c.payload.count("<i>") == c.payload.count("</i>")


def test_text_markers_and_dialogue_dash_is_not_a_marker():
    vtt = (
        "WEBVTT\n\n00:00:01.000 --> 00:00:03.000\n- Привет!\n\n"
        "00:00:04.000 --> 00:00:06.000\n+ Плюс в тексте тоже не маркер\n\n"
        "00:00:07.000 --> 00:00:09.000\n-- Заменить текст\n\n"
        "00:00:20.000 --> 00:00:22.000\nКонец.\n"
    )
    out, rep = normalize_vtt(vtt, None, Params())
    cues = parse_vtt(out).cues()
    assert rep.plus == 0 and rep.minus == 1
    assert cues[0].payload == "- Привет!" and cues[1].payload.startswith("+ Плюс")
    assert cues[2].payload == "Заменить текст"


def test_timing_marker_is_harmless_when_junk_and_removed_on_output():
    vtt = (
        "WEBVTT\n\n00:00:01.000 --> 00:00:03.000 line:90% align:start\nОбычная.\n\n"
        "00:00:04.000 --> 00:00:05.000 +\nНовая.\n\n00:00:20.000 --> 00:00:22.000\nКонец.\n"
    )
    out, rep = normalize_vtt(vtt, None, Params())
    assert rep.plus == 1 and "+" not in out.replace("-->", "")
