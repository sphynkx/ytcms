import os
import sys
import types
import wave

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from utils.gapfill_ut import accept_segments, find_gaps          # noqa: E402


def test_find_gaps():
    segs = [{"start": 1, "end": 3}, {"start": 3.5, "end": 5}, {"start": 12, "end": 14}]
    assert find_gaps(segs, 30, 4.0) == [(5.0, 12.0, 1), (14.0, 30, 2)]
    assert find_gaps(segs, 30, 0) == []
    assert find_gaps(segs, 14.5, 4.0) == [(5.0, 12.0, 1)]
    assert find_gaps(segs, 30, 4.0)[0][0] == 5.0
    assert find_gaps([{"start": 6, "end": 7}], 8, 4.0) == [(0.0, 6.0, -1)]


def test_accept_filters_phantoms():
    gap = (10.0, 20.0)
    before = {"text": "Предыдущая фраза про сосуд."}
    after = {"text": "Следующая фраза."}
    new = [
        {"start": 10.5, "end": 14.0, "text": "Настоящая речь в пропуске.", "nsp": 0.1, "lp": -0.5},
        {"start": 14.0, "end": 15.0, "text": "Предыдущая фраза про сосуд.", "nsp": 0.1, "lp": -0.5},   # repeat
        {"start": 15.0, "end": 16.0, "text": "Шум шум шум", "nsp": 0.95, "lp": -0.5},                  # not speech
        {"start": 16.0, "end": 17.0, "text": "Неуверенный текст", "nsp": 0.1, "lp": -2.5},             # low confidence
        {"start": 25.0, "end": 26.0, "text": "Вне пропуска.", "nsp": 0.1, "lp": -0.5},                 # outside
        {"start": 17.0, "end": 17.5, "text": "а" * 60, "nsp": 0.1, "lp": -0.5},                         # impossible rate
    ]
    kept = accept_segments(new, gap, before, after, 0.85, -1.6)
    assert [k["text"] for k in kept] == ["Настоящая речь в пропуске."]


def _fake_provider(monkeypatch, tmp_path):
    import provider.faster_whisper_prv as fw
    prov = object.__new__(fw.FasterWhisperProvider)
    prov._halluc = None
    calls = []

    def fake_call(audio_path, lang, task, settings, **kw):
        calls.append(kw.get("overrides"))
        seg = types.SimpleNamespace(start=1.2, end=3.0, text=" Найденная фраза.", no_speech_prob=0.05, avg_logprob=-0.4, words=[])
        return iter([seg]), types.SimpleNamespace(language="ru")

    prov._transcribe_call = fake_call
    monkeypatch.setattr(fw, "_ffmpeg_extract_wav_chunk", lambda src, start, dur, out, lookbehind=0.0: (open(out, "wb").close() or True, start))
    return fw, prov, calls


def test_provider_fill_gaps(monkeypatch, tmp_path):
    fw, prov, calls = _fake_provider(monkeypatch, tmp_path)
    rng = np.random.default_rng(1)
    x = rng.normal(scale=0.003, size=16000 * 40)
    x[16000 * 12:16000 * 20] += rng.normal(scale=0.15, size=16000 * 8)      # speech inside the gap 5..30
    p = tmp_path / "a.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
        w.writeframes((x * 32767).astype(np.int16).tobytes())
    segs = [{"start": 0.0, "end": 5.0, "text": "Начало."}, {"start": 30.0, "end": 35.0, "text": "Конец."}]
    st = types.SimpleNamespace(gap_min_sec=4.0, gap_min_speech_sec=1.0, gap_max_nsp=0.85, gap_min_logprob=-1.6,
                               max_segment_sec=10.0, max_segment_chars=140, subseg_max_sec=6.0)
    out, stat = prov._fill_gaps(str(p), segs, 40.0, "ru", "transcribe", st, None)
    assert stat["gaps"] == 2 and stat["decoded"] == 1 and stat["silent"] == 1
    assert [s["text"] for s in out] == ["Начало.", "Найденная фраза.", "Конец."]
    # window starts 1 s before the gap (4.0 s): the fake segment at 1.2 s of the window is 5.2 s
    assert calls[0]["condition_on_previous_text"] is False and isinstance(calls[0]["temperature"], tuple)
    assert 5.0 <= out[1]["start"] < 6.0


def test_effective_settings_hard_profile():
    import provider.faster_whisper_prv as fw
    base = types.SimpleNamespace(condition_on_previous_text=True, temperature=0.0, vad_filter=False,
                                 hard_condition_on_previous_text=False, hard_temperature=(0.0, 0.2, 0.4))
    st = fw._effective_settings(base, {"asr_profile": "hard"})
    assert st.condition_on_previous_text is False and st.temperature == (0.0, 0.2, 0.4)
    assert base.condition_on_previous_text is True and base.temperature == 0.0         # the shared object is untouched
    st2 = fw._effective_settings(base, {"cond_prev": False, "temperature": [0.0, 0.5], "vad": True})
    assert st2.condition_on_previous_text is False and st2.vad_filter is True and st2.temperature == [0.0, 0.5]
    assert fw._effective_settings(base, None) is base
