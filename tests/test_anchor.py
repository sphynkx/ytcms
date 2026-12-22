import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.anchor_ut import match_anchors
from utils.normalize_ut import normalize_vtt, Params, place_units


def test_match_anchors_monotonic_and_fuzzy():
    text = "Он предположил что это сосуд металлический потому что стенки непараллельные"
    heard = [("Он", 3.0, 3.2), ("предположил", 3.2, 4.0), ("что", 4.0, 4.1), ("это", 4.1, 4.3),
             ("сосуд", 4.5, 5.0), ("стенки", 9.0, 9.4), ("непараллельные", 9.5, 10.2)]
    an = match_anchors(text, heard)
    assert an and all(an[i][0] < an[i + 1][0] and an[i][1] <= an[i + 1][1] for i in range(len(an) - 1))
    assert any(abs(t - 9.0) < 1e-6 for _p, t in an)


def test_match_anchors_garbage_gives_nothing():
    assert match_anchors("раз два три четыре", [("alpha", 1, 2), ("beta", 2, 3)]) == []
    assert match_anchors("", []) == []


def test_place_units_follow_anchor():
    # two units of equal length in a 20 s window; the second one is known to start at 6 s
    plain = place_units([20, 20], 0.0, 20.0, [(0.0, 20.0)])
    anch = place_units([20, 20], 0.0, 20.0, [(0.0, 20.0)], anchors=[(21, 6.0)])
    assert abs(plain[1][0] - 10.0) < 0.6
    assert abs(anch[1][0] - 6.0) < 0.6


def test_normalize_uses_asr_words():
    vtt = ("WEBVTT\n\n00:00:00.000 --> 00:00:02.000\nНачало.\n\n"
           "00:00:00.000 --> 00:00:01.000 +\nпервая фраза здесь потом вторая фраза совсем другая\n\n"
           "00:00:40.000 --> 00:00:42.000\nКонец.\n")
    heard = [("потом", 10.0, 10.4), ("вторая", 10.4, 10.9), ("фраза", 10.9, 11.3), ("совсем", 11.3, 11.8)]
    prm = Params(max_chars=30, max_sec=100.0, merge_chars=0)
    out0, _ = normalize_vtt(vtt, None, prm)
    out1, rep = normalize_vtt(vtt, None, prm, lambda lo, hi, t: heard)
    assert rep.anchors > 0
    assert out0 != out1
    # "потом" is heard at 10.0 s: the text before it ends there, and the text after the last heard word
    # does not stretch to the next cue (40 s)
    assert "00:00:10.367" in out1 and "00:00:12.3" in out1 and "--> 00:00:40.000\nвторая" not in out1
