import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from utils.turn_cluster_ut import recluster_turns  # noqa: E402


def _make(n_a=40, n_b=15, d=64, seed=1):
    rng = np.random.default_rng(seed)
    ca, cb = rng.normal(size=d), rng.normal(size=d)
    turns, embs, truth = [], [], []
    t = 0.0
    order = ["a"] * n_a + ["b"] * n_b
    rng.shuffle(order)
    for who in order:
        dur = float(rng.uniform(2, 10))
        c = ca if who == "a" else cb
        embs.append(c + rng.normal(scale=0.5, size=d))
        turns.append((t, t + dur, 0))          # sherpa put everything in one cluster
        truth.append(who)
        t += dur + 0.5
    return turns, embs, truth


def test_splits_two_voices():
    turns, embs, truth = _make()
    out = recluster_turns(turns, embs, 2)
    assert out is not None
    lab = [o[2] for o in out]
    assert set(lab) == {0, 1}
    assert all((l == 0) == (w == "a") for l, w in zip(lab, truth))   # 0 = most talkative


def test_outlier_blips_do_not_take_over():
    turns, embs, truth = _make()
    rng = np.random.default_rng(5)
    turns2 = turns + [(1000.0 + i, 1000.8 + i, 1) for i in range(3)]
    embs2 = embs + [list(rng.normal(size=64) * 5) for _ in range(3)]
    out = recluster_turns(turns2, embs2, 2)
    assert out is not None
    lab = [o[2] for o in out[:len(truth)]]
    assert all((l == 0) == (w == "a") for l, w in zip(lab, truth))


def test_short_turn_without_embedding_takes_neighbour():
    turns, embs, truth = _make()
    turns.append((turns[-1][1] + 0.1, turns[-1][1] + 0.4, 0))
    embs.append(None)
    out = recluster_turns(turns, embs, 2)
    assert out is not None and out[-1][2] == out[-2][2]


def test_untrustworthy_returns_none():
    rng = np.random.default_rng(0)
    turns = [(i * 3.0, i * 3.0 + 2.0, 0) for i in range(3)]
    embs = [list(rng.normal(size=8)) for _ in range(3)]
    assert recluster_turns(turns, embs, 2) is None
    assert recluster_turns(turns, embs, 1) is None
    assert recluster_turns(turns, embs[:2], 2) is None
