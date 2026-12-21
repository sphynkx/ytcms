"""
Clustering of speaker turns by their embeddings (numpy only, no sherpa import).

Why: sherpa-onnx clusters embeddings of short segmentation chunks. With a forced number of
speakers on a LONG recording (30+ min) its hierarchical cut to N clusters can be taken over by a
handful of outlier chunks (noise, laughter, overlaps): two real voices end up in one cluster and the
second cluster is ~20 tiny blips. Clustering whole turns (>= ~1.5 s, long clean speech) is robust:
the embedding of a turn is far more reliable than that of a chunk, and N is known.

Used only when the exact number of speakers is forced. Any problem -> the caller keeps sherpa's result.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

Turn = Tuple[float, float, int]


def _normalize(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, 1e-9)


def spherical_kmeans(x: np.ndarray, k: int, weights: np.ndarray, restarts: int = 20, iters: int = 60,
                     seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """
    x: (n, d) L2-normalised rows. Returns (labels (n,), centroids (k, d) normalised).
    k-means++ start, cosine similarity, duration weights; best of `restarts` by weighted similarity.
    """
    n = x.shape[0]
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(restarts):
        first = int(rng.integers(n))
        idx = [first]
        for _c in range(1, k):
            sim = (x @ x[idx].T).max(axis=1)
            d2 = np.clip(1.0 - sim, 0.0, None) ** 2 * weights
            s = d2.sum()
            if s <= 0:
                idx.append(int(rng.integers(n)))
            else:
                idx.append(int(rng.choice(n, p=d2 / s)))
        c = x[idx].copy()
        lab = np.zeros(n, dtype=int)
        for _it in range(iters):
            lab = (x @ c.T).argmax(axis=1)
            nc = c.copy()
            for j in range(k):
                m = lab == j
                if m.any():
                    v = (x[m] * weights[m, None]).sum(axis=0)
                    nrm = np.linalg.norm(v)
                    if nrm > 0:
                        nc[j] = v / nrm
            if np.allclose(nc, c, atol=1e-6):
                c = nc
                break
            c = nc
        lab = (x @ c.T).argmax(axis=1)
        score = float(((x @ c.T).max(axis=1) * weights).sum())
        if best is None or score > best[0]:
            best = (score, lab, c)
    assert best is not None
    return best[1], best[2]


def recluster_turns(
    turns: Sequence[Turn],
    embeddings: Sequence[Optional[Sequence[float]]],
    k: int,
    min_long_sec: float = 1.5,
    min_short_sec: float = 0.6,
    min_cluster_sec: float = 3.0,
    min_cluster_turns: int = 2,
) -> Optional[List[Turn]]:
    """
    turns[i] = (start, end, old_speaker); embeddings[i] = embedding of turn i or None (not computed).
    Returns new turns with speakers 0..k-1 (0 = the most talkative), or None when the result is not
    trustworthy (the caller then keeps the original turns).
    """
    n = len(turns)
    if k < 2 or n < k or len(embeddings) != n:
        return None
    dur = np.array([t[1] - t[0] for t in turns], dtype=float)
    long_ids = [i for i in range(n) if embeddings[i] is not None and dur[i] >= min_long_sec]
    if len(long_ids) < max(k * min_cluster_turns, 4):
        return None
    xl = _normalize(np.array([embeddings[i] for i in long_ids], dtype=np.float64))
    wl = dur[long_ids]
    lab_l, cent = spherical_kmeans(xl, k, wl)

    # every cluster must be a real speaker, not a few outliers
    for j in range(k):
        m = lab_l == j
        if int(m.sum()) < min_cluster_turns or float(wl[m].sum()) < min_cluster_sec:
            return None

    out_lab = np.full(n, -1, dtype=int)
    for pos, i in enumerate(long_ids):
        out_lab[i] = int(lab_l[pos])
    # short turns with an embedding: nearest centroid; others: neighbour in time
    for i in range(n):
        if out_lab[i] >= 0:
            continue
        if embeddings[i] is not None and dur[i] >= min_short_sec:
            v = _normalize(np.array([embeddings[i]], dtype=np.float64))
            out_lab[i] = int((v @ cent.T).argmax())
    known = [i for i in range(n) if out_lab[i] >= 0]
    for i in range(n):
        if out_lab[i] >= 0:
            continue
        mid = (turns[i][0] + turns[i][1]) / 2.0
        j = min(known, key=lambda q: abs((turns[q][0] + turns[q][1]) / 2.0 - mid))
        out_lab[i] = out_lab[j]

    # 0 = the most talkative
    tot = [float(dur[out_lab == j].sum()) for j in range(k)]
    order = sorted(range(k), key=lambda j: -tot[j])
    remap = {old: new for new, old in enumerate(order)}
    return [(float(t[0]), float(t[1]), remap[int(out_lab[i])]) for i, t in enumerate(turns)]
