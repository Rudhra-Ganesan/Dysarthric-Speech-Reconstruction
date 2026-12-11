"""CTC prefix beam search in NumPy, giving Wav2Vec2 an n-best list for LM rescoring.

No KenLM / pyctcdecode needed (both are awkward to install on Windows); the
language model is applied afterwards by the correction stage.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

NEG_INF = -float("inf")


def _lse(a: float, b: float) -> float:
    if a == NEG_INF:
        return b
    if b == NEG_INF:
        return a
    m = max(a, b)
    return m + float(np.log1p(np.exp(-abs(a - b))))


def greedy_decode(log_probs: np.ndarray, blank: int) -> tuple[int, ...]:
    ids = log_probs.argmax(axis=-1)
    out, prev = [], None
    for i in ids:
        if i != prev and i != blank:
            out.append(int(i))
        prev = i
    return tuple(out)


def prefix_beam_search(log_probs: np.ndarray, blank: int, beam_width: int = 16,
                       n_best: int = 5, token_prune: float = -10.0) -> list[tuple[tuple[int, ...], float]]:
    """Return up to n_best (token_ids, log_prob) pairs, best first.

    log_probs: (T, V) log-softmax output of a CTC model.
    token_prune: tokens with frame log-prob below this are skipped (blank is never skipped).
    """
    T, _ = log_probs.shape
    beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, NEG_INF)}  # prefix -> (p_blank, p_nonblank)
    for t in range(T):
        lp = log_probs[t]
        cands = np.flatnonzero(lp > token_prune)
        if blank not in cands:
            cands = np.append(cands, blank)
        nxt: dict[tuple[int, ...], list[float]] = defaultdict(lambda: [NEG_INF, NEG_INF])
        for prefix, (pb, pnb) in beams.items():
            total = _lse(pb, pnb)
            for c in cands:
                c = int(c)
                p = float(lp[c])
                if c == blank:
                    nxt[prefix][0] = _lse(nxt[prefix][0], total + p)
                    continue
                new = prefix + (c,)
                if prefix and prefix[-1] == c:
                    # repeated char: only extends after a blank; otherwise collapses into prefix
                    nxt[new][1] = _lse(nxt[new][1], pb + p)
                    nxt[prefix][1] = _lse(nxt[prefix][1], pnb + p)
                else:
                    nxt[new][1] = _lse(nxt[new][1], total + p)
        ranked = sorted(nxt.items(), key=lambda kv: _lse(*kv[1]), reverse=True)[:beam_width]
        beams = {k: (v[0], v[1]) for k, v in ranked}
    final = sorted(((k, _lse(*v)) for k, v in beams.items()), key=lambda kv: kv[1], reverse=True)
    return final[:n_best]
