import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dysarthria.asr import Hypothesis
from dysarthria.asr.ctc_decode import greedy_decode, prefix_beam_search
from dysarthria.correction import CorrectionWeights, LMCorrector, Vocabulary, score_candidates, tune_weights
from dysarthria.metrics import cer, grouped_wer, word_counts, wer
from dysarthria.text import clean_torgo_prompt, normalize


# ---------------------------------------------------------------- text
def test_normalize():
    assert normalize("Hello, World!  It's  me.") == "hello world it's me"
    assert normalize("[relax] The quick-brown fox") == "the quick brown fox"
    assert normalize("") == ""


def test_clean_torgo_prompt():
    assert clean_torgo_prompt("The sun is shining.") == "the sun is shining"
    assert clean_torgo_prompt("input/images/pic1.jpg") is None
    assert clean_torgo_prompt("[say Ah-P-Eee repeatedly]") is None
    assert clean_torgo_prompt("xxx") is None
    assert clean_torgo_prompt("   ") is None


# ------------------------------------------------------------- metrics
def test_wer_counts():
    c = word_counts("the cat sat on the mat", "the cat sit on mat today")
    assert (c.substitutions, c.deletions, c.insertions, c.ref_len) == (1, 1, 1, 6)
    assert wer("a b c", "a b c") == 0
    assert wer(["a b", "c d"], ["a x", "c d"]) == pytest.approx(0.25)
    assert wer("a b", "") == 1.0
    assert cer("abc", "abd") == pytest.approx(1 / 3)


def test_grouped_wer():
    recs = [{"text": "a b", "h": "a b", "spk": "M01"}, {"text": "c d", "h": "x d", "spk": "F03"}]
    g = grouped_wer(recs, "h", "spk")
    assert g["M01"]["wer"] == 0 and g["F03"]["wer"] == 0.5


# ------------------------------------------------------------------ CTC
def _lp(frames, V=4):
    lp = np.full((len(frames), V), -20.0)
    for t, (tok, p) in enumerate(frames):
        lp[t, tok] = math.log(p)
        lp[t, 0 if tok != 0 else 1] = math.log(1 - p)
    return lp


def test_ctc_beam_matches_greedy_on_peaky_input():
    # blank=0; tokens: 1 1 blank 1 2 -> "1 1 2" after collapse (blank separates the repeats)
    lp = _lp([(1, .9), (1, .9), (0, .9), (1, .9), (2, .9)])
    best, score = prefix_beam_search(lp, blank=0, n_best=3)[0]
    assert best == greedy_decode(lp, 0) == (1, 1, 2)
    assert score < 0


def test_ctc_beam_sums_paths():
    # Greedy picks blank everywhere, but token 1 summed over alignments is more likely.
    lp = np.log(np.array([[0.4, 0.35, 0.25], [0.4, 0.35, 0.25]]))
    assert greedy_decode(lp, 0) == ()
    nbest = prefix_beam_search(lp, blank=0, n_best=3, token_prune=-50)
    assert nbest[0][0] == (1,)
    total = sum(math.exp(s) for _, s in prefix_beam_search(lp, blank=0, beam_width=50, n_best=50, token_prune=-50))
    assert total == pytest.approx(1.0, abs=1e-6)


# ----------------------------------------------------------- correction
def H(text, src, score, rank=0):
    return Hypothesis(text, src, score, rank)


def fake_lm(texts):
    good = {"the boy ran home": -10.0, "the boy ran hone": -25.0, "the bay ran home": -18.0}
    return [good.get(t, -40.0) for t in texts]


def test_fusion_prefers_agreement_and_lm():
    hyps = [H("the boy ran hone", "whisper", -0.2), H("the boy ran home", "whisper", -0.3),
            H("the bay ran home", "wav2vec2", -5.0), H("the boy ran home", "wav2vec2", -5.5)]
    no_lm = score_candidates(hyps, CorrectionWeights(whisper=1, wav2vec2=0, lm=0, length=0))
    assert no_lm[0].text == "the boy ran hone"
    corr = LMCorrector(fake_lm, CorrectionWeights(whisper=1, wav2vec2=0.5, lm=0.2, length=0))
    assert corr.correct(hyps).text == "the boy ran home"


def test_vocab_snap():
    vocab = Vocabulary(["paragraph", "telephone", "zero", "alpha"])
    hyps = [H("telefone", "whisper", -0.5), H("tele phone", "wav2vec2", -3.0)]
    res = LMCorrector(None).correct(hyps, vocab=vocab)
    assert res.text == "telephone" and res.method == "vocab-snap"


def test_loops_and_overlong_output_are_rejected():
    from dysarthria.correction import is_degenerate, max_plausible_words
    assert is_degenerate("they admit they admit they admit")
    assert is_degenerate("no no no no")
    assert not is_degenerate("day after day some new episode is reported")
    assert not is_degenerate("no no")
    loop = "day " + "they admit " * 20
    hyps = [H(loop.strip(), "whisper", -0.1), H("day after day some new episode", "wav2vec2", -2.0)]
    w = CorrectionWeights(whisper=1, wav2vec2=0.5, lm=0, length=1.0)
    assert LMCorrector(None, w).correct(hyps, max_words=max_plausible_words(3.0)).text.startswith("day after")


def test_empty_hyps():
    assert LMCorrector(None).correct([]).text == ""


def test_tune_weights_finds_lm_helpful():
    recs = []
    for _ in range(5):
        hyps = [H("the boy ran hone", "whisper", -0.2), H("the boy ran home", "whisper", -0.3),
                H("the boy ran home", "wav2vec2", -5.0)]
        texts = sorted({h.text for h in hyps})
        recs.append({"text": "the boy ran home", "dataset": "torgo",
                     "hyps": [h.to_dict() for h in hyps], "lm_scores": dict(zip(texts, fake_lm(texts)))})
    w, best = tune_weights(recs)
    assert best == 0.0
    assert w.lm > 0 or w.wav2vec2 > 0
