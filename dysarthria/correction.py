"""Language-model correction of ASR output.

Three layers, each optional:

1. N-best fusion + LM rescoring. Whisper and Wav2Vec2 n-best lists are pooled.
   Each candidate is scored as

       w_whisper * log P_whisper(c) + w_wav2vec2 * log P_wav2vec2(c)
       + w_lm * log P_LM(c) + w_len * n_words(c)

   where the acoustic terms are posteriors within each model's n-best
   (a candidate missing from a list gets that list's floor). Agreement
   between the two models therefore raises a candidate's score. Weights are
   tuned on validation speakers (see tune_weights).
2. Closed-vocabulary snapping for isolated words (UA-Speech): candidates are
   mapped to the nearest word of the known vocabulary by character edit distance.
3. Optional generative correction by an instruction-tuned LM, accepted only if it
   changes at most `max_change` of the words of the rescored best candidate, so
   the LM can repair near-misses but cannot invent a different sentence.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import asdict, dataclass, field

from .asr import Hypothesis
from .metrics import ErrorCounts, align_counts, word_counts
from .text import normalize

MISSING_PENALTY = 3.0  # nats below a model's worst n-best entry for candidates it never produced
IMPLAUSIBLE_PENALTY = 100.0  # looping or impossibly long output loses to any sane candidate


@dataclass
class CorrectionWeights:
    whisper: float = 1.0
    wav2vec2: float = 0.5
    lm: float = 0.2
    length: float = 1.0
    snap: float = 2.0      # penalty per unit of normalised char distance when snapping to vocabulary

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Candidate:
    text: str
    total: float
    am: dict[str, float] = field(default_factory=dict)
    lm: float = 0.0
    snapped_from: str | None = None


@dataclass
class CorrectionResult:
    text: str
    method: str                 # "rescored" | "vocab-snap" | "generative" | "empty"
    candidates: list[Candidate]
    rescored_text: str = ""


# ---------------------------------------------------------------- LM scoring

def _lm_surface(text: str) -> str:
    """Give the LM sentence-like input: 'i think so' -> 'I think so.'"""
    if not text:
        return ""
    words = ["I" if w == "i" else ("I" + w[1:] if w.startswith("i'") else w) for w in text.split()]
    s = " ".join(words)
    return s[0].upper() + s[1:] + "."


class CausalLMScorer:
    """Total log-probability of a sentence under a Hugging Face causal LM, with caching."""

    def __init__(self, model_name: str = "gpt2", device: str | None = None, batch_size: int = 16):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(self.device).eval()
        self.bos = self.tok.bos_token_id if self.tok.bos_token_id is not None else self.tok.eos_token_id
        self.eos = self.tok.eos_token_id
        self.batch_size = batch_size
        self.cache: dict[str, float] = {}

    def __call__(self, texts: list[str]) -> list[float]:
        import torch

        todo = [t for t in dict.fromkeys(texts) if t not in self.cache]
        for i in range(0, len(todo), self.batch_size):
            chunk = todo[i:i + self.batch_size]
            seqs = [[self.bos] + self.tok(_lm_surface(t), add_special_tokens=False).input_ids + [self.eos]
                    for t in chunk]
            width = max(map(len, seqs))
            ids = torch.full((len(seqs), width), self.eos, dtype=torch.long)
            mask = torch.zeros((len(seqs), width), dtype=torch.long)
            for j, s in enumerate(seqs):
                ids[j, :len(s)] = torch.tensor(s)
                mask[j, :len(s)] = 1
            ids, mask = ids.to(self.device), mask.to(self.device)
            with torch.inference_mode():
                logits = self.model(input_ids=ids, attention_mask=mask).logits.float()
            logp = torch.log_softmax(logits[:, :-1], dim=-1).gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
            totals = (logp * mask[:, 1:]).sum(-1).cpu().tolist()
            self.cache.update(zip(chunk, totals))
        return [self.cache[t] for t in texts]


# ------------------------------------------------------------ vocabulary snap

def char_distance(a: str, b: str) -> float:
    if not a and not b:
        return 0.0
    c = align_counts(list(a), list(b))
    return c.errors / max(len(a), len(b))


class Vocabulary:
    """Closed word list with a cache of nearest-entry lookups (create once, reuse)."""

    def __init__(self, words):
        self.words = sorted({normalize(w) for w in words if normalize(w)})
        self._set = set(self.words)
        self._cache: dict[str, tuple[str, float]] = {}

    def __bool__(self) -> bool:
        return bool(self.words)

    def __len__(self) -> int:
        return len(self.words)

    def snap(self, text: str) -> tuple[str, float]:
        if text in self._set:
            return text, 0.0
        hit = self._cache.get(text)
        if hit is None:
            best = min(self.words, key=lambda v: (char_distance(text, v), abs(len(v) - len(text))))
            hit = self._cache[text] = (best, char_distance(text, best))
        return hit


def as_vocab(vocab) -> Vocabulary | None:
    if vocab is None or isinstance(vocab, Vocabulary):
        return vocab or None
    return Vocabulary(vocab) or None


def snap_to_vocab(text: str, vocab) -> tuple[str, float]:
    """Nearest vocabulary entry and its normalised character distance."""
    v = as_vocab(vocab)
    return v.snap(text) if v else (text, 0.0)


# ------------------------------------------------------------------ rescoring

def _log_softmax(xs: list[float]) -> list[float]:
    m = max(xs)
    z = m + math.log(sum(math.exp(x - m) for x in xs))
    return [x - z for x in xs]


def acoustic_posteriors(hyps: list[Hypothesis]) -> dict[str, dict[str, float]]:
    """source -> {text: log posterior within that source's n-best}."""
    by_src: dict[str, dict[str, float]] = {}
    for src in {h.source for h in hyps}:
        hs = [h for h in hyps if h.source == src]
        post = _log_softmax([h.score for h in hs])
        table: dict[str, float] = {}
        for h, p in zip(hs, post):
            table[h.text] = max(table.get(h.text, -math.inf), p)
        by_src[src] = table
    return by_src


def is_degenerate(text: str) -> bool:
    """True for decoder loops such as 'they admit they admit they admit ...'.

    Flags a word repeated 4+ times in a row, or a 2-4 word phrase repeated 3+ times in a row.
    """
    words = text.split()
    for n in range(1, 5):
        need = 4 if n == 1 else 3
        for start in range(len(words) - n * need + 1):
            gram = words[start:start + n]
            if all(words[start + k * n:start + (k + 1) * n] == gram for k in range(need)):
                return True
    return False


def max_plausible_words(seconds: float) -> int:
    """Upper bound on words in a clip; dysarthric speech is slower than ~4 words/s."""
    return int(seconds * 4) + 3


def score_candidates(hyps: list[Hypothesis], weights: CorrectionWeights,
                     lm_scores: dict[str, float] | None = None,
                     vocab: Vocabulary | list[str] | None = None,
                     max_words: int | None = None) -> list[Candidate]:
    """Rank pooled hypotheses. max_words (from the clip duration) rejects over-long output."""
    if not hyps:
        return []
    vocab = as_vocab(vocab)
    post = acoustic_posteriors(hyps)
    floors = {src: min(t.values()) - MISSING_PENALTY for src, t in post.items()}
    lm_scores = lm_scores or {}
    texts = list(dict.fromkeys(h.text for h in hyps))

    cands: dict[str, Candidate] = {}
    for text in texts:
        am = {src: post[src].get(text, floors[src]) for src in post}
        total = sum(getattr(weights, src, 0.0) * v for src, v in am.items())
        lm = lm_scores.get(text, 0.0)
        surface, snapped_from = text, None
        if vocab:
            surface, dist = vocab.snap(text)
            if surface != text:
                snapped_from = text
                total -= weights.snap * dist
            lm = lm_scores.get(surface, lm)
        n_words = len(surface.split())
        # the length bonus would otherwise reward hallucinated, looping output
        total += weights.lm * lm + weights.length * min(n_words, max_words or n_words)
        if is_degenerate(surface) or (max_words and n_words > max_words):
            total -= IMPLAUSIBLE_PENALTY
        cand = Candidate(surface, total, am, lm, snapped_from)
        prev = cands.get(surface)
        if prev is None or cand.total > prev.total:
            cands[surface] = cand
    return sorted(cands.values(), key=lambda c: c.total, reverse=True)


# ---------------------------------------------------------- generative stage

class GenerativeCorrector:
    """Asks an instruction-tuned LM to repair the best hypothesis, with a change guard."""

    PROMPT = (
        "These are speech-recognition guesses for one sentence spoken by a person with "
        "dysarthria, best guess first:\n{guesses}\n"
        "Write the single most likely intended sentence. Change words only where the "
        "guesses are clearly ungrammatical or nonsensical. Reply with the sentence only."
    )

    def __init__(self, model_name: str = "Qwen/Qwen2.5-0.5B-Instruct", device: str | None = None,
                 max_change: float = 0.34):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(self.device).eval()
        self.max_change = max_change

    def __call__(self, ranked_texts: list[str]) -> str | None:
        import torch

        guesses = "\n".join(f"{i + 1}. {t}" for i, t in enumerate(ranked_texts[:5]) if t)
        if not guesses:
            return None
        messages = [{"role": "user", "content": self.PROMPT.format(guesses=guesses)}]
        ids = self.tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            out = self.model.generate(ids, max_new_tokens=48, do_sample=False)
        reply = normalize(self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).split("\n")[0])
        if not reply:
            return None
        change = word_counts(ranked_texts[0], reply)
        if change.ref_len and change.errors / change.ref_len > self.max_change:
            return None
        return reply


# ------------------------------------------------------------------- facade

class LMCorrector:
    def __init__(self, lm_scorer=None, weights: CorrectionWeights | None = None,
                 generative: GenerativeCorrector | None = None):
        self.lm_scorer = lm_scorer
        self.weights = weights or CorrectionWeights()
        self.generative = generative

    def lm_scores_for(self, hyps: list[Hypothesis], vocab=None) -> dict[str, float]:
        if self.lm_scorer is None:
            return {}
        vocab = as_vocab(vocab)
        texts = {h.text for h in hyps}
        if vocab:
            texts |= {vocab.snap(t)[0] for t in list(texts)}
        texts = sorted(texts)
        return dict(zip(texts, self.lm_scorer(texts)))

    def correct(self, hyps: list[Hypothesis], vocab=None,
                lm_scores: dict[str, float] | None = None,
                max_words: int | None = None) -> CorrectionResult:
        vocab = as_vocab(vocab)
        if lm_scores is None:
            lm_scores = self.lm_scores_for(hyps, vocab)
        cands = score_candidates(hyps, self.weights, lm_scores, vocab, max_words)
        if not cands:
            return CorrectionResult("", "empty", [])
        best = cands[0]
        result = CorrectionResult(best.text, "vocab-snap" if best.snapped_from else "rescored", cands, best.text)
        if self.generative is not None and not vocab:
            fixed = self.generative([c.text for c in cands])
            if fixed and fixed != best.text:
                result.text, result.method = fixed, "generative"
        return result


def tune_weights(records: list[dict], grid: dict[str, list[float]] | None = None,
                 vocab=None) -> tuple[CorrectionWeights, float]:
    """Grid-search weights minimising corpus WER.

    Each record needs 'text', 'hyps' (list of Hypothesis dicts), 'lm_scores' and
    'dataset' (vocab snapping applies to UA-Speech rows only).
    """
    grid = grid or {
        "whisper": [0.0, 0.5, 1.0],
        "wav2vec2": [0.0, 0.25, 0.5, 1.0],
        "lm": [0.0, 0.1, 0.2, 0.35, 0.5],
        "length": [0.0, 0.5, 1.0, 2.0, 3.0],
    }
    vocab = as_vocab(vocab)
    prepared = [([Hypothesis.from_dict(h) for h in r["hyps"]], r) for r in records]
    keys = list(grid)
    default = CorrectionWeights()

    def distance_to_default(w: CorrectionWeights) -> float:
        return sum(abs(getattr(w, k) - getattr(default, k)) for k in keys)

    # Ties are common on small validation sets; prefer the setting closest to the defaults.
    best_w, best_key = default, (math.inf, math.inf)
    for values in itertools.product(*(grid[k] for k in keys)):
        w = CorrectionWeights(**dict(zip(keys, values)))
        if w.whisper == 0 and w.wav2vec2 == 0:
            continue
        total = ErrorCounts()
        for hyps, r in prepared:
            v = vocab if r.get("dataset") == "uaspeech" else None
            mw = max_plausible_words(r["duration"]) if r.get("duration") else None
            cands = score_candidates(hyps, w, r.get("lm_scores"), v, mw)
            total += word_counts(r["text"], cands[0].text if cands else "")
        key = (round(total.rate, 9), distance_to_default(w))
        if key < best_key:
            best_w, best_key = w, key
    return best_w, best_key[0]
