"""Wav2Vec2 CTC inference with an n-best list from prefix beam search."""
from __future__ import annotations

import numpy as np

from ..text import normalize
from . import Hypothesis
from .ctc_decode import prefix_beam_search

MIN_SAMPLES = 4_000  # 0.25 s at 16 kHz


class Wav2Vec2ASR:
    def __init__(self, model_name_or_path: str = "facebook/wav2vec2-base-960h", device: str | None = None):
        import torch
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = Wav2Vec2Processor.from_pretrained(model_name_or_path)
        self.model = Wav2Vec2ForCTC.from_pretrained(model_name_or_path).to(self.device).eval()
        tok = self.processor.tokenizer
        self.blank = tok.pad_token_id
        self.id_to_token = {i: t for t, i in tok.get_vocab().items()}
        self.delim = tok.word_delimiter_token or "|"
        self._skip = {tok.pad_token, tok.unk_token, tok.bos_token, tok.eos_token}

    def _ids_to_text(self, ids) -> str:
        chars = []
        for i in ids:
            t = self.id_to_token.get(int(i), "")
            if t in self._skip:
                continue
            chars.append(" " if t == self.delim else t)
        return normalize("".join(chars))

    def log_probs(self, audio: np.ndarray) -> np.ndarray:
        import torch

        # Some recordings are only a few samples long (truncated files in
        # TORGO). The convolution front end needs at least 400 samples, so pad
        # very short clips with silence to a quarter of a second.
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        if len(audio) < MIN_SAMPLES:
            audio = np.pad(audio, (0, MIN_SAMPLES - len(audio)))
        inputs = self.processor(audio, sampling_rate=16_000, return_tensors="pt")
        with torch.inference_mode():
            logits = self.model(inputs.input_values.to(self.device)).logits[0]
        return torch.log_softmax(logits.float(), dim=-1).cpu().numpy()

    def transcribe(self, audio: np.ndarray, beam_width: int = 16, n_best: int = 5) -> list[Hypothesis]:
        lp = self.log_probs(audio)
        merged: dict[str, Hypothesis] = {}
        for ids, score in prefix_beam_search(lp, self.blank, beam_width=beam_width, n_best=n_best * 2):
            text = self._ids_to_text(ids)
            if text not in merged or score > merged[text].score:
                merged[text] = Hypothesis(text, "wav2vec2", score)
        hyps = sorted(merged.values(), key=lambda h: h.score, reverse=True)[:n_best]
        for r, h in enumerate(hyps):
            h.rank = r
        return hyps

    def transcribe_batch(self, audios: list[np.ndarray], **kw) -> list[list[Hypothesis]]:
        return [self.transcribe(a, **kw) for a in audios]
