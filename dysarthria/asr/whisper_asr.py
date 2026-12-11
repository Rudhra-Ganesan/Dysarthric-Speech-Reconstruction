"""Whisper inference with an n-best list of beam-search hypotheses."""
from __future__ import annotations

import numpy as np

from ..text import normalize
from . import Hypothesis


def default_device() -> str:
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


class WhisperASR:
    def __init__(self, model_name_or_path: str = "openai/whisper-base", device: str | None = None,
                 language: str = "en"):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.device = device or default_device()
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.processor = WhisperProcessor.from_pretrained(model_name_or_path)
        self.model = WhisperForConditionalGeneration.from_pretrained(
            model_name_or_path, dtype=self.dtype).to(self.device).eval()
        self.language = language
        special = set(self.processor.tokenizer.all_special_ids)
        self._special = torch.tensor(sorted(special), device=self.device)
        prompt = [self.model.generation_config.decoder_start_token_id] + [
            tok for _, tok in self.processor.get_decoder_prompt_ids(language=language, task="transcribe")]
        self._prompt = torch.tensor([prompt], device=self.device)

    def transcribe_batch(self, audios: list[np.ndarray], n_best: int = 5,
                         num_beams: int | None = None) -> list[list[Hypothesis]]:
        """n_best distinct normalised hypotheses per input, best first.

        Many beams differ only in casing or punctuation, which normalisation merges,
        so the search keeps 2 x n_best beams. Whisper's own generate() (transformers
        v5) returns copies of the top beam for num_return_sequences, so the generic
        beam search is called directly with the forced English/transcribe prompt.
        """
        import torch
        from transformers.generation.utils import GenerationMixin

        num_beams = num_beams or 2 * n_best
        feats = self.processor.feature_extractor(
            audios, sampling_rate=16_000, return_tensors="pt").input_features.to(self.device, self.dtype)
        prompt = self._prompt.expand(len(audios), -1)
        # Cap output length by clip duration: stops runaway loops on hard audio.
        seconds = max(len(a) for a in audios) / 16_000
        max_new = min(128, int(seconds * 8) + 16)
        with torch.inference_mode():
            out = GenerationMixin.generate(
                self.model, input_features=feats, decoder_input_ids=prompt,
                num_beams=num_beams, num_return_sequences=num_beams, max_new_tokens=max_new,
                return_dict_in_generate=True, output_scores=True)
            seqs = out.sequences
            scores = getattr(out, "sequences_scores", None)
            if scores is None or len(scores) != len(seqs):
                scores = self._teacher_forced_scores(feats.repeat_interleave(num_beams, dim=0), seqs)
        texts = self.processor.batch_decode(seqs, skip_special_tokens=True)
        scores = scores.float().cpu().tolist()

        results: list[list[Hypothesis]] = []
        for i in range(len(audios)):
            merged: dict[str, Hypothesis] = {}
            for j in range(num_beams):
                k = i * num_beams + j
                text = normalize(texts[k])
                if text not in merged or scores[k] > merged[text].score:
                    merged[text] = Hypothesis(text, "whisper", scores[k])
            hyps = sorted(merged.values(), key=lambda h: h.score, reverse=True)[:n_best]
            for r, h in enumerate(hyps):
                h.rank = r
            results.append(hyps)
        return results

    def transcribe(self, audio: np.ndarray, **kw) -> list[Hypothesis]:
        return self.transcribe_batch([audio], **kw)[0]

    def _teacher_forced_scores(self, feats, seqs):
        """Mean token log-prob of each sequence, ignoring special tokens."""
        import torch

        logits = self.model(input_features=feats, decoder_input_ids=seqs[:, :-1]).logits
        logp = torch.log_softmax(logits.float(), dim=-1)
        target = seqs[:, 1:]
        tok_lp = logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
        mask = ~torch.isin(target, self._special)
        return (tok_lp * mask).sum(-1) / mask.sum(-1).clamp(min=1)
