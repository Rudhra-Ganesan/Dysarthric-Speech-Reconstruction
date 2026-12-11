"""Text-to-speech: SpeechT5 acoustic model + HiFi-GAN vocoder (microsoft/speecht5_hifigan).

SpeechT5 conditions on a 512-d x-vector speaker embedding. Options:
  * "default": a CMU ARCTIC x-vector (speaker 'slt'), downloaded once from the
    Hugging Face Hub dataset Matthijs/cmu-arctic-xvectors;
  * "reference": an x-vector computed with SpeechBrain from a reference recording
    (e.g. the speaker's own voice, so the output keeps some of their timbre).
Only use someone's voice as a reference with their consent.
"""
from __future__ import annotations

import re
import zipfile
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16_000
_DEFAULT_XVECTOR = "cmu_us_slt_arctic-wav-arctic_a0508"
_CACHE = Path.home() / ".cache" / "dysarthria"
_ENCODER = None  # SpeechBrain x-vector model, loaded once on first use


def _default_xvector() -> np.ndarray:
    cached = _CACHE / f"{_DEFAULT_XVECTOR}.npy"
    if cached.exists():
        return np.load(cached)
    from huggingface_hub import hf_hub_download

    zpath = hf_hub_download("Matthijs/cmu-arctic-xvectors", "spkrec-xvect.zip", repo_type="dataset")
    with zipfile.ZipFile(zpath) as zf:
        name = next(n for n in zf.namelist() if _DEFAULT_XVECTOR in n and n.endswith(".npy"))
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_bytes(zf.read(name))
    return np.load(cached)


def xvector_from_audio(audio: np.ndarray) -> np.ndarray:
    import torch
    from speechbrain.inference.speaker import EncoderClassifier

    global _ENCODER
    if _ENCODER is None:
        try:
            from speechbrain.utils.fetching import LocalStrategy
            extra = {"local_strategy": LocalStrategy.COPY}  # symlinks need admin rights on Windows
        except ImportError:
            extra = {}
        _ENCODER = EncoderClassifier.from_hparams(source="speechbrain/spkrec-xvect-voxceleb",
                                                  savedir=str(_CACHE / "spkrec-xvect-voxceleb"), **extra)
    enc = _ENCODER
    with torch.inference_mode():
        emb = enc.encode_batch(torch.tensor(audio).unsqueeze(0))
        emb = torch.nn.functional.normalize(emb, dim=2)
    return emb.squeeze().cpu().numpy()


def _chunks(text: str, max_words: int = 40) -> list[str]:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    out = []
    for s in sentences:
        words = s.split()
        out += [" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words)]
    return out


class SpeechT5Synthesizer:
    def __init__(self, tts_model: str = "microsoft/speecht5_tts",
                 vocoder: str = "microsoft/speecht5_hifigan", device: str | None = None):
        import torch
        from transformers import SpeechT5ForTextToSpeech, SpeechT5HifiGan, SpeechT5Processor

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = SpeechT5Processor.from_pretrained(tts_model)
        self.model = SpeechT5ForTextToSpeech.from_pretrained(tts_model).to(self.device).eval()
        self.vocoder = SpeechT5HifiGan.from_pretrained(vocoder).to(self.device).eval()
        self._default = None
        self.last_voice_note = ""

    def speaker_embedding(self, reference_audio: np.ndarray | None = None) -> np.ndarray:
        """x-vector for the output voice. Falls back to the default voice if the reference
        voice cannot be computed (clip too short, model download failed, ...);
        `self.last_voice_note` then says why."""
        self.last_voice_note = ""
        if reference_audio is not None:
            if len(reference_audio) < SAMPLE_RATE:
                self.last_voice_note = "Recording is under 1 second, so the default voice was used."
            else:
                try:
                    return xvector_from_audio(reference_audio)
                except Exception as exc:  # network errors, missing speechbrain, ...
                    self.last_voice_note = (f"Could not build a voice from the recording "
                                            f"({type(exc).__name__}); the default voice was used.")
        if self._default is None:
            self._default = _default_xvector()
        return self._default

    def synthesize(self, text: str, reference_audio: np.ndarray | None = None) -> np.ndarray:
        import torch

        text = text.strip()
        if not text:
            return np.zeros(0, dtype=np.float32)
        text = text[0].upper() + text[1:]
        if text[-1] not in ".!?":
            text += "."
        emb = torch.tensor(self.speaker_embedding(reference_audio), dtype=torch.float32,
                           device=self.device).reshape(1, -1)
        pieces = []
        for chunk in _chunks(text):
            inputs = self.processor(text=chunk, return_tensors="pt").to(self.device)
            with torch.inference_mode():
                wav = self.model.generate_speech(inputs["input_ids"], emb, vocoder=self.vocoder)
            pieces += [wav.float().cpu().numpy(), np.zeros(int(0.15 * SAMPLE_RATE), dtype=np.float32)]
        return np.concatenate(pieces).astype(np.float32)
