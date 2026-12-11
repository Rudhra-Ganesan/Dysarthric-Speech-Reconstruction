"""End-to-end pipeline: audio -> Whisper + Wav2Vec2 -> LM correction -> SpeechT5/HiFi-GAN audio."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .asr import Hypothesis
from .checkpoint_check import checkpoint_problem
from .correction import CorrectionResult, CorrectionWeights, LMCorrector, max_plausible_words

ROOT = Path(__file__).resolve().parents[1]


CHECKPOINT_PROBLEMS: dict[str, str] = {}  # folder -> why it was skipped


def resolve_model(fine_tuned: str, base: str) -> tuple[str, bool]:
    """Use the fine-tuned checkpoint if it is complete, else fall back to the base model."""
    p = Path(fine_tuned)
    if not p.is_absolute():
        p = ROOT / p
    if not p.exists():
        return base, False
    problem = checkpoint_problem(p)
    if problem is None:
        return str(p), True
    CHECKPOINT_PROBLEMS[str(p)] = problem
    return base, False


@dataclass
class PipelineConfig:
    whisper: str = "checkpoints/whisper-dysarthric"
    whisper_base: str = "openai/whisper-base"
    wav2vec2: str = "checkpoints/wav2vec2-dysarthric"
    wav2vec2_base: str = "facebook/wav2vec2-base-960h"
    lm: str | None = "gpt2"
    generative_lm: str | None = None          # e.g. "Qwen/Qwen2.5-0.5B-Instruct"
    weights_file: str = "results/correction_weights.json"
    n_best: int = 5
    device: str | None = None


@dataclass
class PipelineResult:
    whisper: list[Hypothesis]
    wav2vec2: list[Hypothesis]
    correction: CorrectionResult
    audio: np.ndarray | None = None
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return self.correction.text


def load_weights(path: str | Path) -> CorrectionWeights:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    if p.exists():
        data = json.loads(p.read_text())
        return CorrectionWeights(**data.get("weights", data))
    return CorrectionWeights()


class ReconstructionPipeline:
    def __init__(self, cfg: PipelineConfig | None = None, load_tts: bool = True):
        from .asr.wav2vec2_asr import Wav2Vec2ASR
        from .asr.whisper_asr import WhisperASR

        self.cfg = cfg = cfg or PipelineConfig()
        w_path, self.whisper_finetuned = resolve_model(cfg.whisper, cfg.whisper_base)
        v_path, self.wav2vec2_finetuned = resolve_model(cfg.wav2vec2, cfg.wav2vec2_base)
        self.whisper_path, self.wav2vec2_path = w_path, v_path
        self.whisper = WhisperASR(w_path, cfg.device)
        self.wav2vec2 = Wav2Vec2ASR(v_path, cfg.device)

        scorer = generative = None
        if cfg.lm:
            from .correction import CausalLMScorer
            scorer = CausalLMScorer(cfg.lm, cfg.device)
        if cfg.generative_lm:
            from .correction import GenerativeCorrector
            generative = GenerativeCorrector(cfg.generative_lm, cfg.device)
        self.corrector = LMCorrector(scorer, load_weights(cfg.weights_file), generative)

        self.tts = None
        if load_tts:
            from .tts import SpeechT5Synthesizer
            self.tts = SpeechT5Synthesizer(device=cfg.device)

    def recognise(self, audio: np.ndarray, vocab: list[str] | None = None) -> PipelineResult:
        t = {}
        t0 = time.perf_counter()
        wh = self.whisper.transcribe(audio, n_best=self.cfg.n_best)
        t["whisper"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        wv = self.wav2vec2.transcribe(audio, n_best=self.cfg.n_best)
        t["wav2vec2"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        corr = self.corrector.correct(wh + wv, vocab=vocab, max_words=max_plausible_words(len(audio) / 16_000))
        t["correction"] = time.perf_counter() - t0
        return PipelineResult(wh, wv, corr, timings=t)

    def speak(self, text: str, reference_audio: np.ndarray | None = None) -> np.ndarray:
        if self.tts is None:
            raise RuntimeError("TTS not loaded")
        return self.tts.synthesize(text, reference_audio)

    def run(self, audio: np.ndarray, vocab: list[str] | None = None,
            clone_voice: bool = False) -> PipelineResult:
        res = self.recognise(audio, vocab)
        if self.tts is not None and res.text:
            t0 = time.perf_counter()
            res.audio = self.speak(res.text, audio if clone_voice else None)
            res.timings["tts"] = time.perf_counter() - t0
        return res
