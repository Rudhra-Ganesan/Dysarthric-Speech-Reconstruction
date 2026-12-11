"""Audio I/O helpers. Everything internal is mono float32 at 16 kHz."""
from __future__ import annotations

import io
from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SAMPLE_RATE = 16_000


def to_mono_16k(audio: np.ndarray, sr: int) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        g = gcd(int(sr), SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // g, int(sr) // g).astype(np.float32)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 1.0:
        audio = audio / peak
    return audio


def load_audio(path_or_bytes) -> np.ndarray:
    """Load a file path, bytes or file-like object as mono 16 kHz float32."""
    if isinstance(path_or_bytes, (bytes, bytearray)):
        path_or_bytes = io.BytesIO(path_or_bytes)
    audio, sr = sf.read(path_or_bytes, dtype="float32", always_2d=False)
    return to_mono_16k(audio, sr)


def speed_perturb(audio: np.ndarray, factor: float) -> np.ndarray:
    """Change speed (tempo and pitch) by resampling; factor > 1 is faster."""
    if abs(factor - 1.0) < 1e-3:
        return audio
    up, down = 100, int(round(100 * factor))
    g = gcd(up, down)
    return resample_poly(audio, up // g, down // g).astype(np.float32)


def to_wav_bytes(audio: np.ndarray, sr: int = SAMPLE_RATE) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.asarray(audio, dtype=np.float32), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()
