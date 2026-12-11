"""Download every model the app needs, retrying until each one is complete.

    python scripts/download_models.py               # base models used by the app
    python scripts/download_models.py --generative  # also the optional Qwen corrector

After this succeeds the app can run fully offline (run_app.bat sets
HF_HUB_OFFLINE=1), so an unreliable connection no longer breaks it.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from huggingface_hub import HfApi, snapshot_download  # noqa: E402

MODELS = [
    "openai/whisper-base",
    "facebook/wav2vec2-base-960h",
    "gpt2",
    "microsoft/speecht5_tts",
    "microsoft/speecht5_hifigan",
]
GENERATIVE = "Qwen/Qwen2.5-0.5B-Instruct"
# Weight formats the app never loads; skipping them saves several GB.
SKIP = ["*.h5", "*.msgpack", "*.onnx", "*.onnx_data", "*.ot", "*.tflite", "*.mlmodel",
        "onnx/*", "coreml/*", "flax_model*", "tf_model*", "rust_model*", "*.gguf"]


def retry(what: str, fn, attempts: int = 8):
    for i in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:
            wait = min(60, 2 ** i)
            print(f"  {what}: attempt {i} failed ({type(exc).__name__}); retrying in {wait}s")
            time.sleep(wait)
    raise SystemExit(f"Could not download {what} after {attempts} attempts. Check the connection and rerun.")


def fetch(repo: str) -> None:
    files = retry(f"{repo} file list", lambda: HfApi().list_repo_files(repo))
    skip = list(SKIP)
    if any(f.endswith(".safetensors") for f in files):
        skip.append("*.bin")  # same weights twice otherwise
    print(f"- {repo}")
    retry(repo, lambda: snapshot_download(repo, ignore_patterns=skip))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--generative", action="store_true", help=f"also download {GENERATIVE}")
    args = ap.parse_args()

    for repo in MODELS + ([GENERATIVE] if args.generative else []):
        fetch(repo)

    import numpy as np
    from dysarthria import tts

    print("- default output voice (CMU ARCTIC x-vector)")
    retry("default voice", tts._default_xvector)
    print("- speaker encoder for 'voice from input' (speechbrain/spkrec-xvect-voxceleb)")
    retry("speaker encoder", lambda: tts.xvector_from_audio(np.zeros(16_000, dtype=np.float32)))
    print("All models downloaded. The app can now run offline.")


if __name__ == "__main__":
    main()
