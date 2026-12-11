"""Check that a saved model folder is complete before anything tries to load it.

A training run that is cut off while saving (for example a Colab session that
disconnects, or Google Drive not finishing an upload) can leave config.json
behind with a truncated or missing weights file. Loading such a folder fails
with confusing errors, so we detect it up front.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")


def _safetensors_problem(path: Path) -> str | None:
    try:
        with path.open("rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(n))
    except Exception:
        return f"{path.name} is unreadable"
    ends = [v["data_offsets"][1] for k, v in header.items() if k != "__metadata__"]
    expected = 8 + n + (max(ends) if ends else 0)
    actual = path.stat().st_size
    if actual < expected:
        return f"{path.name} is cut off ({actual / 1e6:.0f} MB of {expected / 1e6:.0f} MB)"
    return None


def checkpoint_problem(folder: str | Path) -> str | None:
    """Return a short reason the folder can't be used, or None if it looks complete."""
    p = Path(folder)
    if not (p / "config.json").exists():
        return "config.json is missing"
    if not (p / "preprocessor_config.json").exists():
        return "preprocessor_config.json is missing (the save did not finish)"
    if not any((p / n).exists() for n in WEIGHT_FILES) and not list(p.glob("model-*.safetensors")):
        return "the model weights file is missing"
    for st in [p / "model.safetensors", *p.glob("model-*.safetensors")]:
        if st.exists():
            problem = _safetensors_problem(st)
            if problem:
                return problem
    return None


if __name__ == "__main__":
    import sys

    bad = False
    for arg in sys.argv[1:]:
        problem = checkpoint_problem(arg)
        print(f"{arg}: {'OK' if problem is None else 'INCOMPLETE - ' + problem}")
        bad |= problem is not None
    sys.exit(1 if bad else 0)
